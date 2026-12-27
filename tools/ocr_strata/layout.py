"""2D Document Layout & Line/Chunk Segmentation for multi-line OCR screenshots.

Handles real-world Windows screenshots containing:
  - Multiple paragraphs and text lines (including long 80-120 char lines)
  - Centered / display 2D mathematical expressions (integrals, double integrals,
    matrices, vectors, fractions, roots, sums, limits)
  - Light-mode and dark-mode backgrounds

Pipeline:
  1. Normalize image to grayscale dark-ink-on-light-paper (auto-inverting dark mode).
  2. Segment horizontal bands via ink row projection with smart 2D math merging
     (keeps fraction bars, diacritics, vector arrows, and integral limits together
     without merging distinct text lines).
  3. Detect paragraph breaks from vertical gap statistics.
  4. Split wide text lines cleanly at word-space valleys using balanced DP chunking
     so every chunk fits cleanly inside the OCR model's (384 x 96) receptive field
     without crushing character height.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class LayoutChunk:
    """One segmented region (word-group chunk or full 2D math expression) in reading order."""

    chunk_index: int
    line_index: int
    chunk_in_line: int
    paragraph_break_before: bool
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1) in original image coordinates
    is_display_math_candidate: bool
    crop: Image.Image  # grayscale crop (dark ink on light paper)


def normalize_screenshot_gray(
    pil_image: Image.Image,
    auto_invert: bool = True,
    contrast_stretch: bool = True,
) -> Tuple[np.ndarray, bool]:
    """Convert arbitrary RGB/RGBA/L screenshot to float32 grayscale array [0..255], dark-on-light."""
    if pil_image.mode in ("RGBA", "LA") or (pil_image.mode == "P" and "transparency" in pil_image.info):
        rgba = pil_image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = pil_image.convert("L")

    arr = np.asarray(gray, dtype=np.float32)
    inverted = False
    if auto_invert and float(np.median(arr)) < 128.0:
        arr = 255.0 - arr
        inverted = True

    if contrast_stretch:
        bg_val = float(np.percentile(arr, 95))
        fg_val = float(np.percentile(arr, 0.5))
        if (bg_val - fg_val) > 15.0:
            arr = 15.0 + (arr - fg_val) * (235.0 / (bg_val - fg_val))
            arr = np.clip(arr, 0.0, 255.0)
    return arr, inverted


def _ink_mask(gray_arr: np.ndarray) -> np.ndarray:
    """Boolean mask of foreground ink pixels relative to local background percentile."""
    bg = float(np.percentile(gray_arr, 92))
    thresh = min(bg - 34.0, bg * 0.85)
    return gray_arr < max(30.0, thresh)


def _find_true_runs(vec: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive [start, end] spans where 1D boolean `vec` is True."""
    idxs = np.where(vec)[0]
    if len(idxs) == 0:
        return []
    breaks = np.where(np.diff(idxs) > 1)[0]
    groups = np.split(idxs, breaks + 1)
    return [(int(g[0]), int(g[-1])) for g in groups]


def _x_span_of_band(mask: np.ndarray, y0: int, y1: int) -> Tuple[int, int]:
    cols = np.where(mask[y0 : y1 + 1, :].any(axis=0))[0]
    if len(cols) == 0:
        return (0, 0)
    return (int(cols[0]), int(cols[-1]))


def _x_overlap_ratio(span_a: Tuple[int, int], span_b: Tuple[int, int]) -> float:
    inter = max(0, min(span_a[1], span_b[1]) - max(span_a[0], span_b[0]) + 1)
    min_w = max(1, min(span_a[1] - span_a[0] + 1, span_b[1] - span_b[0] + 1))
    return inter / min_w


def _split_tall_wide_bands(
    bands: List[Tuple[int, int]],
    mask: np.ndarray,
    base_h: float,
) -> List[Tuple[int, int]]:
    """Split wide text bands that accidentally merged 2+ blurry lines via a 1-2px descender bridge."""
    img_w = mask.shape[1]
    out: List[Tuple[int, int]] = []
    queue = list(bands)
    while queue:
        y0, y1 = queue.pop(0)
        h = y1 - y0 + 1
        x0, x1 = _x_span_of_band(mask, y0, y1)
        w = x1 - x0 + 1
        if w > 0.42 * img_w and h >= max(24, int(round(1.85 * base_h))):
            row_counts = mask[y0 : y1 + 1, x0 : x1 + 1].sum(axis=1)
            peak = int(row_counts.max())
            margin = max(4, int(round(0.22 * h)))
            if peak > 0 and (h - 2 * margin) >= 3:
                mid = row_counts[margin : h - margin]
                rel_idx = int(np.argmin(mid))
                min_val = int(mid[rel_idx])
                if min_val <= max(2, int(round(0.08 * peak))):
                    split_y = y0 + margin + rel_idx
                    # Trim empty rows around split
                    top_band = (y0, max(y0, split_y - 1))
                    bot_band = (min(y1, split_y + 1), y1)
                    if (top_band[1] - top_band[0] + 1) >= 6 and (bot_band[1] - bot_band[0] + 1) >= 6:
                        queue.insert(0, bot_band)
                        queue.insert(0, top_band)
                        continue
        out.append((y0, y1))
    return out


def _estimate_text_line_height(bands: List[Tuple[int, int]]) -> float:
    """Estimate normal text-line height robustly even when >=50% of bands are tall 2D math."""
    heights = [y1 - y0 + 1 for y0, y1 in bands]
    if not heights:
        return 24.0
    sig = sorted(h for h in heights if h >= 8)
    if not sig:
        return max(10.0, float(np.median(heights)))
    low_ref = float(np.percentile(sig, 25))
    text_like = [h for h in sig if h <= low_ref * 1.45]
    return max(10.0, float(np.median(text_like or sig)))


def _merge_line_bands(
    raw_bands: List[Tuple[int, int]],
    mask: np.ndarray,
) -> Tuple[List[Tuple[int, int]], float]:
    """Merge intra-expression vertical fragments (diacritics, vector arrows, fraction parts, matrix rows)
    without merging distinct text lines."""
    if not raw_bands:
        return [], 24.0

    img_w = mask.shape[1]
    base_h = _estimate_text_line_height(raw_bands)

    # First separate any wide double-height text lines bridged by 1-2 blurry descender pixels
    clean_bands = _split_tall_wide_bands(raw_bands, mask, base_h)
    base_h = _estimate_text_line_height(clean_bands)

    merged: List[Tuple[int, int]] = [clean_bands[0]]
    for y0, y1 in clean_bands[1:]:
        py0, py1 = merged[-1]
        gap = y0 - py1 - 1
        ph = py1 - py0 + 1
        ch = y1 - y0 + 1

        span_prev = _x_span_of_band(mask, py0, py1)
        span_curr = _x_span_of_band(mask, y0, y1)
        w_prev = span_prev[1] - span_prev[0] + 1
        w_curr = span_curr[1] - span_curr[0] + 1
        overlap = _x_overlap_ratio(span_prev, span_curr)

        # Never merge two wide normal-height paragraph lines!
        both_wide_text = max(w_prev, w_curr) > 0.42 * img_w and min(ph, ch) >= 0.65 * base_h

        # Case A: Tiny fragment (dot on i/å, vector arrow, fraction bar, limit above/below tall integral) close to main line
        is_tiny_frag = (
            (
                min(ph, ch) <= 0.50 * base_h
                or (max(ph, ch) >= 1.45 * base_h and min(ph, ch) <= 0.68 * base_h)
            )
            and gap <= max(5, int(round(0.38 * base_h)))
            and overlap > 0.10
        )
        # Case B: Narrow stacked math expression (fraction numerator/bar/denominator or matrix rows)
        is_tight_math = (
            not both_wide_text
            and gap <= max(2, int(round(0.24 * base_h)))
            and overlap > 0.25
            and (y1 - py0 + 1) <= 4.2 * base_h
        )

        if is_tiny_frag or is_tight_math:
            merged[-1] = (py0, y1)
        else:
            merged.append((y0, y1))

    return merged, _estimate_text_line_height(merged)


def _split_line_horizontally(
    line_mask: np.ndarray,
    x_offset: int,
    line_h: int,
    target_chunk_w: int = 310,
    max_chunk_w: int = 344,
    allow_tab_split: bool = True,
) -> List[Tuple[int, int]]:
    """Split a line into balanced word-group spans `(x0, x1)` in global coords.

    Also splits cleanly across wide tab / list-indent gaps (e.g. `1.    2A - B` or
    `2.    Matriseproduktet`) so giant empty gaps are never fed inside a single OCR crop.
    """
    w = line_mask.shape[1]
    col_has_ink = line_mask.any(axis=0)
    char_runs = _find_true_runs(col_has_ink)
    if len(char_runs) <= 1:
        if w <= max_chunk_w:
            return [(x_offset, x_offset + w - 1)]
        spans: List[Tuple[int, int]] = []
        pos = 0
        while pos < w:
            end = min(w - 1, pos + target_chunk_w - 1)
            spans.append((x_offset + pos, x_offset + end))
            pos = end + 1
        return spans

    gaps = [char_runs[i + 1][0] - char_runs[i][1] - 1 for i in range(len(char_runs) - 1)]

    # Split first at wide tab / list-bullet / multi-column gaps (e.g. >= 1.10 * line_h and >= 18px)
    if allow_tab_split and gaps:
        tab_thresh = max(18, int(round(1.10 * line_h)))
        tab_breaks = [i for i, g in enumerate(gaps) if g >= tab_thresh]
        if tab_breaks:
            sub_spans: List[Tuple[int, int]] = []
            start_idx = 0
            for brk in tab_breaks + [len(char_runs) - 1]:
                seg_s = char_runs[start_idx][0]
                seg_e = char_runs[brk][1]
                sub_mask = line_mask[:, seg_s : seg_e + 1]
                sub_spans.extend(
                    _split_line_horizontally(
                        line_mask=sub_mask,
                        x_offset=x_offset + seg_s,
                        line_h=line_h,
                        target_chunk_w=target_chunk_w,
                        max_chunk_w=max_chunk_w,
                        allow_tab_split=False,
                    )
                )
                start_idx = brk + 1
            return sub_spans

    if w <= max_chunk_w:
        return [(x_offset, x_offset + w - 1)]
    # Word space threshold scales with line height (~0.20 * line_h, >= 2px for zoomed-out screenshots)
    word_gap_thresh = max(2, int(round(0.20 * line_h)))
    # If few/no gaps reach threshold (e.g. tight blurry capture), adapt downward cleanly
    if gaps and max(gaps) >= 2 and sum(1 for g in gaps if g >= word_gap_thresh) < max(2, w // 140):
        word_gap_thresh = max(2, int(round(np.percentile(gaps, 78))))

    words: List[Tuple[int, int]] = []
    cur_s, cur_e = char_runs[0]
    for i, g in enumerate(gaps):
        ns, ne = char_runs[i + 1]
        if g >= word_gap_thresh:
            words.append((cur_s, cur_e))
            cur_s, cur_e = ns, ne
        else:
            cur_e = ne
    words.append((cur_s, cur_e))

    # Balanced DP partitioning of words into chunks of width <= max_chunk_w
    n = len(words)
    inf = 1e18
    dp = [inf] * (n + 1)
    nxt = [-1] * (n + 1)
    dp[n] = 0.0

    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n + 1):
            span_w = words[j - 1][1] - words[i][0] + 1
            if span_w > max_chunk_w and j > i + 1:
                break
            # Prefer balanced chunks close to target_chunk_w (avoid tiny trailing orphans)
            if span_w > max_chunk_w:
                penalty = (span_w - max_chunk_w) ** 2 * 10.0
            else:
                deficit = max(0.0, target_chunk_w - span_w)
                # Last chunk gets softer deficit penalty so natural short line endings aren't punished
                weight = 0.25 if j == n else 1.0
                penalty = weight * (deficit ** 2) + 400.0
            cost = penalty + dp[j]
            if cost < dp[i]:
                dp[i] = cost
                nxt[i] = j

    chunks: List[Tuple[int, int]] = []
    idx = 0
    while idx < n:
        j = nxt[idx]
        if j <= idx:
            j = idx + 1
        cs = words[idx][0]
        ce = words[j - 1][1]
        # If a single gigantic token still exceeds max_chunk_w, split cleanly at character gaps
        if (ce - cs + 1) > max_chunk_w:
            sub = cs
            while sub <= ce:
                sub_e = min(ce, sub + target_chunk_w - 1)
                chunks.append((x_offset + sub, x_offset + sub_e))
                sub = sub_e + 1
        else:
            chunks.append((x_offset + cs, x_offset + ce))
        idx = j

    return chunks


def _strip_window_borders(mask: np.ndarray) -> np.ndarray:
    """Remove thin dark window/frame border lines near the outer edges of screenshots.

    Prevents a 1-5px vertical browser/window border on the edge from merging all text lines
    into a single giant bounding box during horizontal ink projection.
    """
    out = mask.copy()
    h, w = out.shape
    if h < 40 or w < 40:
        return out

    margin_x = min(14, max(4, int(round(w * 0.025))))
    margin_y = min(14, max(4, int(round(h * 0.025))))

    # Clear vertical border lines near left/right edge spanning > 45% of image height
    col_frac = out.mean(axis=0)
    for x in list(range(margin_x)) + list(range(w - margin_x, w)):
        if col_frac[x] > 0.45:
            out[:, x] = False

    # Clear horizontal border lines near top/bottom edge spanning > 45% of image width
    row_frac = out.mean(axis=1)
    for y in list(range(margin_y)) + list(range(h - margin_y, h)):
        if row_frac[y] > 0.45:
            out[y, :] = False

    return out


def segment_document_image(
    pil_image: Image.Image,
    target_height: int = 96,
    target_width: int = 384,
    auto_invert: bool = True,
    contrast_stretch: bool = True,
) -> Tuple[List[LayoutChunk], Image.Image]:
    """Segment a single-line OR multi-line document screenshot into ordered `LayoutChunk`s.

    Returns:
      - List of `LayoutChunk`s in natural top-to-bottom, left-to-right reading order
      - Normalized grayscale document image (`Image.Image`, mode 'L')
    """
    gray_arr, _ = normalize_screenshot_gray(
        pil_image, auto_invert=auto_invert, contrast_stretch=contrast_stretch
    )
    norm_pil = Image.fromarray(np.clip(gray_arr, 0, 255).astype(np.uint8), mode="L")
    mask = _strip_window_borders(_ink_mask(gray_arr))
    img_h, img_w = mask.shape

    row_has_ink = mask.any(axis=1)
    raw_bands = _find_true_runs(row_has_ink)
    if not raw_bands:
        return [], norm_pil

    line_bands, base_h = _merge_line_bands(raw_bands, mask)

    # Discard tiny edge-clipped text slivers at the very top/bottom border of a snip
    if len(line_bands) > 1:
        sliver_h = max(6, int(round(0.32 * base_h)))
        filtered_bands = [
            (y0, y1)
            for (y0, y1) in line_bands
            if not ((y0 <= 1 or y1 >= img_h - 2) and (y1 - y0 + 1) <= sliver_h)
        ]
        if filtered_bands:
            line_bands = filtered_bands
            base_h = _estimate_text_line_height(line_bands)

    # Determine paragraph gap threshold from vertical gaps between consecutive lines
    inter_gaps = [
        line_bands[i][0] - line_bands[i - 1][1] - 1 for i in range(1, len(line_bands))
    ]
    normal_gaps = [g for g in inter_gaps if g <= base_h * 0.9]
    typical_line_gap = float(np.median(normal_gaps)) if normal_gaps else base_h * 0.45
    para_gap_thresh = max(base_h * 0.95, typical_line_gap * 1.85)

    # Keep chunks crisp (~16-24 chars) so every glyph gets generous visual token resolution
    max_canvas_h = target_height - 14
    max_chunk_w = min(255, target_width - 120)
    target_chunk_w = min(215, target_width - 160)

    chunks: List[LayoutChunk] = []
    chunk_counter = 0

    for line_idx, (y0, y1) in enumerate(line_bands):
        line_h = y1 - y0 + 1
        x0, x1 = _x_span_of_band(mask, y0, y1)
        if x1 <= x0 and line_h <= 1:
            continue

        para_break = False
        if line_idx > 0:
            gap_above = y0 - line_bands[line_idx - 1][1] - 1
            if gap_above >= para_gap_thresh:
                para_break = True

        # Detect centered / tall display math blocks (e.g. centered integral, matrix, fraction)
        line_w = x1 - x0 + 1
        left_margin = x0
        right_margin = img_w - 1 - x1
        is_centered = (
            img_w >= 420
            and left_margin > img_w * 0.15
            and right_margin > img_w * 0.15
            and abs(left_margin - right_margin) < img_w * 0.30
        )
        is_tall_math = line_h >= base_h * 1.45
        is_display_math = is_tall_math or (is_centered and line_h >= base_h * 1.15)

        # Scale chunk width proportionally to line height (~10-12 chars/chunk height units = ~15-22 chars)
        # so small zoomed-out screenshots (e.g. 14px tall) don't pack 45 chars into one chunk!
        scale_for_h = min(1.0, max_canvas_h / max(1, line_h))
        line_based_max = int(round(max(110.0, min(230.0, line_h * 11.2))))
        line_based_target = int(round(max(85.0, min(195.0, line_h * 9.2))))
        eff_max_w = int(round(min(max_chunk_w, line_based_max) / max(scale_for_h, 0.25)))
        eff_target_w = int(round(min(target_chunk_w, line_based_target) / max(scale_for_h, 0.25)))

        sub_mask = mask[y0 : y1 + 1, x0 : x1 + 1]
        # Keep centered/tall display math equations intact (including wide Stokes/Gauss/4D-integral theorems up to ~640px)
        # unless separated into distinct side-by-side equations by a huge empty horizontal column gap
        keep_whole_math = False
        if is_display_math and line_w <= max(int(eff_max_w * 2.4), 640):
            col_runs = _find_true_runs(sub_mask.any(axis=0))
            max_gap = max(
                (col_runs[i + 1][0] - col_runs[i][1] - 1 for i in range(len(col_runs) - 1)),
                default=0,
            )
            if line_w <= int(eff_max_w * 1.25) or max_gap < max(24, int(round(1.15 * base_h))):
                keep_whole_math = True

        if keep_whole_math:
            x_spans = [(x0, x1)]
        else:
            x_spans = _split_line_horizontally(
                line_mask=sub_mask,
                x_offset=x0,
                line_h=line_h,
                target_chunk_w=eff_target_w,
                max_chunk_w=eff_max_w,
                allow_tab_split=(not is_display_math),
            )

        pad_y = max(3, int(round(0.14 * line_h)))
        pad_x = max(3, int(round(0.12 * line_h)))
        cy0 = max(0, y0 - pad_y)
        cy1 = min(img_h, y1 + 1 + pad_y)

        for chunk_in_line, (sx0, sx1) in enumerate(x_spans):
            cx0 = max(0, sx0 - pad_x)
            cx1 = min(img_w, sx1 + 1 + pad_x)
            crop = norm_pil.crop((cx0, cy0, cx1, cy1))
            chunks.append(
                LayoutChunk(
                    chunk_index=chunk_counter,
                    line_index=line_idx,
                    chunk_in_line=chunk_in_line,
                    paragraph_break_before=(para_break and chunk_in_line == 0),
                    bbox=(cx0, cy0, cx1, cy1),
                    is_display_math_candidate=is_display_math,
                    crop=crop,
                )
            )
            chunk_counter += 1

    return chunks, norm_pil


def draw_layout_overlay(
    norm_gray: Image.Image,
    chunks: Sequence[LayoutChunk],
) -> Image.Image:
    """Draw color-coded numbered bounding boxes on the normalized document image for GUI preview."""
    vis = norm_gray.convert("RGB")
    draw = ImageDraw.Draw(vis)
    for ch in chunks:
        x0, y0, x1, y1 = ch.bbox
        color = (16, 150, 72) if ch.is_display_math_candidate else (37, 99, 235)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=2)
        tag = f"M{ch.chunk_index + 1}" if ch.is_display_math_candidate else f"{ch.chunk_index + 1}"
        # Small corner badge
        tw = 8 * len(tag) + 6
        th = 14
        ty0 = max(0, y0 - th) if y0 >= th else y0
        draw.rectangle((x0, ty0, x0 + tw, ty0 + th), fill=color)
        draw.text((x0 + 3, ty0 + 1), tag, fill=(255, 255, 255))
    return vis
