"""2D Document Layout, Table/Box Detection & Line/Chunk Segmentation for OCR screenshots.

Handles real-world Windows screenshots containing:
  - Multiple paragraphs, numbered/unordered lists, and long text lines (80-120+ chars)
  - Mixed prose + inline KaTeX math + Greek symbols + checkboxes (`[ ]`/`[x]`) + web `[COPY]` icons
  - Centered / display 2D mathematical expressions (integrals, matrices, vectors, fractions, roots)
  - Bordered, horizontal-rule (Markdown/booktabs), and aligned multi-column tables -> ASCII tables
  - Bordered rectangular boxes & tinted callout/code cards ("ruter") -> ASCII boxes
  - Light-mode and dark-mode backgrounds
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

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


@dataclass
class TableRegion:
    """Detected table region decomposed into row × column cells for ASCII table reconstruction."""

    bbox: Tuple[int, int, int, int]
    n_rows: int
    n_cols: int
    has_header: bool
    cell_bboxes: List[List[Tuple[int, int, int, int]]]
    cell_chunks: List[List[List[LayoutChunk]]]


@dataclass
class BoxRegion:
    """Detected framed box / tinted card ('rute') for ASCII box reconstruction."""

    bbox: Tuple[int, int, int, int]
    inner_bbox: Tuple[int, int, int, int]
    chunks: List[LayoutChunk]


@dataclass
class DocumentBlock:
    """Top-level document block in reading order: plain lines/math, ASCII table, or ASCII box."""

    kind: str  # "lines" | "table" | "box"
    bbox: Tuple[int, int, int, int]
    paragraph_break_before: bool = False
    chunks: List[LayoutChunk] = field(default_factory=list)
    table: Optional[TableRegion] = None
    box: Optional[BoxRegion] = None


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
        # Guard: a full-width prose line containing a slightly tall inline fraction/script MUST still
        # be horizontally chunked rather than squished as one display-math equation!
        line_w = x1 - x0 + 1
        left_margin = x0
        right_margin = img_w - 1 - x1
        is_centered = (
            img_w >= 420
            and left_margin > img_w * 0.15
            and right_margin > img_w * 0.15
            and abs(left_margin - right_margin) < img_w * 0.30
        )
        is_tall_math = (line_h >= base_h * 1.45) and (
            is_centered or line_w <= 0.65 * img_w or line_h >= base_h * 2.10
        )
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


# ---------------------------------------------------------------------------
# Ruling-Line, Table & Box ("Rute") Detection + ASCII Formatters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _HSeg:
    y0: int
    y1: int
    x0: int
    x1: int

    @property
    def y(self) -> int:
        return (self.y0 + self.y1) // 2

    @property
    def length(self) -> int:
        return self.x1 - self.x0 + 1

    @property
    def thickness(self) -> int:
        return self.y1 - self.y0 + 1


@dataclass(frozen=True)
class _VSeg:
    x0: int
    x1: int
    y0: int
    y1: int

    @property
    def x(self) -> int:
        return (self.x0 + self.x1) // 2

    @property
    def length(self) -> int:
        return self.y1 - self.y0 + 1

    @property
    def thickness(self) -> int:
        return self.x1 - self.x0 + 1


def _rule_mask(gray_arr: np.ndarray) -> np.ndarray:
    """Soft border/ruling-line mask capturing both black AND light-gray web borders."""
    bg = float(np.percentile(gray_arr, 94))
    thresh = min(bg - 14.0, bg * 0.94)
    return gray_arr < max(30.0, thresh)


def _detect_h_lines(rmask: np.ndarray, min_len: int = 56, max_thickness: int = 7) -> List[_HSeg]:
    """Detect straight horizontal ruling segments (allowing 1-2px antialias breaks)."""
    h, w = rmask.shape
    raw_by_row: List[List[Tuple[int, int]]] = []
    for y in range(h):
        runs = _find_true_runs(rmask[y, :])
        # Bridge tiny 1-2px gaps (e.g. antialias or faint junction)
        bridged: List[Tuple[int, int]] = []
        for s, e in runs:
            if bridged and (s - bridged[-1][1] - 1) <= 2:
                bridged[-1] = (bridged[-1][0], e)
            else:
                bridged.append((s, e))
        raw_by_row.append([(s, e) for s, e in bridged if (e - s + 1) >= min_len])

    # Group consecutive rows with overlapping horizontal spans
    active: List[List[int]] = []  # [y0, y1, x0, x1]
    finished: List[_HSeg] = []
    for y, segs in enumerate(raw_by_row):
        used = [False] * len(segs)
        still_active: List[List[int]] = []
        for a in active:
            matched = False
            for i, (sx0, sx1) in enumerate(segs):
                if used[i]:
                    continue
                inter = min(a[3], sx1) - max(a[2], sx0) + 1
                min_w = max(1, min(a[3] - a[2] + 1, sx1 - sx0 + 1))
                if inter >= 0.80 * min_w and abs(a[2] - sx0) <= 10 and abs(a[3] - sx1) <= 10:
                    a[1] = y
                    a[2] = min(a[2], sx0)
                    a[3] = max(a[3], sx1)
                    used[i] = True
                    matched = True
                    break
            if matched:
                still_active.append(a)
            else:
                if (a[1] - a[0] + 1) <= max_thickness:
                    finished.append(_HSeg(a[0], a[1], a[2], a[3]))
        for i, (sx0, sx1) in enumerate(segs):
            if not used[i]:
                still_active.append([y, y, sx0, sx1])
        active = still_active
    for a in active:
        if (a[1] - a[0] + 1) <= max_thickness:
            finished.append(_HSeg(a[0], a[1], a[2], a[3]))

    # Verify each segment is genuinely a sharp line (pixels directly above & below mostly lighter, or thin edge)
    verified: List[_HSeg] = []
    for seg in finished:
        # Reject solid filled-band edges if interior on one side is completely dark for > max_thickness rows
        above_solid = False
        below_solid = False
        if seg.y0 >= max_thickness + 2:
            above_solid = float(rmask[seg.y0 - max_thickness : seg.y0, seg.x0 : seg.x1 + 1].mean()) > 0.82
        if seg.y1 + max_thickness + 2 < h:
            below_solid = float(rmask[seg.y1 + 1 : seg.y1 + 1 + max_thickness, seg.x0 : seg.x1 + 1].mean()) > 0.82
        if not (above_solid and below_solid):
            verified.append(seg)
    verified.sort(key=lambda s: (s.y, s.x0))
    return verified


def _detect_v_lines(rmask: np.ndarray, min_len: int = 28, max_thickness: int = 7) -> List[_VSeg]:
    """Detect straight vertical ruling segments (symmetric to `_detect_h_lines`)."""
    h, w = rmask.shape
    raw_by_col: List[List[Tuple[int, int]]] = []
    for x in range(w):
        runs = _find_true_runs(rmask[:, x])
        bridged: List[Tuple[int, int]] = []
        for s, e in runs:
            if bridged and (s - bridged[-1][1] - 1) <= 2:
                bridged[-1] = (bridged[-1][0], e)
            else:
                bridged.append((s, e))
        raw_by_col.append([(s, e) for s, e in bridged if (e - s + 1) >= min_len])

    active: List[List[int]] = []  # [x0, x1, y0, y1]
    finished: List[_VSeg] = []
    for x, segs in enumerate(raw_by_col):
        used = [False] * len(segs)
        still_active: List[List[int]] = []
        for a in active:
            matched = False
            for i, (sy0, sy1) in enumerate(segs):
                if used[i]:
                    continue
                inter = min(a[3], sy1) - max(a[2], sy0) + 1
                min_h = max(1, min(a[3] - a[2] + 1, sy1 - sy0 + 1))
                if inter >= 0.80 * min_h and abs(a[2] - sy0) <= 10 and abs(a[3] - sy1) <= 10:
                    a[1] = x
                    a[2] = min(a[2], sy0)
                    a[3] = max(a[3], sy1)
                    used[i] = True
                    matched = True
                    break
            if matched:
                still_active.append(a)
            else:
                if (a[1] - a[0] + 1) <= max_thickness:
                    finished.append(_VSeg(a[0], a[1], a[2], a[3]))
        for i, (sy0, sy1) in enumerate(segs):
            if not used[i]:
                still_active.append([x, x, sy0, sy1])
        active = still_active
    for a in active:
        if (a[1] - a[0] + 1) <= max_thickness:
            finished.append(_VSeg(a[0], a[1], a[2], a[3]))

    verified: List[_VSeg] = []
    for seg in finished:
        left_solid = False
        right_solid = False
        if seg.x0 >= max_thickness + 2:
            left_solid = float(rmask[seg.y0 : seg.y1 + 1, seg.x0 - max_thickness : seg.x0].mean()) > 0.82
        if seg.x1 + max_thickness + 2 < w:
            right_solid = float(rmask[seg.y0 : seg.y1 + 1, seg.x1 + 1 : seg.x1 + 1 + max_thickness].mean()) > 0.82
        if not (left_solid and right_solid):
            verified.append(seg)
    verified.sort(key=lambda s: (s.x, s.y0))
    return verified


def _dedup_coords(vals: Sequence[int], tol: int = 8) -> List[int]:
    if not vals:
        return []
    sv = sorted(vals)
    groups: List[List[int]] = [[sv[0]]]
    for v in sv[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [int(round(sum(g) / len(g))) for g in groups]


def _normalize_region_crop(gray_arr: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[np.ndarray, Image.Image]:
    """Extract and gently normalize an interior region (handles tinted headers/cards without blowing out sparse ink)."""
    x0, y0, x1, y1 = bbox
    sub = gray_arr[y0:y1, x0:x1].copy()
    if sub.size == 0:
        return sub, Image.new("L", (1, 1), 250)
    bg_val = float(np.percentile(sub, 92))
    # Use 0.1st percentile (and min) so tiny 1-3 char table cells like 'α' or '0.5' (<1% ink area) stay crisp!
    fg_val = min(float(np.percentile(sub, 0.1)), float(sub.min()) + 6.0)
    if (bg_val - fg_val) > 15.0:
        # Only stretch if tinted background (bg < 242) or low-contrast ink (fg > 40); preserve clean black-on-white antialiasing
        if bg_val < 242.0 or fg_val > 40.0:
            sub = 15.0 + (sub - fg_val) * (235.0 / (bg_val - fg_val))
            sub = np.clip(sub, 0.0, 255.0)
    else:
        sub = np.full_like(sub, 250.0)
    return sub, Image.fromarray(sub.astype(np.uint8), mode="L")


def _bbox_overlap_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _find_aligned_column_splits(
    ink_sub: np.ndarray,
    row_ranges: Sequence[Tuple[int, int]],
    min_gutter: int = 12,
) -> List[int]:
    """Find consistent vertical whitespace gutters separating >=2 aligned columns across table rows."""
    h, w = ink_sub.shape
    if w < 80 or len(row_ranges) < 2:
        return []
    # Project ink across the union of all content rows
    col_active = np.zeros(w, dtype=bool)
    non_empty_rows = 0
    for ry0, ry1 in row_ranges:
        ry0c = max(0, ry0)
        ry1c = min(h, ry1)
        if ry1c <= ry0c:
            continue
        r_slice = ink_sub[ry0c:ry1c, :]
        if r_slice.any():
            non_empty_rows += 1
            col_active |= r_slice.any(axis=0)
    if non_empty_rows < 2:
        return []

    ink_runs = _find_true_runs(col_active)
    if len(ink_runs) < 2:
        return []

    splits: List[int] = []
    for i in range(len(ink_runs) - 1):
        g_start = ink_runs[i][1] + 1
        g_end = ink_runs[i + 1][0] - 1
        if (g_end - g_start + 1) >= min_gutter:
            splits.append((g_start + g_end) // 2)
    if not splits:
        return []

    # Require at least 2 columns to each contain ink in >= 2 distinct rows
    # (prevents a 1-column code box with a top-right [COPY] icon from being mistaken for a 2-col table!)
    bounds = [0] + splits + [w]
    populated_cols = 0
    for c_i in range(len(bounds) - 1):
        cx0, cx1 = bounds[c_i], bounds[c_i + 1]
        rows_with_ink = 0
        for ry0, ry1 in row_ranges:
            ry0c = max(0, ry0)
            ry1c = min(h, ry1)
            if ry1c > ry0c and int(ink_sub[ry0c:ry1c, cx0:cx1].sum()) >= 6:
                rows_with_ink += 1
        if rows_with_ink >= 2:
            populated_cols += 1
    if populated_cols < 2:
        return []
    return splits


def _segment_subregion_chunks(
    gray_arr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    target_height: int,
    target_width: int,
    chunk_start_idx: int = 0,
    strip_edges: bool = False,
) -> List[LayoutChunk]:
    """Segment lines & chunks inside a cropped region, returning bboxes in global coordinates."""
    x0, y0, x1, y1 = bbox
    if (x1 - x0) < 4 or (y1 - y0) < 4:
        return []
    sub_arr, sub_pil = _normalize_region_crop(gray_arr, bbox)
    sub_mask = _ink_mask(sub_arr)
    if strip_edges:
        sub_mask = _strip_window_borders(sub_mask)
    if int(sub_mask.sum()) < 6:
        return []

    raw_bands = _find_true_runs(sub_mask.any(axis=1))
    if not raw_bands:
        return []
    line_bands, base_h = _merge_line_bands(raw_bands, sub_mask)
    sub_h, sub_w = sub_mask.shape

    inter_gaps = [line_bands[i][0] - line_bands[i - 1][1] - 1 for i in range(1, len(line_bands))]
    normal_gaps = [g for g in inter_gaps if g <= base_h * 0.9]
    typical_line_gap = float(np.median(normal_gaps)) if normal_gaps else base_h * 0.45
    para_gap_thresh = max(base_h * 0.95, typical_line_gap * 1.85)

    max_canvas_h = target_height - 14
    max_chunk_w = min(255, target_width - 120)
    target_chunk_w = min(215, target_width - 160)

    chunks: List[LayoutChunk] = []
    c_idx = chunk_start_idx
    for line_idx, (by0, by1) in enumerate(line_bands):
        line_h = by1 - by0 + 1
        bx0, bx1 = _x_span_of_band(sub_mask, by0, by1)
        if bx1 <= bx0 and line_h <= 1:
            continue
        para_break = False
        if line_idx > 0:
            gap_above = by0 - line_bands[line_idx - 1][1] - 1
            if gap_above >= para_gap_thresh:
                para_break = True

        line_w = bx1 - bx0 + 1
        left_m = bx0
        right_m = sub_w - 1 - bx1
        is_centered = (
            sub_w >= 340
            and left_m > sub_w * 0.15
            and right_m > sub_w * 0.15
            and abs(left_m - right_m) < sub_w * 0.30
        )
        is_tall_math = (line_h >= base_h * 1.45) and (
            is_centered or line_w <= 0.65 * sub_w or line_h >= base_h * 2.10
        )
        is_display_math = is_tall_math or (is_centered and line_h >= base_h * 1.15)

        scale_for_h = min(1.0, max_canvas_h / max(1, line_h))
        line_based_max = int(round(max(110.0, min(230.0, line_h * 11.2))))
        line_based_target = int(round(max(85.0, min(195.0, line_h * 9.2))))
        eff_max_w = int(round(min(max_chunk_w, line_based_max) / max(scale_for_h, 0.25)))
        eff_target_w = int(round(min(target_chunk_w, line_based_target) / max(scale_for_h, 0.25)))

        line_mask = sub_mask[by0 : by1 + 1, bx0 : bx1 + 1]
        keep_whole_math = False
        if is_display_math and line_w <= max(int(eff_max_w * 2.4), 640):
            col_runs = _find_true_runs(line_mask.any(axis=0))
            max_gap = max(
                (col_runs[i + 1][0] - col_runs[i][1] - 1 for i in range(len(col_runs) - 1)),
                default=0,
            )
            if line_w <= int(eff_max_w * 1.25) or max_gap < max(24, int(round(1.15 * base_h))):
                keep_whole_math = True

        if keep_whole_math:
            x_spans = [(bx0, bx1)]
        else:
            x_spans = _split_line_horizontally(
                line_mask=line_mask,
                x_offset=bx0,
                line_h=line_h,
                target_chunk_w=eff_target_w,
                max_chunk_w=eff_max_w,
                allow_tab_split=(not is_display_math),
            )

        pad_y = max(3, int(round(0.14 * line_h)))
        pad_x = max(3, int(round(0.12 * line_h)))
        cy0 = max(0, by0 - pad_y)
        cy1 = min(sub_h, by1 + 1 + pad_y)

        for chunk_in_line, (sx0, sx1) in enumerate(x_spans):
            cx0 = max(0, sx0 - pad_x)
            cx1 = min(sub_w, sx1 + 1 + pad_x)
            crop = sub_pil.crop((cx0, cy0, cx1, cy1))
            chunks.append(
                LayoutChunk(
                    chunk_index=c_idx,
                    line_index=line_idx,
                    chunk_in_line=chunk_in_line,
                    paragraph_break_before=(para_break and chunk_in_line == 0),
                    bbox=(x0 + cx0, y0 + cy0, x0 + cx1, y0 + cy1),
                    is_display_math_candidate=is_display_math,
                    crop=crop,
                )
            )
            c_idx += 1
    return chunks


def _build_table_region(
    gray_arr: np.ndarray,
    row_bounds: Sequence[Tuple[int, int]],
    col_bounds: Sequence[Tuple[int, int]],
    has_header: bool,
    target_height: int,
    target_width: int,
    inset_x: int = 3,
    inset_y: int = 3,
) -> Optional[TableRegion]:
    """Construct a `TableRegion` from validated row/column pixel intervals."""
    n_rows = len(row_bounds)
    n_cols = len(col_bounds)
    if n_rows < 2 or n_cols < 2:
        return None

    h, w = gray_arr.shape
    cell_bboxes: List[List[Tuple[int, int, int, int]]] = []
    cell_chunks: List[List[List[LayoutChunk]]] = []
    non_empty_cells = 0

    for ry0, ry1 in row_bounds:
        r_boxes: List[Tuple[int, int, int, int]] = []
        r_chunks: List[List[LayoutChunk]] = []
        for cx0, cx1 in col_bounds:
            ix0 = max(0, min(w - 1, cx0 + inset_x))
            ix1 = max(ix0 + 1, min(w, cx1 - inset_x))
            iy0 = max(0, min(h - 1, ry0 + inset_y))
            iy1 = max(iy0 + 1, min(h, ry1 - inset_y))
            cbbox = (ix0, iy0, ix1, iy1)
            r_boxes.append(cbbox)
            chunks = _segment_subregion_chunks(
                gray_arr, cbbox, target_height=target_height, target_width=target_width
            )
            if chunks:
                non_empty_cells += 1
            r_chunks.append(chunks)
        cell_bboxes.append(r_boxes)
        cell_chunks.append(r_chunks)

    if non_empty_cells < 2:
        return None

    tx0 = max(0, col_bounds[0][0])
    ty0 = max(0, row_bounds[0][0])
    tx1 = min(w, col_bounds[-1][1])
    ty1 = min(h, row_bounds[-1][1])
    return TableRegion(
        bbox=(tx0, ty0, tx1, ty1),
        n_rows=n_rows,
        n_cols=n_cols,
        has_header=has_header,
        cell_bboxes=cell_bboxes,
        cell_chunks=cell_chunks,
    )


def _detect_grid_and_hrule_tables(
    gray_arr: np.ndarray,
    h_lines: Sequence[_HSeg],
    v_lines: Sequence[_VSeg],
    target_height: int,
    target_width: int,
) -> List[TableRegion]:
    """Detect bordered grid tables and horizontal-rule (Markdown/booktabs) tables."""
    img_h, img_w = gray_arr.shape
    tables: List[TableRegion] = []
    used_h = [False] * len(h_lines)

    # Group parallel horizontal lines that share nearly the same [x0, x1] span
    groups: List[List[int]] = []
    for i, hl in enumerate(h_lines):
        if hl.length < 110:
            continue
        placed = False
        for grp in groups:
            ref = h_lines[grp[0]]
            if abs(hl.x0 - ref.x0) <= 18 and abs(hl.x1 - ref.x1) <= 18:
                # Only group lines that are vertically proximate (not two distant boxes!)
                prev = h_lines[grp[-1]]
                if (hl.y - prev.y) <= max(140, int(0.45 * img_h)):
                    grp.append(i)
                    placed = True
                    break
        if not placed:
            groups.append([i])

    for grp in groups:
        if len(grp) < 2:
            continue
        hs = [h_lines[i] for i in grp]
        tx0 = min(s.x0 for s in hs)
        tx1 = max(s.x1 for s in hs)
        ty_top = hs[0].y
        ty_bot = hs[-1].y
        if (ty_bot - ty_top) < 28 or (tx1 - tx0) < 110:
            continue

        # Find vertical lines spanning a meaningful portion of this table's Y-range
        table_v = [
            vl
            for vl in v_lines
            if (tx0 - 12) <= vl.x <= (tx1 + 12)
            and min(vl.y1, ty_bot + 16) - max(vl.y0, ty_top - 48) >= max(24, int(0.55 * (ty_bot - ty_top)))
        ]

        ys = _dedup_coords([s.y for s in hs], tol=8)
        if len(ys) < 2:
            continue

        # Check if there is an unboxed header row directly ABOVE ys[0] (common in Markdown / ChatGPT tables!)
        raw_ink = _ink_mask(gray_arr)
        header_above_y0: Optional[int] = None
        if ys[0] > 14:
            # Scan upward from ys[0] - 4 for a single text band belonging to the header row
            scan_top = max(0, ys[0] - 58)
            above_mask = raw_ink[scan_top : max(scan_top, ys[0] - 3), tx0 : tx1 + 1]
            above_bands = _find_true_runs(above_mask.any(axis=1))
            if above_bands:
                last_b = above_bands[-1]
                gap_to_rule = (ys[0] - 3) - (scan_top + last_b[1])
                bh = last_b[1] - last_b[0] + 1
                if gap_to_rule <= max(18, int(1.1 * bh)) and 8 <= bh <= 42:
                    # Only include as header if no other horizontal line separates it
                    cand_y0 = max(0, scan_top + last_b[0] - 4)
                    if not any(cand_y0 < other.y < ys[0] - 4 for other in h_lines):
                        header_above_y0 = cand_y0

        # Check if there is a final data row directly BELOW ys[-1] (e.g. rules ONLY between rows)
        footer_below_y1: Optional[int] = None
        if ys[-1] < img_h - 14:
            scan_bot = min(img_h, ys[-1] + 58)
            below_mask = raw_ink[min(img_h, ys[-1] + 4) : scan_bot, tx0 : tx1 + 1]
            below_bands = _find_true_runs(below_mask.any(axis=1))
            if below_bands:
                first_b = below_bands[0]
                gap_from_rule = first_b[0]
                bh = first_b[1] - first_b[0] + 1
                if gap_from_rule <= max(18, int(1.1 * bh)) and 8 <= bh <= 42:
                    cand_y1 = min(img_h, ys[-1] + 4 + first_b[1] + 4)
                    if not any(ys[-1] + 4 < other.y < cand_y1 for other in h_lines):
                        footer_below_y1 = cand_y1

        # Case 1: Grid Table (vertical lines define columns!)
        v_xs = _dedup_coords([v.x for v in table_v], tol=10)
        internal_vx = [x for x in v_xs if (tx0 + 18) <= x <= (tx1 - 18)]

        row_bounds: List[Tuple[int, int]] = []
        if header_above_y0 is not None and len(v_xs) == 0:
            # Booktabs / Markdown table with header above first rule
            row_bounds.append((header_above_y0, ys[0]))
        for i in range(len(ys) - 1):
            if (ys[i + 1] - ys[i]) >= 14:
                row_bounds.append((ys[i], ys[i + 1]))
        if footer_below_y1 is not None and len(v_xs) == 0:
            row_bounds.append((ys[-1], footer_below_y1))

        # Handle single-box-with-no-internal-hlines (2 hlines + 2 outer vlines): check if multi-row inside!
        is_grid = len(internal_vx) >= 1 and len(row_bounds) >= 2
        if is_grid:
            col_xs = [tx0] + internal_vx + [tx1]
            col_xs = _dedup_coords(col_xs, tol=10)
            col_bounds = [(col_xs[i], col_xs[i + 1]) for i in range(len(col_xs) - 1) if (col_xs[i + 1] - col_xs[i]) >= 16]
            if len(col_bounds) >= 2:
                # Check if row 0 is a header (always true for >=2 rows with explicit rules)
                tbl = _build_table_region(
                    gray_arr,
                    row_bounds=row_bounds,
                    col_bounds=col_bounds,
                    has_header=True,
                    target_height=target_height,
                    target_width=target_width,
                    inset_x=3,
                    inset_y=3,
                )
                if tbl is not None:
                    tables.append(tbl)
                    for idx in grp:
                        used_h[idx] = True
                    continue

        # Case 2: Horizontal-rule / Markdown / booktabs table (no internal vertical lines, >=2 aligned columns!)
        # If only 2 hlines (top + bottom) with 0 internal vlines, split interior into individual text rows first
        if len(internal_vx) == 0:
            eff_rows = list(row_bounds)
            if len(eff_rows) == 1 and (eff_rows[0][1] - eff_rows[0][0]) >= 40:
                # Could be a bordered box OR a 2-rule booktabs table; check if interior has >=2 text bands
                ry0, ry1 = eff_rows[0]
                sub_i = raw_ink[ry0 + 3 : max(ry0 + 3, ry1 - 3), tx0 + 3 : max(tx0 + 3, tx1 - 3)]
                rb = _find_true_runs(sub_i.any(axis=1))
                rb, _ = _merge_line_bands(rb, sub_i)
                if len(rb) >= 2:
                    eff_rows = [(ry0 + 3 + a - 2, ry0 + 3 + b + 2) for a, b in rb]
                else:
                    continue

            if len(eff_rows) >= 2:
                # Remove border lines from local ink mask before computing column gutters
                y_min = eff_rows[0][0]
                y_max = eff_rows[-1][1]
                sub_arr, _ = _normalize_region_crop(gray_arr, (tx0 + 2, y_min, tx1 - 2, y_max))
                sub_ink = _ink_mask(sub_arr)
                # Clear horizontal rules inside sub_ink
                for hseg in hs:
                    ly0 = max(0, hseg.y0 - y_min - 1)
                    ly1 = min(sub_ink.shape[0], hseg.y1 - y_min + 2)
                    if ly1 > ly0:
                        sub_ink[ly0:ly1, :] = False
                rel_rows = [(max(0, r0 - y_min + 2), min(sub_ink.shape[0], r1 - y_min - 2)) for r0, r1 in eff_rows]
                splits = _find_aligned_column_splits(sub_ink, rel_rows, min_gutter=12)
                if splits:
                    col_xs = [tx0] + [tx0 + 2 + sp for sp in splits] + [tx1]
                    col_bounds = [(col_xs[i], col_xs[i + 1]) for i in range(len(col_xs) - 1) if (col_xs[i + 1] - col_xs[i]) >= 16]
                    if len(col_bounds) >= 2:
                        tbl = _build_table_region(
                            gray_arr,
                            row_bounds=eff_rows,
                            col_bounds=col_bounds,
                            has_header=True,
                            target_height=target_height,
                            target_width=target_width,
                            inset_x=2,
                            inset_y=3,
                        )
                        if tbl is not None:
                            tables.append(tbl)
                            for idx in grp:
                                used_h[idx] = True

    # Case 3: Single-header-rule table (1 horizontal rule directly below header row, >=2 aligned data rows below)
    raw_ink = _ink_mask(gray_arr)
    for i, hl in enumerate(h_lines):
        if used_h[i] or hl.length < 140:
            continue
        tx0, tx1 = hl.x0, hl.x1
        # Skip if this rule belongs to a closed 4-sided box (has matching vertical borders on both ends)
        has_left_v = any(abs(vl.x - tx0) <= 14 and vl.y0 - 4 <= hl.y <= vl.y1 + 4 for vl in v_lines)
        has_right_v = any(abs(vl.x - tx1) <= 14 and vl.y0 - 4 <= hl.y <= vl.y1 + 4 for vl in v_lines)
        if has_left_v and has_right_v:
            continue
        if any(_bbox_overlap_ratio((tx0, max(0, hl.y - 30), tx1, min(img_h, hl.y + 80)), t.bbox) > 0.25 for t in tables):
            continue
        if hl.y < 14 or hl.y > img_h - 36:
            continue

        # Must have a header text band directly above `hl`
        scan_top = max(0, hl.y - 54)
        above_m = raw_ink[scan_top : max(scan_top, hl.y - 3), tx0 : tx1 + 1]
        above_b = _find_true_runs(above_m.any(axis=1))
        if not above_b:
            continue
        hb = above_b[-1]
        hb_h = hb[1] - hb[0] + 1
        gap_above = (hl.y - 3) - (scan_top + hb[1])
        if not (8 <= hb_h <= 42 and gap_above <= max(18, int(1.15 * hb_h))):
            continue
        header_row = (max(0, scan_top + hb[0] - 3), hl.y)

        # Collect consecutive data bands below `hl` within same x-range
        below_m = raw_ink[min(img_h, hl.y + 4) : img_h, tx0 : tx1 + 1]
        below_raw = _find_true_runs(below_m.any(axis=1))
        if len(below_raw) < 2:
            continue
        below_bands, row_base_h = _merge_line_bands(below_raw, below_m)
        data_rows: List[Tuple[int, int]] = []
        prev_end = 0
        for b_idx, (by0, by1) in enumerate(below_bands):
            bh = by1 - by0 + 1
            if bh > 2.6 * max(hb_h, row_base_h):
                break
            gap = by0 - prev_end
            max_gap = max(24, int(2.0 * max(hb_h, row_base_h)))
            if gap > max_gap:
                break
            abs_y0 = hl.y + 4 + by0
            abs_y1 = hl.y + 4 + by1
            # Stop if another horizontal line intervenes
            if any(hl.y + 4 < other.y < abs_y1 for j, other in enumerate(h_lines) if j != i):
                break
            data_rows.append((max(hl.y + 1, abs_y0 - 3), min(img_h, abs_y1 + 4)))
            prev_end = by1
        if len(data_rows) < 2:
            continue

        all_rows = [header_row] + data_rows
        y_min, y_max = all_rows[0][0], all_rows[-1][1]
        sub_arr, _ = _normalize_region_crop(gray_arr, (tx0, y_min, tx1, y_max))
        sub_ink = _ink_mask(sub_arr)
        ly0 = max(0, hl.y0 - y_min - 1)
        ly1 = min(sub_ink.shape[0], hl.y1 - y_min + 2)
        if ly1 > ly0:
            sub_ink[ly0:ly1, :] = False
        rel_rows = [(max(0, r0 - y_min + 2), min(sub_ink.shape[0], r1 - y_min - 2)) for r0, r1 in all_rows]
        splits = _find_aligned_column_splits(sub_ink, rel_rows, min_gutter=14)
        if not splits:
            continue
        col_xs = [tx0] + [tx0 + sp for sp in splits] + [tx1]
        col_bounds = [(col_xs[k], col_xs[k + 1]) for k in range(len(col_xs) - 1) if (col_xs[k + 1] - col_xs[k]) >= 16]
        if len(col_bounds) >= 2:
            tbl = _build_table_region(
                gray_arr,
                row_bounds=all_rows,
                col_bounds=col_bounds,
                has_header=True,
                target_height=target_height,
                target_width=target_width,
                inset_x=2,
                inset_y=2,
            )
            if tbl is not None:
                tables.append(tbl)
                used_h[i] = True

    return tables


def _detect_closed_boxes(
    gray_arr: np.ndarray,
    h_lines: Sequence[_HSeg],
    v_lines: Sequence[_VSeg],
    claimed_bboxes: Sequence[Tuple[int, int, int, int]],
    target_height: int,
    target_width: int,
) -> List[BoxRegion]:
    """Detect closed 4-sided rectangular boxes AND shaded/tinted callout/code cards ('ruter')."""
    img_h, img_w = gray_arr.shape
    boxes: List[BoxRegion] = []
    all_claimed = list(claimed_bboxes)

    # A) 4-sided bordered hollow rectangles (supports rounded web corners up to ~16px & internal header dividers!)
    for i, top in enumerate(h_lines):
        if top.length < 56:
            continue
        # Search bottom-up so a bordered code box with an internal header divider selects its full outer rectangle!
        for bot in reversed(h_lines[i + 1 :]):
            if bot.y <= top.y + 22:
                continue
            if abs(bot.x0 - top.x0) > 16 or abs(bot.x1 - top.x1) > 16:
                continue
            bx0 = min(top.x0, bot.x0)
            bx1 = max(top.x1, bot.x1)
            by0 = top.y0
            by1 = bot.y1
            bw = bx1 - bx0 + 1
            bh = by1 - by0 + 1
            if bw < 64 or bh < 26:
                continue
            # Require matching left AND right vertical edges covering >= 68% of box height
            left_matches = [
                vl
                for vl in v_lines
                if abs(vl.x - bx0) <= 16
                and (min(vl.y1, by1 + 4) - max(vl.y0, by0 - 4)) >= 0.68 * bh
            ]
            right_matches = [
                vl
                for vl in v_lines
                if abs(vl.x - bx1) <= 16
                and (min(vl.y1, by1 + 4) - max(vl.y0, by0 - 4)) >= 0.68 * bh
            ]
            if not (left_matches and right_matches):
                continue

            # Expand outer bbox to encompass full vertical borders + rounded corners cleanly
            vl_left = min(left_matches, key=lambda v: v.x0)
            vl_right = max(right_matches, key=lambda v: v.x1)
            bx0 = min(bx0, vl_left.x0)
            bx1 = max(bx1, vl_right.x1)
            by0 = min(by0, vl_left.y0, vl_right.y0)
            by1 = max(by1, vl_left.y1, vl_right.y1)

            bbox = (max(0, bx0), max(0, by0), min(img_w, bx1 + 1), min(img_h, by1 + 1))
            if any(_bbox_overlap_ratio(bbox, cb) > 0.35 for cb in all_claimed):
                continue

            pad_x = max(5, max(vl_left.thickness, vl_right.thickness) + 3)
            pad_y = max(5, max(top.thickness, bot.thickness) + 3)
            inner = (
                min(bbox[2] - 1, bbox[0] + pad_x),
                min(bbox[3] - 1, bbox[1] + pad_y),
                max(bbox[0] + 1, bbox[2] - pad_x),
                max(bbox[1] + 1, bbox[3] - pad_y),
            )
            if (inner[2] - inner[0]) < 24 or (inner[3] - inner[1]) < 12:
                continue

            # Clear any thin full-width internal divider bar (e.g. code-box header rule) so it isn't OCR'd as garbage
            work_arr = gray_arr
            internal_hs = [
                h_in
                for h_in in h_lines
                if inner[1] + 2 <= h_in.y <= inner[3] - 2
                and h_in.length >= int(0.80 * (inner[2] - inner[0]))
            ]
            if internal_hs:
                work_arr = gray_arr.copy()
                in_bg = float(np.percentile(gray_arr[inner[1] : inner[3], inner[0] : inner[2]], 92))
                for h_in in internal_hs:
                    work_arr[max(inner[1], h_in.y0 - 1) : min(inner[3], h_in.y1 + 2), inner[0] : inner[2]] = in_bg

            chunks = _segment_subregion_chunks(
                work_arr, inner, target_height=target_height, target_width=target_width
            )
            if not chunks:
                continue
            boxes.append(BoxRegion(bbox=bbox, inner_bbox=inner, chunks=chunks))
            all_claimed.append(bbox)
            break  # outermost matching box found for this top line

    # B) Shaded / tinted callout or code card rectangles on a lighter page background
    page_bg = float(np.percentile(gray_arr, 95))
    tinted = (gray_arr < page_bg - 6.5) & (gray_arr > page_bg - 68.0)
    min_card_w = max(120, int(round(0.22 * img_w)))
    row_spans: List[List[Tuple[int, int]]] = []
    for y in range(img_h):
        # Consider pixels darker than page_bg - 6.5 (includes text inside the tinted card!)
        runs = _find_true_runs(gray_arr[y, :] < page_bg - 6.5)
        row_spans.append([(s, e) for s, e in runs if (e - s + 1) >= min_card_w])

    active_cards: List[List[int]] = []  # [y0, y1, x0, x1]
    cand_cards: List[Tuple[int, int, int, int]] = []
    for y, spans in enumerate(row_spans):
        used = [False] * len(spans)
        next_active: List[List[int]] = []
        for a in active_cards:
            matched = False
            for idx_s, (sx0, sx1) in enumerate(spans):
                if used[idx_s]:
                    continue
                if abs(sx0 - a[2]) <= 8 and abs(sx1 - a[3]) <= 8:
                    a[1] = y
                    a[2] = min(a[2], sx0)
                    a[3] = max(a[3], sx1)
                    used[idx_s] = True
                    matched = True
                    break
            if matched:
                next_active.append(a)
            else:
                if (a[1] - a[0] + 1) >= 34:
                    cand_cards.append((a[2], a[0], a[3] + 1, a[1] + 1))
        for idx_s, (sx0, sx1) in enumerate(spans):
            if not used[idx_s]:
                next_active.append([y, y, sx0, sx1])
        active_cards = next_active
    for a in active_cards:
        if (a[1] - a[0] + 1) >= 34:
            cand_cards.append((a[2], a[0], a[3] + 1, a[1] + 1))

    for bbox in cand_cards:
        bx0, by0, bx1, by1 = bbox
        bw, bh = bx1 - bx0, by1 - by0
        # Never treat the entire page as a shaded card
        if bw > 0.96 * img_w and bh > 0.90 * img_h:
            continue
        if any(_bbox_overlap_ratio(bbox, cb) > 0.35 for cb in all_claimed):
            continue
        # Confirm card is mostly uniformly tinted AND actually holds darker foreground ink inside
        sub = gray_arr[by0:by1, bx0:bx1]
        tinted_frac = float(tinted[by0:by1, bx0:bx1].mean())
        card_bg = float(np.percentile(sub, 85))
        if tinted_frac < 0.62 or card_bg > page_bg - 6.0:
            continue
        if int((sub < card_bg - 26.0).sum()) < 24:
            continue
        inner = (bx0 + 4, by0 + 4, bx1 - 4, by1 - 4)
        chunks = _segment_subregion_chunks(
            gray_arr, inner, target_height=target_height, target_width=target_width
        )
        if not chunks:
            continue
        boxes.append(BoxRegion(bbox=bbox, inner_bbox=inner, chunks=chunks))
        all_claimed.append(bbox)

    boxes.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return boxes


def segment_document_regions(
    pil_image: Image.Image,
    target_height: int = 96,
    target_width: int = 384,
    auto_invert: bool = True,
    contrast_stretch: bool = True,
) -> Tuple[List[DocumentBlock], Image.Image]:
    """Segment a screenshot into ordered `DocumentBlock`s: text/math lines, ASCII tables, and ASCII boxes."""
    gray_arr, _ = normalize_screenshot_gray(
        pil_image, auto_invert=auto_invert, contrast_stretch=contrast_stretch
    )
    norm_pil = Image.fromarray(np.clip(gray_arr, 0, 255).astype(np.uint8), mode="L")
    img_h, img_w = gray_arr.shape

    rmask = _rule_mask(gray_arr)
    h_lines = _detect_h_lines(rmask, min_len=max(56, int(0.14 * img_w)))
    v_lines = _detect_v_lines(rmask, min_len=max(26, int(0.06 * img_h)))

    tables = _detect_grid_and_hrule_tables(
        gray_arr, h_lines, v_lines, target_height=target_height, target_width=target_width
    )
    claimed = [t.bbox for t in tables]
    boxes = _detect_closed_boxes(
        gray_arr, h_lines, v_lines, claimed_bboxes=claimed, target_height=target_height, target_width=target_width
    )

    # If no tables or boxes were detected, delegate cleanly to `segment_document_image` (zero regression!)
    if not tables and not boxes:
        chunks, _ = segment_document_image(
            pil_image=pil_image,
            target_height=target_height,
            target_width=target_width,
            auto_invert=auto_invert,
            contrast_stretch=contrast_stretch,
        )
        if not chunks:
            return [], norm_pil
        return [
            DocumentBlock(
                kind="lines",
                bbox=(
                    min(c.bbox[0] for c in chunks),
                    min(c.bbox[1] for c in chunks),
                    max(c.bbox[2] for c in chunks),
                    max(c.bbox[3] for c in chunks),
                ),
                paragraph_break_before=False,
                chunks=chunks,
            )
        ], norm_pil

    # Mask out detected tables & boxes on a clean copy to extract all remaining text/math lines
    bg_fill = float(np.percentile(gray_arr, 95))
    rem_arr = gray_arr.copy()
    struct_blocks: List[DocumentBlock] = []
    for tbl in tables:
        x0, y0, x1, y1 = tbl.bbox
        rem_arr[max(0, y0 - 2) : min(img_h, y1 + 2), max(0, x0 - 2) : min(img_w, x1 + 2)] = bg_fill
        struct_blocks.append(DocumentBlock(kind="table", bbox=tbl.bbox, table=tbl))
    for bx in boxes:
        x0, y0, x1, y1 = bx.bbox
        rem_arr[max(0, y0 - 2) : min(img_h, y1 + 2), max(0, x0 - 2) : min(img_w, x1 + 2)] = bg_fill
        struct_blocks.append(DocumentBlock(kind="box", bbox=bx.bbox, chunks=bx.chunks, box=bx))

    # Segment remaining unclaimed areas into line groups split cleanly around structural blocks
    rem_mask = _strip_window_borders(_ink_mask(rem_arr))
    raw_bands = _find_true_runs(rem_mask.any(axis=1))
    line_blocks: List[DocumentBlock] = []
    if raw_bands:
        merged_bands, _ = _merge_line_bands(raw_bands, rem_mask)
        # Group consecutive non-structural bands that aren't separated by a table/box
        struct_ys = sorted((b.bbox[1], b.bbox[3]) for b in struct_blocks)
        band_groups: List[List[Tuple[int, int]]] = []
        for by0, by1 in merged_bands:
            if not band_groups:
                band_groups.append([(by0, by1)])
                continue
            prev_y1 = band_groups[-1][-1][1]
            # Split group if any table/box lies vertically between prev_y1 and by0
            has_struct_between = any(sy0 >= prev_y1 - 4 and sy1 <= by0 + 4 for sy0, sy1 in struct_ys)
            if has_struct_between:
                band_groups.append([(by0, by1)])
            else:
                band_groups[-1].append((by0, by1))

        for grp in band_groups:
            gy0 = max(0, grp[0][0] - 4)
            gy1 = min(img_h, grp[-1][1] + 5)
            chunks = _segment_subregion_chunks(
                rem_arr,
                (0, gy0, img_w, gy1),
                target_height=target_height,
                target_width=target_width,
                strip_edges=True,
            )
            if chunks:
                line_blocks.append(
                    DocumentBlock(
                        kind="lines",
                        bbox=(
                            min(c.bbox[0] for c in chunks),
                            min(c.bbox[1] for c in chunks),
                            max(c.bbox[2] for c in chunks),
                            max(c.bbox[3] for c in chunks),
                        ),
                        chunks=chunks,
                    )
                )

    all_blocks = struct_blocks + line_blocks
    all_blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    for idx in range(1, len(all_blocks)):
        all_blocks[idx].paragraph_break_before = True
    return all_blocks, norm_pil


def format_ascii_table(grid: Sequence[Sequence[str]], has_header: bool = True) -> str:
    """Format a 2D cell grid of OCR strings into a crisp, aligned pure-ASCII grid table."""
    if not grid:
        return ""
    n_cols = max((len(r) for r in grid), default=0)
    if n_cols == 0:
        return ""

    # Normalize rows and split multi-line cell values cleanly
    norm_rows: List[List[List[str]]] = []
    for row in grid:
        padded = list(row) + [""] * (n_cols - len(row))
        norm_rows.append([str(cell).strip().splitlines() or [""] for cell in padded])

    col_widths = [1] * n_cols
    for r_lines in norm_rows:
        for c_idx, lines in enumerate(r_lines):
            for ln in lines:
                col_widths[c_idx] = max(col_widths[c_idx], len(ln))

    def _rule(ch: str) -> str:
        return "+" + "+".join(ch * (w + 2) for w in col_widths) + "+"

    out: List[str] = [_rule("-")]
    for r_idx, r_lines in enumerate(norm_rows):
        row_h = max(len(lines) for lines in r_lines)
        for sub_i in range(row_h):
            parts = []
            for c_idx, lines in enumerate(r_lines):
                val = lines[sub_i] if sub_i < len(lines) else ""
                parts.append(f" {val.ljust(col_widths[c_idx])} ")
            out.append("|" + "|".join(parts) + "|")
        out.append(_rule("=" if (has_header and r_idx == 0 and len(norm_rows) > 1) else "-"))
    return "\n".join(out)


def format_ascii_box(inner_text: str, min_width: int = 0) -> str:
    """Wrap recognized interior lines inside a clean pure-ASCII rectangular box ('ASCII-rute')."""
    lines = inner_text.splitlines() if inner_text else [""]
    if not lines:
        lines = [""]
    width = max(min_width, max(len(ln) for ln in lines), 1)
    border = "+" + "-" * (width + 2) + "+"
    body = [f"| {ln.ljust(width)} |" for ln in lines]
    return "\n".join([border, *body, border])


def draw_document_regions_overlay(
    norm_gray: Image.Image,
    blocks: Sequence[DocumentBlock],
) -> Image.Image:
    """Draw color-coded overlay for lines (blue), math (green), tables (purple), and boxes (orange)."""
    vis = norm_gray.convert("RGB")
    draw = ImageDraw.Draw(vis)
    chunk_num = 1
    for blk in blocks:
        if blk.kind == "table" and blk.table is not None:
            t = blk.table
            tx0, ty0, tx1, ty1 = t.bbox
            color = (124, 58, 237)  # purple
            draw.rectangle((tx0, ty0, tx1 - 1, ty1 - 1), outline=color, width=3)
            for row_b in t.cell_bboxes:
                for cx0, cy0, cx1, cy1 in row_b:
                    draw.rectangle((cx0, cy0, cx1 - 1, cy1 - 1), outline=(167, 139, 250), width=1)
            tag = f"TABELL {t.n_rows}x{t.n_cols}"
            tw = 7 * len(tag) + 8
            draw.rectangle((tx0, max(0, ty0 - 16), tx0 + tw, max(16, ty0)), fill=color)
            draw.text((tx0 + 4, max(0, ty0 - 15)), tag, fill=(255, 255, 255))
        elif blk.kind == "box" and blk.box is not None:
            bx0, by0, bx1, by1 = blk.box.bbox
            color = (234, 88, 12)  # orange
            draw.rectangle((bx0, by0, bx1 - 1, by1 - 1), outline=color, width=3)
            tag = "RUTE"
            tw = 7 * len(tag) + 8
            draw.rectangle((bx0, max(0, by0 - 16), bx0 + tw, max(16, by0)), fill=color)
            draw.text((bx0 + 4, max(0, by0 - 15)), tag, fill=(255, 255, 255))
            for ch in blk.box.chunks:
                x0, y0, x1, y1 = ch.bbox
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(251, 146, 60), width=1)
        else:
            for ch in blk.chunks:
                x0, y0, x1, y1 = ch.bbox
                color = (16, 150, 72) if ch.is_display_math_candidate else (37, 99, 235)
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=2)
                tag = f"M{chunk_num}" if ch.is_display_math_candidate else f"{chunk_num}"
                tw = 8 * len(tag) + 6
                th = 14
                ty0 = max(0, y0 - th) if y0 >= th else y0
                draw.rectangle((x0, ty0, x0 + tw, ty0 + th), fill=color)
                draw.text((x0 + 3, ty0 + 1), tag, fill=(255, 255, 255))
                chunk_num += 1
    return vis
