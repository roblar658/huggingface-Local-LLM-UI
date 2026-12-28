r"""Lightweight pure-inference runtime for OCR Strata (2D ResNet-CNN + Transformer).

Extracted directly from `C:\dev\ocr_strata_trainer` so inference requires ONLY
`torch`, `numpy`, and `Pillow` (no training/plotting dependencies).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .config import FREE_FONT_FAMILIES, ModelConfig
from .layout import (
    DocumentBlock,
    LayoutChunk,
    format_ascii_box,
    format_ascii_table,
    segment_document_regions,
)
from .model import StratifiedOCRModel
from .tokenizer import OCRTokenizer


ID_TO_DOMAIN = {0: "text", 1: "greek", 2: "math"}
ID_TO_FONT = {idx: f.slug for idx, f in enumerate(FREE_FONT_FAMILIES)}


@dataclass(frozen=True)
class NormalizationStats:
    """Pixel normalization statistics saved inside the checkpoint."""

    mean: float
    std: float


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[StratifiedOCRModel, OCRTokenizer, NormalizationStats, ModelConfig, Dict[str, object]]:
    device = device or get_device()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_mcfg = dict(payload["model_config"])
    # Preserve backward compatibility when loading legacy stride_w=8 or 4x96 checkpoints
    raw_mcfg.setdefault("horizontal_stride", 8)
    raw_mcfg.setdefault("vertical_grid", 6 if raw_mcfg["horizontal_stride"] == 8 else 4)
    model_cfg = ModelConfig(**raw_mcfg)
    tokenizer = OCRTokenizer(payload["token_to_id"])
    norm_stats = NormalizationStats(**payload["norm_stats"])
    state_dict = payload["model_state_dict"]
    del payload
    model = StratifiedOCRModel(
        vocab_size=len(tokenizer),
        pad_id=tokenizer.pad_id,
        config=model_cfg,
    )
    model.load_state_dict(state_dict)
    del state_dict
    model = model.to(device)
    model.eval()
    return model, tokenizer, norm_stats, model_cfg, {}


def preprocess_ocr_image(
    pil_image: Image.Image,
    target_height: int = 96,
    target_width: int = 384,
    auto_invert: bool = True,
    auto_crop: bool = True,
    contrast_stretch: bool = True,
    upscale_small_text: bool = False,
    preserve_vertical_bounds: bool = False,
) -> Image.Image:
    """Prepare an arbitrary RGB/RGBA/L image (including Windows screenshots) for OCR inference."""
    if pil_image.mode in ("RGBA", "LA") or (
        pil_image.mode == "P" and "transparency" in pil_image.info
    ):
        rgba = pil_image.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = pil_image.convert("L")

    arr = np.asarray(gray, dtype=np.float32)

    if auto_invert and float(np.median(arr)) < 128.0:
        arr = 255.0 - arr

    if not auto_crop and gray.size == (target_width, target_height):
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")

    bg_level = float(np.percentile(arr, 90))
    min_level = float(np.percentile(arr, 1))

    if contrast_stretch and (bg_level - min_level) > 12.0:
        arr = 15.0 + (arr - min_level) * (235.0 / (bg_level - min_level))
        arr = np.clip(arr, 0.0, 255.0)
        bg_level = 250.0

    if auto_crop:
        ink_mask = arr < (bg_level - 28.0)
        ys, xs = np.where(ink_mask)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            if preserve_vertical_bounds:
                y0, y1 = 0, arr.shape[0]
                pad = max(3, int(round(0.08 * max(arr.shape[0], 12))))
            else:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                pad = max(3, int(round(0.08 * max(y1 - y0, 12))))
                y0 = max(0, y0 - pad)
                y1 = min(arr.shape[0], y1 + pad)
            x0 = max(0, x0 - pad)
            x1 = min(arr.shape[1], x1 + pad)
            arr = arr[y0:y1, x0:x1]

    cropped = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    w, h = cropped.size
    pad_x, pad_y = 12, 6
    max_w = target_width - 2 * pad_x
    max_h = target_height - 2 * pad_y

    if w > max_w or h > max_h:
        scale = min(max_w / max(1, w), max_h / max(1, h))
    elif upscale_small_text and h <= 36 and w <= 310:
        target_h_text = 34.0 if h < 20 else 38.0
        scale = min(1.85, target_h_text / max(1, h), max_w / max(1, w))
    elif h < 18 and w < max_w // 2:
        scale = min(28.0 / max(1, h), max_w / max(1, w))
    else:
        scale = 1.0

    if abs(scale - 1.0) > 1e-3:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        cropped = cropped.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        w, h = new_w, new_h

    canvas = Image.new("L", (target_width, target_height), 250)
    canvas.paste(cropped, ((target_width - w) // 2, (target_height - h) // 2))
    return canvas


def _looks_like_latex_formula(text: str) -> bool:
    s = text.strip()
    if not s or "$" in s:
        return False
    return ("\\" in s) or ("^{" in s) or ("_{" in s)


def _looks_like_display_env(text: str) -> bool:
    s = text.strip()
    if not s or "$" in s:
        return False
    return any(
        tag in s
        for tag in (
            r"\begin{pmatrix}",
            r"\begin{bmatrix}",
            r"\begin{Bmatrix}",
            r"\begin{vmatrix}",
            r"\begin{Vmatrix}",
            r"\begin{matrix}",
            r"\begin{cases}",
            r"\begin{align",
            r"\begin{equation",
        )
    )


def _build_decoder_guards(tokenizer: OCRTokenizer) -> Tuple[Dict[int, int], set]:
    """Build structural LaTeX guards preventing unmatched `\\end{...}` repetition loops."""
    t2i = tokenizer.token_to_id
    end_to_begin: Dict[int, int] = {}
    no_repeat: set = set()
    structural = {r"\\", "&", r"\frac", r"\sqrt", r"\sum", r"\prod", r"\lim", r"\left", r"\right"}
    for tok, tid in t2i.items():
        if tok.startswith(r"\end{"):
            b_tok = r"\begin{" + tok[5:]
            if b_tok in t2i:
                end_to_begin[tid] = t2i[b_tok]
            no_repeat.add(tid)
        elif tok.startswith(r"\begin{") or tok in structural:
            no_repeat.add(tid)
    return end_to_begin, no_repeat


def _sanitize_ocr_latex(text: str) -> str:
    """Strip unmatched stray `\\end{...}` tags if any slip through decoding."""
    if r"\end{" not in text:
        return text
    out: List[str] = []
    open_envs: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith(r"\begin{", i):
            cb = text.find("}", i + 7)
            if cb != -1:
                open_envs.append(text[i + 7 : cb])
                out.append(text[i : cb + 1])
                i = cb + 1
                continue
        if text.startswith(r"\end{", i):
            cb = text.find("}", i + 5)
            if cb != -1:
                name = text[i + 5 : cb]
                if name in open_envs:
                    idx = len(open_envs) - 1 - open_envs[::-1].index(name)
                    del open_envs[idx:]
                    out.append(text[i : cb + 1])
                i = cb + 1
                continue
        out.append(text[i])
        i += 1
    cleaned = "".join(out)
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    return cleaned.strip()


@torch.no_grad()
def infer_pil_image(
    model: StratifiedOCRModel,
    tokenizer: OCRTokenizer,
    norm_stats: NormalizationStats,
    model_cfg: ModelConfig,
    pil_image: Image.Image,
    device: torch.device,
    beam_size: int = 4,
    auto_invert: bool = True,
    auto_crop: bool = True,
    contrast_stretch: bool = True,
    upscale_small_text: bool = False,
) -> Dict[str, object]:
    """Run OCR inference on an in-memory PIL image using an already-loaded model."""
    t0 = time.perf_counter()
    preprocessed = preprocess_ocr_image(
        pil_image=pil_image,
        target_height=model_cfg.image_height,
        target_width=model_cfg.image_width,
        auto_invert=auto_invert,
        auto_crop=auto_crop,
        contrast_stretch=contrast_stretch,
        upscale_small_text=upscale_small_text,
    )

    arr = np.asarray(preprocessed, dtype=np.float32) / 255.0
    arr = (arr - norm_stats.mean) / max(norm_stats.std, 1e-4)
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

    amp_enabled = device.type == "cuda"
    amp_dt = _amp_dtype(device)
    end_to_begin, no_repeat = _build_decoder_guards(tokenizer)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_enabled):
        if beam_size > 1:
            seq_ids, aux = model.beam_search_decode(
                tensor,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                beam_size=beam_size,
                end_to_begin_ids=end_to_begin,
                no_repeat_ids=no_repeat,
            )
        else:
            ids_t, aux = model.greedy_decode(
                tensor,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                end_to_begin_ids=end_to_begin,
                no_repeat_ids=no_repeat,
            )
            seq_ids = ids_t[0].cpu().tolist()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = _sanitize_ocr_latex(tokenizer.decode(seq_ids, stop_at_eos=True).strip())
    result: Dict[str, object] = {
        "text": text,
        "mode": "single",
        "num_lines": 1 if text else 0,
        "num_chunks": 1 if text else 0,
        "inference_ms": round(elapsed_ms, 1),
        "device": str(device),
    }
    if "domain_logits" in aux:
        dom_id = int(aux["domain_logits"].argmax(dim=-1).item())
        font_id = int(aux["font_logits"].argmax(dim=-1).item())
        dom_name = ID_TO_DOMAIN.get(dom_id, "text")
        result["predicted_domain"] = dom_name
        result["predicted_font"] = ID_TO_FONT.get(font_id, "—")
        if dom_name == "math" and _looks_like_latex_formula(text):
            result["text"] = f"$${text}$$"
    return result


@torch.no_grad()
def infer_document_image(
    model: StratifiedOCRModel,
    tokenizer: OCRTokenizer,
    norm_stats: NormalizationStats,
    model_cfg: ModelConfig,
    pil_image: Image.Image,
    device: torch.device,
    beam_size: int = 4,
    auto_invert: bool = True,
    contrast_stretch: bool = True,
) -> Dict[str, object]:
    """Run full multi-line / mixed text + 2D math + ASCII table + ASCII box OCR on a screenshot."""
    t0 = time.perf_counter()
    blocks: List[DocumentBlock]
    blocks, _ = segment_document_regions(
        pil_image=pil_image,
        target_height=model_cfg.image_height,
        target_width=model_cfg.image_width,
        auto_invert=auto_invert,
        contrast_stretch=contrast_stretch,
    )
    if not blocks:
        return {
            "text": "",
            "mode": "document",
            "num_lines": 0,
            "num_chunks": 0,
            "num_tables": 0,
            "num_boxes": 0,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": str(device),
            "predicted_domain": "text",
        }

    # Single plain-line, single-chunk screenshot: delegate cleanly
    if len(blocks) == 1 and blocks[0].kind == "lines" and len(blocks[0].chunks) == 1:
        ch = blocks[0].chunks[0]
        res = infer_pil_image(
            model=model,
            tokenizer=tokenizer,
            norm_stats=norm_stats,
            model_cfg=model_cfg,
            pil_image=ch.crop,
            device=device,
            beam_size=beam_size,
            auto_invert=False,
            auto_crop=True,
            contrast_stretch=False,
            upscale_small_text=(not ch.is_display_math_candidate),
        )
        res["num_tables"] = 0
        res["num_boxes"] = 0
        return res

    # Flatten all LayoutChunks across lines, tables, and boxes while tracking provenance
    flat_chunks: List[LayoutChunk] = []
    block_chunk_refs: Dict[int, List[int]] = {}
    table_cell_refs: Dict[Tuple[int, int, int], List[int]] = {}
    num_tables = 0
    num_boxes = 0

    for b_idx, blk in enumerate(blocks):
        if blk.kind == "table" and blk.table is not None:
            num_tables += 1
            for r_idx, row_cells in enumerate(blk.table.cell_chunks):
                for c_idx, cell_chs in enumerate(row_cells):
                    refs: List[int] = []
                    for ch in cell_chs:
                        refs.append(len(flat_chunks))
                        flat_chunks.append(ch)
                    table_cell_refs[(b_idx, r_idx, c_idx)] = refs
        elif blk.kind == "box" and blk.box is not None:
            num_boxes += 1
            refs = []
            for ch in blk.box.chunks:
                refs.append(len(flat_chunks))
                flat_chunks.append(ch)
            block_chunk_refs[b_idx] = refs
        else:
            refs = []
            for ch in blk.chunks:
                refs.append(len(flat_chunks))
                flat_chunks.append(ch)
            block_chunk_refs[b_idx] = refs

    if not flat_chunks:
        return {
            "text": "",
            "mode": "document",
            "num_lines": 0,
            "num_chunks": 0,
            "num_tables": num_tables,
            "num_boxes": num_boxes,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": str(device),
            "predicted_domain": "text",
        }

    tensors: List[torch.Tensor] = []
    for ch in flat_chunks:
        prep = preprocess_ocr_image(
            pil_image=ch.crop,
            target_height=model_cfg.image_height,
            target_width=model_cfg.image_width,
            auto_invert=False,
            auto_crop=True,
            contrast_stretch=False,
            upscale_small_text=(not ch.is_display_math_candidate),
            preserve_vertical_bounds=(not ch.is_display_math_candidate),
        )
        arr = np.asarray(prep, dtype=np.float32) / 255.0
        arr = (arr - norm_stats.mean) / max(norm_stats.std, 1e-4)
        tensors.append(torch.from_numpy(arr).unsqueeze(0))

    amp_enabled = device.type == "cuda"
    amp_dt = _amp_dtype(device)
    end_to_begin, no_repeat = _build_decoder_guards(tokenizer)
    chunk_results: List[Dict[str, object]] = []

    if beam_size <= 1:
        batch_t = torch.stack(tensors, dim=0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_enabled):
            pred_ids, aux = model.greedy_decode(
                batch_t,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                end_to_begin_ids=end_to_begin,
                no_repeat_ids=no_repeat,
            )
        pred_ids_cpu = pred_ids.cpu().tolist()
        dom_preds = (
            aux["domain_logits"].argmax(dim=-1).cpu().tolist()
            if "domain_logits" in aux
            else None
        )
        for i, ch in enumerate(flat_chunks):
            txt = _sanitize_ocr_latex(tokenizer.decode(pred_ids_cpu[i], stop_at_eos=True).strip())
            entry: Dict[str, object] = {
                "line_index": ch.line_index,
                "paragraph_break_before": ch.paragraph_break_before,
                "is_display_math": ch.is_display_math_candidate,
                "text": txt,
            }
            if dom_preds is not None:
                entry["predicted_domain"] = ID_TO_DOMAIN.get(dom_preds[i], "text")
            chunk_results.append(entry)
    else:
        for i, ch in enumerate(flat_chunks):
            t_in = tensors[i].unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_enabled):
                seq_ids, aux = model.beam_search_decode(
                    t_in,
                    bos_id=tokenizer.bos_id,
                    eos_id=tokenizer.eos_id,
                    beam_size=beam_size,
                    end_to_begin_ids=end_to_begin,
                    no_repeat_ids=no_repeat,
                )
            txt = _sanitize_ocr_latex(tokenizer.decode(seq_ids, stop_at_eos=True).strip())
            entry = {
                "line_index": ch.line_index,
                "paragraph_break_before": ch.paragraph_break_before,
                "is_display_math": ch.is_display_math_candidate,
                "text": txt,
            }
            if "domain_logits" in aux:
                dom_id = int(aux["domain_logits"].argmax(dim=-1).item())
                entry["predicted_domain"] = ID_TO_DOMAIN.get(dom_id, "text")
            chunk_results.append(entry)

    def _stitch_refs(indices: Sequence[int], wrap_display_math: bool = False) -> Tuple[str, int]:
        lmap: Dict[int, List[Dict[str, object]]] = {}
        for flat_i in indices:
            cr = chunk_results[flat_i]
            lmap.setdefault(int(cr["line_index"]), []).append(cr)
        parts: List[str] = []
        for idx_pos, l_idx in enumerate(sorted(lmap.keys())):
            line_chunks = lmap[l_idx]
            line_text = " ".join(str(c["text"]) for c in line_chunks if str(c["text"]).strip())
            # Wrap standalone centered 2D math formulas in $$...$$ for native 2D rendering in the UI
            if wrap_display_math and len(line_chunks) == 1 and (
                _looks_like_display_env(line_text)
                or (
                    bool(line_chunks[0].get("is_display_math"))
                    and line_chunks[0].get("predicted_domain") == "math"
                    and _looks_like_latex_formula(line_text)
                )
            ):
                line_text = f"$${line_text}$$"
            if idx_pos > 0:
                sep = "\n\n" if bool(line_chunks[0]["paragraph_break_before"]) else "\n"
                parts.append(sep + line_text)
            else:
                parts.append(line_text)
        return "".join(parts), len(lmap)

    doc_blocks_text: List[str] = []
    total_lines = 0
    for b_idx, blk in enumerate(blocks):
        if blk.kind == "table" and blk.table is not None:
            grid: List[List[str]] = []
            for r_idx in range(blk.table.n_rows):
                row_vals: List[str] = []
                for c_idx in range(blk.table.n_cols):
                    cell_txt, _ = _stitch_refs(
                        table_cell_refs.get((b_idx, r_idx, c_idx), []),
                        wrap_display_math=False,
                    )
                    row_vals.append(cell_txt)
                grid.append(row_vals)
            tbl_ascii = format_ascii_table(grid, has_header=blk.table.has_header)
            if tbl_ascii:
                doc_blocks_text.append(tbl_ascii)
                total_lines += blk.table.n_rows
        elif blk.kind == "box" and blk.box is not None:
            inner_txt, n_ln = _stitch_refs(
                block_chunk_refs.get(b_idx, []),
                wrap_display_math=False,
            )
            if inner_txt.strip():
                doc_blocks_text.append(format_ascii_box(inner_txt))
                total_lines += max(1, n_ln)
        else:
            lines_txt, n_ln = _stitch_refs(
                block_chunk_refs.get(b_idx, []),
                wrap_display_math=True,
            )
            if lines_txt.strip():
                doc_blocks_text.append(lines_txt)
                total_lines += n_ln

    full_text = "\n\n".join(doc_blocks_text).strip()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    doms = sorted(
        {str(c["predicted_domain"]) for c in chunk_results if "predicted_domain" in c}
    )
    dom_summary = " + ".join(doms) if doms else "text"

    return {
        "text": full_text,
        "mode": "document",
        "num_lines": total_lines,
        "num_chunks": len(chunk_results),
        "num_tables": num_tables,
        "num_boxes": num_boxes,
        "inference_ms": round(elapsed_ms, 1),
        "device": str(device),
        "predicted_domain": dom_summary,
    }
