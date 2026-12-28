r"""OCR Strata persistent daemon & lightweight CLI bridge for Hugging Face Local Assistant.

Exclusively uses the custom 2D CNN + Transformer OCR model from `ocr_strata_trainer`
(with automatic live sync to `C:\dev\ocr_strata_trainer\checkpoints\best_model.pt` when
present and newer, plus a self-contained bundled fallback inside `tools/ocr_strata/`).

Also handles Windows clipboard image capture and 80x80 RGBA thumbnail generation
without importing PyTorch when invoked as a lightweight one-shot CLI helper.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageGrab

# Force UTF-8 standard I/O on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
BUNDLED_CKPT = SCRIPT_DIR / "ocr_strata" / "checkpoints" / "best_model.pt"
EXTERNAL_TRAINER_ROOT = Path(os.environ.get("OCR_STRATA_ROOT", r"C:\dev\ocr_strata_trainer"))
EXTERNAL_CKPT = EXTERNAL_TRAINER_ROOT / "checkpoints" / "best_model.pt"
EXTERNAL_SRC = EXTERNAL_TRAINER_ROOT / "src"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _save_thumbnail_raw(img: Image.Image, dest_thumb_raw: Path, size: int = 80) -> Tuple[int, int]:
    """Save an RGBA raw thumbnail (`{w},{h}\\n` + raw RGBA bytes) for egui."""
    rgb = img.convert("RGBA")
    orig_w, orig_h = rgb.size
    thumb = rgb.copy()
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    tw, th = thumb.size
    dest_thumb_raw.parent.mkdir(parents=True, exist_ok=True)
    with dest_thumb_raw.open("wb") as f:
        f.write(f"{tw},{th}\n".encode("ascii"))
        f.write(thumb.tobytes("raw", "RGBA"))
    return orig_w, orig_h


def grab_clipboard_to_files(dest_png: Path, dest_thumb_raw: Path) -> Tuple[int, int]:
    """Capture an image from the Windows clipboard (Snipping Tool bitmap or copied image file)."""
    img: Optional[Image.Image] = None
    clip = None
    for _ in range(4):
        try:
            clip = ImageGrab.grabclipboard()
            if clip is not None:
                break
        except Exception:
            pass
        time.sleep(0.04)

    if isinstance(clip, Image.Image):
        img = clip.copy()
    elif isinstance(clip, list):
        for item in clip:
            p = Path(str(item))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                with Image.open(p) as opened:
                    img = opened.copy()
                break

    if img is None and os.name == "nt":
        # PowerShell System.Windows.Forms fallback for clipboard formats Pillow misses
        dest_png.parent.mkdir(parents=True, exist_ok=True)
        escaped = str(dest_png).replace("'", "''")
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "if ([System.Windows.Forms.Clipboard]::ContainsImage()) { "
            "$img = [System.Windows.Forms.Clipboard]::GetImage(); "
            f"$img.Save('{escaped}', [System.Drawing.Imaging.ImageFormat]::Png); "
            "Write-Output 'OK_PS' }"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=0x08000000,
            )
            if "OK_PS" in res.stdout and dest_png.is_file():
                with Image.open(dest_png) as opened:
                    img = opened.copy()
        except Exception:
            pass

    if img is None:
        raise RuntimeError(
            "NO_IMAGE: Ingen bilde i utklippstavlen. Ta et skjermbilde (Win+Shift+S) først."
        )

    dest_png.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dest_png, format="PNG")
    return _save_thumbnail_raw(img, dest_thumb_raw)


def import_image_to_files(src_path: Path, dest_png: Path, dest_thumb_raw: Path) -> Tuple[int, int]:
    """Copy/normalize an arbitrary image file to PNG and write its 80x80 RGBA thumbnail."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Fant ikke bildefilen: {src_path}")
    with Image.open(src_path) as opened:
        img = opened.copy()
    dest_png.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dest_png, format="PNG")
    return _save_thumbnail_raw(img, dest_thumb_raw)


def make_thumbnail_only(src_path: Path, dest_thumb_raw: Path) -> Tuple[int, int]:
    """Create an 80x80 RGBA raw thumbnail for an existing image file."""
    if not src_path.is_file():
        raise FileNotFoundError(f"Fant ikke bildefilen: {src_path}")
    with Image.open(src_path) as opened:
        return _save_thumbnail_raw(opened, dest_thumb_raw)


def resolve_checkpoint_and_syspath() -> Path:
    """Resolve checkpoint path (preferring newer live `ocr_strata_trainer` checkpoint if present)."""
    env_ckpt = os.environ.get("OCR_STRATA_CHECKPOINT", "").strip()
    if env_ckpt:
        p = Path(env_ckpt)
        if p.is_file():
            _ensure_ocr_strata_import_path(prefer_external=EXTERNAL_SRC.is_dir())
            return p

    use_external = False
    ckpt_path: Optional[Path] = None

    if EXTERNAL_CKPT.is_file() and BUNDLED_CKPT.is_file():
        if EXTERNAL_CKPT.stat().st_mtime >= BUNDLED_CKPT.stat().st_mtime:
            ckpt_path = EXTERNAL_CKPT
            use_external = EXTERNAL_SRC.is_dir()
        else:
            ckpt_path = BUNDLED_CKPT
    elif EXTERNAL_CKPT.is_file():
        ckpt_path = EXTERNAL_CKPT
        use_external = EXTERNAL_SRC.is_dir()
    elif BUNDLED_CKPT.is_file():
        ckpt_path = BUNDLED_CKPT

    if ckpt_path is None:
        raise FileNotFoundError(
            f"Fant ikke OCR Strata-modellfil (søkte {EXTERNAL_CKPT} og {BUNDLED_CKPT})."
        )

    _ensure_ocr_strata_import_path(prefer_external=use_external)
    return ckpt_path


def _ensure_ocr_strata_import_path(prefer_external: bool = False) -> None:
    """Configure sys.path so `ocr_strata` loads cleanly (with bundled fallback)."""
    bundled_root = str(SCRIPT_DIR)
    if bundled_root not in sys.path:
        sys.path.insert(0, bundled_root)
    if prefer_external and EXTERNAL_SRC.is_dir():
        ext_str = str(EXTERNAL_SRC)
        # Keep bundled inference.py available, while allowing external updated model/layout if synced
        if ext_str not in sys.path:
            sys.path.append(ext_str)


class OCRStrataRuntime:
    """Holds the loaded 2D CNN + Transformer OCR model warm in GPU/CPU memory."""

    def __init__(self, checkpoint_path: Optional[Path] = None) -> None:
        self.checkpoint_path = checkpoint_path or resolve_checkpoint_and_syspath()
        import torch  # delayed import so CLI clipboard helpers stay instant
        from ocr_strata.inference import (
            get_device,
            infer_document_image,
            infer_pil_image,
            load_checkpoint,
        )

        self._torch = torch
        self._infer_document = infer_document_image
        self._infer_single = infer_pil_image

        prefer_cpu = os.environ.get("OCR_STRATA_DEVICE", "").strip().lower() == "cpu"
        self.device = get_device(prefer_cuda=not prefer_cpu)
        try:
            self.model, self.tokenizer, self.norm_stats, self.model_cfg, _ = load_checkpoint(
                self.checkpoint_path, device=self.device
            )
        except RuntimeError:
            # Graceful fallback to CPU if CUDA is unavailable or OOM
            self.device = torch.device("cpu")
            self.model, self.tokenizer, self.norm_stats, self.model_cfg, _ = load_checkpoint(
                self.checkpoint_path, device=self.device
            )

    def _move_to_cpu(self) -> None:
        self.device = self._torch.device("cpu")
        self.model = self.model.to(self.device)
        if self._torch.cuda.is_available():
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass

    def recognize(
        self,
        image_path: Path,
        document_mode: bool = True,
        beam_size: int = 4,
    ) -> dict:
        if not image_path.is_file():
            raise FileNotFoundError(f"Fant ikke bildefilen: {image_path}")

        with Image.open(image_path) as opened:
            img = opened.copy()

        def _run_once() -> dict:
            if document_mode:
                return self._infer_document(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    norm_stats=self.norm_stats,
                    model_cfg=self.model_cfg,
                    pil_image=img,
                    device=self.device,
                    beam_size=beam_size,
                    auto_invert=True,
                    contrast_stretch=True,
                )
            return self._infer_single(
                model=self.model,
                tokenizer=self.tokenizer,
                norm_stats=self.norm_stats,
                model_cfg=self.model_cfg,
                pil_image=img,
                device=self.device,
                beam_size=beam_size,
                auto_invert=True,
                auto_crop=True,
                contrast_stretch=True,
                upscale_small_text=True,
            )

        try:
            res = _run_once()
        except RuntimeError as e:
            if self.device.type == "cuda" and "out of memory" in str(e).lower():
                self._move_to_cpu()
                res = _run_once()
            else:
                raise

        dev_label = "CUDA" if self.device.type == "cuda" else "CPU"
        v_grid = getattr(self.model_cfg, "vertical_grid", 4)
        h_grid = self.model_cfg.image_width // max(1, getattr(self.model_cfg, "horizontal_stride", 4))
        mode_label = (
            f"beam={beam_size}" if (document_mode and beam_size > 1)
            else ("greedy" if document_mode else f"linje, beam={beam_size}")
        )
        n_tables = int(res.get("num_tables", 0) or 0)
        n_boxes = int(res.get("num_boxes", 0) or 0)
        struct_parts = []
        if n_tables > 0:
            struct_parts.append(f"{n_tables} tabell" if n_tables == 1 else f"{n_tables} tabeller")
        if n_boxes > 0:
            struct_parts.append(f"{n_boxes} rute" if n_boxes == 1 else f"{n_boxes} ruter")
        struct_suffix = f", {', '.join(struct_parts)}" if struct_parts else ""
        res["engine"] = f"OCR Strata {v_grid}x{h_grid} ({dev_label}, {mode_label}{struct_suffix})"
        res["checkpoint"] = str(self.checkpoint_path)
        return res


def run_daemon_server() -> None:
    """Persistent JSON-lines background server keeping the PyTorch model warm in memory."""
    try:
        runtime = OCRStrataRuntime()
        sys.stdout.write(
            json.dumps(
                {
                    "ready": True,
                    "device": str(runtime.device),
                    "checkpoint": str(runtime.checkpoint_path),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(
            json.dumps({"ready": False, "error": str(e)}, ensure_ascii=False) + "\n"
        )
        sys.stdout.flush()
        sys.exit(1)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        if line == "__QUIT__":
            break
        try:
            req = json.loads(line)
            cmd = req.get("cmd", "ocr")
            if cmd == "quit":
                break
            if cmd == "grab_clipboard":
                w, h = grab_clipboard_to_files(
                    Path(req["dest_png"]), Path(req["dest_thumb"])
                )
                resp = {"ok": True, "width": w, "height": h}
            elif cmd == "make_thumb":
                w, h = import_image_to_files(
                    Path(req["src_path"]),
                    Path(req["dest_png"]),
                    Path(req["dest_thumb"]),
                )
                resp = {"ok": True, "width": w, "height": h}
            else:
                res = runtime.recognize(
                    image_path=Path(req["path"]),
                    document_mode=bool(req.get("document_mode", True)),
                    beam_size=int(req.get("beam_size", 4)),
                )
                resp = {
                    "ok": True,
                    "text": res.get("text", ""),
                    "engine": res.get("engine", "OCR Strata"),
                    "inference_ms": res.get("inference_ms", 0.0),
                    "domain": res.get("predicted_domain", "text"),
                    "num_lines": res.get("num_lines", 0),
                    "num_chunks": res.get("num_chunks", 0),
                    "num_tables": res.get("num_tables", 0),
                    "num_boxes": res.get("num_boxes", 0),
                }
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(
                json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False) + "\n"
            )
            sys.stdout.flush()


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "--serve":
        run_daemon_server()
        return 0

    if len(argv) >= 4 and argv[1] == "--grab-clipboard":
        try:
            w, h = grab_clipboard_to_files(Path(argv[2]), Path(argv[3]))
            print(f"OK {w} {h}")
            return 0
        except Exception as e:
            sys.stderr.write(f"{e}\n")
            return 1

    if len(argv) >= 5 and argv[1] == "--import-image":
        try:
            w, h = import_image_to_files(Path(argv[2]), Path(argv[3]), Path(argv[4]))
            print(f"OK {w} {h}")
            return 0
        except Exception as e:
            sys.stderr.write(f"{e}\n")
            return 1

    if len(argv) >= 4 and argv[1] == "--make-thumb":
        try:
            w, h = make_thumbnail_only(Path(argv[2]), Path(argv[3]))
            print(f"OK {w} {h}")
            return 0
        except Exception as e:
            sys.stderr.write(f"{e}\n")
            return 1

    if len(argv) >= 2 and ("--ocr" in argv[1:] or Path(argv[-1]).is_file()):
        as_json = "--json" in argv[1:]
        single_mode = "--single" in argv[1:]
        beam_size = 4
        positional = []
        i = 1
        while i < len(argv):
            a = argv[i]
            if a in ("--ocr", "--json", "--document", "--single"):
                i += 1
            elif a == "--beam" and i + 1 < len(argv):
                beam_size = max(1, int(argv[i + 1]))
                i += 2
            else:
                positional.append(a)
                i += 1
        if not positional:
            sys.stderr.write("Mangler bildefil.\n")
            return 1
        try:
            runtime = OCRStrataRuntime()
            res = runtime.recognize(
                image_path=Path(positional[0]),
                document_mode=not single_mode,
                beam_size=beam_size,
            )
            if as_json:
                print(json.dumps(res, ensure_ascii=False))
            else:
                print(res.get("text", ""))
            return 0
        except Exception as e:
            sys.stderr.write(f"OCR_ERROR: {e}\n")
            return 1

    sys.stderr.write(
        "Bruk: ocr_strata_server.py --serve | --grab-clipboard <png> <thumb> | "
        "--import-image <src> <png> <thumb> | --make-thumb <src> <thumb> | "
        "--ocr [--json] [--document|--single] [--beam N] <image>\n"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
