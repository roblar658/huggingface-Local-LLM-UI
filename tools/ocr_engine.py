import json
import os
import re
import sys
import time

# Bruk 4 tråder for rask ONNX CPU-inferens uten å overbelaste systemet samtidig som LLM kjører
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

# Tving UTF-8 standard I/O på Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

from PIL import Image, ImageGrab

try:
    import cv2
except Exception:
    cv2 = None

import numpy as np

_RAPID_ENGINE = None


def get_rapid_engine():
    global _RAPID_ENGINE
    if _RAPID_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        try:
            _RAPID_ENGINE = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)
        except Exception:
            _RAPID_ENGINE = RapidOCR()
    return _RAPID_ENGINE


def grab_clipboard_to_files(dest_img_path, dest_thumb_raw):
    try:
        clip = None
        for _ in range(4):
            try:
                clip = ImageGrab.grabclipboard()
                if clip is not None:
                    break
            except Exception:
                pass
            time.sleep(0.05)

        img = None
        if isinstance(clip, Image.Image):
            img = clip
        elif isinstance(clip, list):
            for f in clip:
                if (
                    isinstance(f, str)
                    and os.path.exists(f)
                    and f.lower().endswith(
                        (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff")
                    )
                ):
                    img = Image.open(f)
                    break

        if img is None:
            try:
                import subprocess

                ps_script = f'''
Add-Type -AssemblyName System.Windows.Forms
if ([System.Windows.Forms.Clipboard]::ContainsImage()) {{
    $img = [System.Windows.Forms.Clipboard]::GetImage()
    $img.Save("{dest_img_path}", [System.Drawing.Imaging.ImageFormat]::Png)
    Write-Output "OK_PS"
}}
'''
                ps_out = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        ps_script,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                if "OK_PS" in ps_out.stdout and os.path.exists(dest_img_path):
                    img = Image.open(dest_img_path)
            except Exception:
                pass

        if img is None:
            sys.stderr.write("NO_IMAGE: Ingen bilde funnet i utklippstavlen.\n")
            sys.exit(2)

        rgb_img = flatten_to_rgb(img)
        rgb_img.save(dest_img_path, "PNG")

        thumb = rgb_img.convert("RGBA")
        thumb.thumbnail((80, 80), Image.Resampling.LANCZOS)
        w, h = thumb.size

        with open(dest_thumb_raw, "wb") as f:
            header = f"{w},{h}\n".encode("ascii")
            f.write(header)
            f.write(thumb.tobytes())

        print(f"OK {w} {h}")
        sys.exit(0)
    except Exception as e:
        sys.stderr.write(f"ERROR: {e}\n")
        sys.exit(1)


def flatten_to_rgb(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        alpha = img.convert("RGBA")
        bg = Image.new("RGBA", alpha.size, (255, 255, 255, 255))
        bg.paste(alpha, mask=alpha)
        return bg.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def preprocess_for_rapidocr(img_rgb: np.ndarray, force_invert: bool = False):
    """
    Intelligent bildeforbehandling (OpenCV + NumPy) for maksimal OCR-nøyaktighet på:
    - Mørk modus (VS Code, terminaler, Discord, mørke nettsider -> auto-invertering!)
    - Lav kontrast / uskarpe PDF-skjermbilder (CLAHE + mild unsharp mask!)
    - Små / tett beskårne utklipp (adaptiv 2x-3x oppskalering + 32px hvit ramme!)
    """
    h, w = img_rgb.shape[:2]

    # 1. Analyser kant- og global luminans for å detektere mørk modus og lav kontrast
    gray = (
        cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        if cv2 is not None
        else np.dot(img_rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
    )
    bh = max(4, h // 20)
    bw = max(4, w // 20)
    border_pixels = np.concatenate(
        [
            gray[:bh, :].ravel(),
            gray[-bh:, :].ravel(),
            gray[:, :bw].ravel(),
            gray[:, -bw:].ravel(),
        ]
    )
    border_med = float(np.median(border_pixels))
    p02, p98 = np.percentile(gray, [2, 98])
    is_dark = force_invert or (border_med < 120.0)
    is_low_contrast = (p98 - p02) < 155.0

    work = img_rgb.copy()

    # 2. Mørk modus -> konverter til høy-kontrast sort tekst på hvit bakgrunn
    if is_dark:
        # Bruk gråskala-invertering slik at syntaksfarget kode (blå/grønn/oransje på mørk bakgrunn)
        # blir jevnt mørk og skarp i stedet for lyse pastellfarger etter RGB-invertering!
        inv_gray = 255 - gray
        lo, hi = np.percentile(inv_gray, [1, 98])
        if hi - lo > 12:
            norm = np.clip((inv_gray.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
            # Stram til slik at mørk tekst blir skarp og bakgrunn blir helt hvit
            norm = np.power(norm, 1.25)
            inv_gray = (norm * 255.0).astype(np.uint8)
        work = np.stack([inv_gray, inv_gray, inv_gray], axis=-1)
    elif is_low_contrast and cv2 is not None:
        # Lav kontrast (f.eks. lys grå tekst på grå UI): strekk luminans + CLAHE
        lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB)
        l_ch = lab[:, :, 0]
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_ch)
        lo, hi = np.percentile(l_enh, [1, 98])
        if hi - lo > 12:
            norm = np.clip((l_enh.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
            norm = np.power(norm, 1.35)
            l_enh = (norm * 255.0).astype(np.uint8)
        lab[:, :, 0] = l_enh
        work = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # 3. Adaptiv oppskalering (3x på helt små/tette utklipp som 12px matte/kode, 1.6x på mellomstore)
    scale = 1.0
    if h < 100 or w < 420:
        scale = 3.0
    elif h < 260 or w < 780:
        scale = 1.6
    elif h < 500 and w < 1100:
        scale = 1.25

    # Hold total oppløsning rask (maks ~1800px på lengste side for DBNet)
    max_side = 1800.0
    if max(w * scale, h * scale) > max_side:
        scale = max(1.0, min(max_side / max(1, w), max_side / max(1, h)))

    if scale > 1.01:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        if cv2 is not None:
            work = cv2.resize(work, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            work = np.array(
                Image.fromarray(work).resize((new_w, new_h), Image.Resampling.BICUBIC)
            )

    # 4. Mild unsharp masking (redder svakt uskarpe skjermbilder og små kodesymboler)
    if cv2 is not None and (is_low_contrast or scale >= 2.0):
        blur = cv2.GaussianBlur(work, (0, 0), sigmaX=1.0)
        strength = 0.55 if is_low_contrast else 0.30
        work = cv2.addWeighted(work, 1.0 + strength, blur, -strength, 0)

    # 5. Legg alltid på hvit ramme slik at DBNet aldri kutter tegn helt inntil bildekanten (f.eks. '}' eller 'C:\dev.')
    border_px = 32
    if cv2 is not None:
        work = cv2.copyMakeBorder(
            work,
            border_px,
            border_px,
            border_px,
            border_px,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
    else:
        work = np.pad(
            work,
            ((border_px, border_px), (border_px, border_px), (0, 0)),
            mode="constant",
            constant_values=255,
        )

    return work, scale, float(border_px), is_dark


def _is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return (
        (0x4E00 <= o <= 0x9FFF)
        or (0x3400 <= o <= 0x4DBF)
        or (0x3000 <= o <= 0x303F)
        or (0xFF00 <= o <= 0xFFEF)
    )


def extract_boxes_from_rapidocr(result, scale=1.0, border=0.0):
    boxes = []
    if not result:
        return boxes
    for item in result:
        bbox, text, score = item
        text = text.strip()
        if not text:
            continue
        try:
            score_f = float(score)
        except Exception:
            score_f = 1.0

        # Filtrer ut lav-tillits støy fra UI-ikoner/rammer, men behold korte kode-/matte-symboler
        is_short_op = len(text) <= 3 and any(
            c in "{}[]()<>!=+-*/&|;:,0123456789≤≥≠→" for c in text
        )
        min_score = 0.25 if is_short_op else 0.42
        if score_f < min_score:
            continue

        ys = [(p[1] - border) / scale for p in bbox]
        xs = [(p[0] - border) / scale for p in bbox]
        top = min(ys)
        bottom = max(ys)
        left = min(xs)
        right = max(xs)
        height = max(1.0, bottom - top)
        width = max(1.0, right - left)
        boxes.append(
            {
                "top": top,
                "bottom": bottom,
                "left": left,
                "right": right,
                "height": height,
                "width": width,
                "center_y": (top + bottom) * 0.5,
                "text": text,
                "score": score_f,
            }
        )

    # Fjern falske kinesiske CJK-hallusinasjoner fra ch_PP-OCRv3 når dokumentet er latinsk/norsk/kode!
    if boxes:
        total_chars = sum(len(b["text"]) for b in boxes)
        cjk_chars = sum(sum(1 for c in b["text"] if _is_cjk_char(c)) for b in boxes)
        latin_chars = sum(
            sum(1 for c in b["text"] if c.isascii() and c.isalnum()) for b in boxes
        )
        if latin_chars > 0 and (cjk_chars / max(1, total_chars)) < 0.25:
            cleaned = []
            for b in boxes:
                b_cjk = sum(1 for c in b["text"] if _is_cjk_char(c))
                # Hvis hele boksen er lav-tillits CJK-støy på et latinsk bilde, hopp over
                if b_cjk == len(b["text"]) and b["score"] < 0.85:
                    continue
                cleaned.append(b)
            boxes = cleaned

    return boxes


def _box_2d_overlap_ratio(a, b) -> float:
    ix1 = max(a["left"], b["left"])
    iy1 = max(a["top"], b["top"])
    ix2 = min(a["right"], b["right"])
    iy2 = min(a["bottom"], b["bottom"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    min_area = max(1.0, min(a["width"] * a["height"], b["width"] * b["height"]))
    return inter / min_area


def _normalize_homoglyph_num(tok: str) -> str:
    out = []
    for ch in tok:
        if ch in ("i", "I", "l", "|"):
            out.append("1")
        elif ch in ("o", "O"):
            out.append("0")
        else:
            out.append(ch)
    return "".join(out)


def fix_ocr_numeric_traps(text: str) -> str:
    """
    Korrigerer velkjente OCR-feiltolkninger i kode, Windows-stier og old-style tall:
    - 'else o.' / 'return o;' / '= o;' -> '0'
    - 'C:Idev' / 'C:ldev' -> 'C:\\dev' (Windows drive-path backslash)
    - Georgia old-style tall ('ioo', '1oo', 'i00') og intervalluttrykk ('between l and ioo')
    """
    # 1. Utbedre avkuttet "l be between" -> "will be between"
    text = re.sub(r"(?i)\bl\s+be\s+between\b", "will be between", text)

    # 2. Windows filsti der backslash '\' feilleses som 'I', 'l' eller '|' etter stasjonsbokstav (f.eks. C:Idev -> C:\dev)
    text = re.sub(r"\b([A-Za-z]):[Il|]([A-Za-z_])", r"\1:\\\2", text)

    # 3. Kode/tall-feller: "else o.", "return o;", "= o;", "in o..n" (Rust range)
    text = re.sub(r"\b(else|return)\s+[oO]\b(?=[.;,\s]|$)", r"\1 0", text)
    text = re.sub(r"=\s*[oO]\s*;", "= 0;", text)
    text = re.sub(r"\b[oO]\.\.", "0..", text)

    # 4. Tierpotenser og old-style '1'/'0'-homoglyfer: ioo, i00, 1oo, l00, I00 -> 100
    def _replace_pow10(m):
        return "1" + ("0" * len(m.group(2)))

    text = re.sub(r"\b([1iIl])([0oO]{2,10})\b", _replace_pow10, text)
    text = re.sub(r"\b([iIl])(0{1,10})\b", _replace_pow10, text)

    # 5. Sifre etterfulgt av 'o'/'O' (f.eks. 1o -> 10, 5o -> 50, 10o -> 100)
    text = re.sub(
        r"\b(\d+)([oO]+)\b", lambda m: m.group(1) + ("0" * len(m.group(2))), text
    )

    # 6. 'o'/'O' etterfulgt av sifre (f.eks. o5 -> 05)
    text = re.sub(
        r"\b([oO]+)(\d+)\b", lambda m: ("0" * len(m.group(1))) + m.group(2), text
    )

    # 7. Intervall-uttrykk: "between X and Y" / "from X to Y" / "mellom X og Y"
    def _fix_range(m):
        w1, a, w2, b = m.group(1), m.group(2), m.group(3), m.group(4)
        a_norm = _normalize_homoglyph_num(a)
        b_norm = _normalize_homoglyph_num(b)
        if a_norm.isdigit() and b_norm.isdigit():
            return f"{w1} {a_norm} {w2} {b_norm}"
        return m.group(0)

    text = re.sub(
        r"(?i)\b(between|from|mellom|fra)\s+([0-9iIl|oO]+)\s+(and|to|og|til)\s+([0-9iIl|oO]+)\b",
        _fix_range,
        text,
    )

    # 8. Ulikheter: "l <= C" eller "A <= ioo"
    text = re.sub(
        r"\b([1iIl][0oO]*)\b(?=\s*(?:[≤≥<>]|<=|>=))",
        lambda m: _normalize_homoglyph_num(m.group(1)),
        text,
    )
    text = re.sub(
        r"(?:<=|>=|[≤≥<>])\s*\b([1iIl][0oO]+|l)\b",
        lambda m: m.group(0)[: -len(m.group(1))] + _normalize_homoglyph_num(m.group(1)),
        text,
    )

    # 9. Legg til manglende mellomrom mellom tall og enhet (f.eks. 5.0GB -> 5.0 GB)
    text = re.sub(r"\b(\d+(?:\.\d+)?)(GB|MB|KB|TB|ms|Hz|GHz)\b", r"\1 \2", text)

    return text


def reconstruct_layout(boxes) -> str:
    if not boxes:
        return ""

    rows = []
    for b in sorted(boxes, key=lambda x: (x["top"], x["left"])):
        best_row = None
        best_score = 0.0
        for r in rows:
            r_top = min(item["top"] for item in r)
            r_bottom = max(item["bottom"] for item in r)
            r_height = max(1.0, r_bottom - r_top)
            ov = max(0.0, min(b["bottom"], r_bottom) - max(b["top"], r_top))
            min_h = min(b["height"], r_height)
            ratio = (ov / min_h) if min_h > 0 else 0.0
            row_cy = sum(item["center_y"] for item in r) / len(r)
            center_close = abs(b["center_y"] - row_cy) <= max(b["height"], r_height) * 0.45

            if ratio > 0.35 or center_close:
                sc = ratio + (0.25 if center_close else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_row = r

        if best_row is not None:
            best_row.append(b)
        else:
            rows.append([b])

    rows.sort(key=lambda r: sum(b["center_y"] for b in r) / len(r))

    avg_height = sum(b["height"] for b in boxes) / len(boxes)
    avg_char_w = max(5.0, avg_height * 0.50)
    global_min_left = min(b["left"] for b in boxes)

    formatted_rows = []
    last_row_bottom = None

    for r in rows:
        r.sort(key=lambda b: b["left"])
        r_top = min(b["top"] for b in r)
        r_bottom = max(b["bottom"] for b in r)

        if last_row_bottom is not None:
            v_gap = r_top - last_row_bottom
            if v_gap > avg_height * 1.45:
                formatted_rows.append("")
        last_row_bottom = r_bottom

        # Bevar kodeinnrykk relativt til venstremargen
        prefix = ""
        indent_px = r[0]["left"] - global_min_left
        if indent_px > avg_char_w * 1.8 and len(rows) >= 2:
            indent_spaces = min(24, int(round(indent_px / avg_char_w)))
            indent_spaces = max(2, (indent_spaces // 2) * 2)
            prefix = " " * indent_spaces

        row_str = ""
        last_item = None
        for b in r:
            t = b["text"].strip()
            if not t:
                continue
            if last_item is None:
                row_str = prefix + t
            else:
                h_gap = max(0.0, b["left"] - last_item["right"])
                char_w = max(5.0, last_item["height"] * 0.48)
                if h_gap > char_w * 2.8:
                    spacing = "    "
                elif h_gap > char_w * 0.25:
                    spacing = " "
                else:
                    prev_end = last_item["text"].strip()[-1]
                    cur_start = t[0]
                    glue = (cur_start in ".,;:)]}?!") or (prev_end in "([{\\/")
                    spacing = "" if glue else " "
                row_str += spacing + t
            last_item = b

        if row_str:
            formatted_rows.append(row_str)

    output = "\n".join(formatted_rows).strip()
    return fix_ocr_numeric_traps(output)


def recognize_image_to_text(image_path: str) -> str:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"FILE_NOT_FOUND: {image_path}")

    img = flatten_to_rgb(Image.open(image_path))
    img_np = np.array(img)
    engine = get_rapid_engine()

    # Pass 1: Forbehandlet bilde (mørk-modus auto-invertering, CLAHE ved lav kontrast,
    # adaptiv 2x-3x oppskalering, 32px hvit ramme, mild unsharp mask!)
    prep_img, scale, border_px, was_dark = preprocess_for_rapidocr(img_np)
    result_1, _ = engine(
        prep_img,
        use_cls=False,
        box_thresh=0.35,
        unclip_ratio=1.75,
    )
    boxes = extract_boxes_from_rapidocr(result_1, scale=scale, border=border_px)

    # Pass 2 (kun ved reelt tom gjenkjenning eller stort uforklarlig hull > 1.9x linjehøyde)
    need_rescue = len(boxes) == 0
    if len(boxes) >= 2:
        sorted_b = sorted(boxes, key=lambda b: b["top"])
        avg_h = sum(b["height"] for b in sorted_b) / len(sorted_b)
        for i in range(len(sorted_b) - 1):
            gap = sorted_b[i + 1]["top"] - sorted_b[i]["bottom"]
            if gap > avg_h * 1.9:
                need_rescue = True
                break

    if need_rescue:
        res_2, _ = engine(
            prep_img,
            use_cls=False,
            box_thresh=0.22,
            unclip_ratio=2.0,
        )
        boxes_2 = extract_boxes_from_rapidocr(res_2, scale=scale, border=border_px)
        # FIKSET 2D-overlappsjekk (både X og Y! Kaster aldri lenger venstre/høyre kolonner!)
        for b2 in boxes_2:
            if not any(_box_2d_overlap_ratio(b1, b2) > 0.30 for b1 in boxes):
                boxes.append(b2)

    # Redningspass 3: hvis fortsatt helt tom og bildet ikke ble invertert, prøv invertert
    if not boxes and not was_dark:
        inv_img, inv_scale, inv_border, _ = preprocess_for_rapidocr(
            img_np, force_invert=True
        )
        res_inv, _ = engine(inv_img, use_cls=False, box_thresh=0.30, unclip_ratio=1.8)
        boxes = extract_boxes_from_rapidocr(res_inv, scale=inv_scale, border=inv_border)

    return reconstruct_layout(boxes)


def run_daemon_server():
    """
    Persistent JSON-lines bakgrunnstjeneste (`--serve`):
    Holder RapidOCR + ONNX Runtime varm i minnet slik at hvert bilde tar ~200–450 ms
    i stedet for 10–17 sekunder kaldstart per bilde!
    """
    # Last inn motoren med en gang ved oppstart og signaliser READY
    try:
        get_rapid_engine()
        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(json.dumps({"ready": False, "error": str(e)}) + "\n")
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
            path = req.get("path", "")
            text = recognize_image_to_text(path)
            sys.stdout.write(
                json.dumps({"ok": True, "text": text}, ensure_ascii=False) + "\n"
            )
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(
                json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False) + "\n"
            )
            sys.stdout.flush()


def run_ocr_on_file(image_path: str):
    try:
        output = recognize_image_to_text(image_path)
        if output:
            print(output)
    except FileNotFoundError as e:
        sys.stderr.write(f"{e}\n")
        sys.exit(2)
    except Exception as e:
        sys.stderr.write(f"OCR_ERROR: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--serve":
        run_daemon_server()
    elif len(sys.argv) >= 4 and sys.argv[1] == "--grab-clipboard":
        grab_clipboard_to_files(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 2:
        img_path = (
            sys.argv[2]
            if sys.argv[1] == "--ocr" and len(sys.argv) >= 3
            else sys.argv[1]
        )
        run_ocr_on_file(img_path)
    else:
        sys.stderr.write(
            "Bruk: ocr_engine.py --serve | --grab-clipboard <dest_img> <dest_thumb> | --ocr <image_path>\n"
        )
        sys.exit(1)
