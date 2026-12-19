import json
import os
import re
import sys
import time
import unicodedata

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


def _normalize_numeric_dashes(text: str) -> str:
    if not text:
        return text
    return re.sub(r"(?<!\w)[\u2012\u2013\u2014\u2015\u2212](?=\d)", "-", text)


def _median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 == 1 else 0.5 * (float(s[m - 1]) + float(s[m]))


def rescue_isolated_glyphs_cv2(engine, prep_img: np.ndarray, existing_boxes, scale: float, border_px: float):
    """
    Redder isolerte enkeltsifre (f.eks. '5', '1', '4', '3'), negative tall ('-4') og korte
    kode-/matematikk-symboler som DBNet sin polygon-detektor ofte filtrerer bort som for små!
    Kjører direkte på `prep_img` (allerede kontrastforsterket og mørk-modus-invertert).
    """
    if cv2 is None or not hasattr(engine, "text_recognizer"):
        return []

    gray = cv2.cvtColor(prep_img, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape[:2]
    if H < 16 or W < 16:
        return []

    # Rask lokal bakgrunnsestimering på 0.5x nedskalert bilde (<3 ms selv på 1800px bilder!)
    small_w = max(8, W // 2)
    small_h = max(8, H // 2)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    k_small = max(11, min(31, int(round(13.0 * scale)) | 1))
    bg_small = cv2.medianBlur(small, k_small)
    bg_local = cv2.resize(bg_small, (W, H), interpolation=cv2.INTER_LINEAR)

    # I prep_img er tekst ALLTID mørk på lys bakgrunn
    diff = np.clip(bg_local.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    mask = (diff > 32).astype(np.uint8) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    det_prep = [
        (
            b["left"] * scale + border_px,
            b["top"] * scale + border_px,
            b["right"] * scale + border_px,
            b["bottom"] * scale + border_px,
        )
        for b in existing_boxes
    ]

    def _is_covered(x, y, w, h):
        cx = x + w * 0.5
        cy = y + h * 0.5
        for x0, y0, x1, y1 in det_prep:
            if (x0 - 2.5) <= cx <= (x1 + 2.5) and (y0 - 2.5) <= cy <= (y1 + 2.5):
                return True
        return False

    def _touches_existing_on_row(x0, y0, x1, y1, margin_px):
        gh = max(1.0, float(y1 - y0))
        for dx0, dy0, dx1, dy1 in det_prep:
            ov_y = max(0.0, min(float(y1), dy1) - max(float(y0), dy0))
            if ov_y / min(gh, max(1.0, dy1 - dy0)) < 0.30:
                continue
            h_dist = max(dx0 - float(x1), float(x0) - dx1)
            if h_dist <= margin_px:
                return True
        return False

    ref_h = _median([b["height"] for b in existing_boxes]) if existing_boxes else 14.0
    min_orig_h = max(5.5, min(10.0, ref_h * 0.28))
    max_orig_h = max(48.0, ref_h * 2.2)
    max_orig_w = max(40.0, ref_h * 2.4)

    glyphs = []
    dashes = []
    margin_lim = border_px * 0.45

    for i in range(1, num_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])

        if x < margin_lim or y < margin_lim or (x + w) > (W - margin_lim) or (y + h) > (H - margin_lim):
            continue
        if _is_covered(x, y, w, h):
            continue

        orig_w = w / scale
        orig_h = h / scale
        if orig_w > max_orig_w or orig_h > max_orig_h:
            continue

        fill = area / max(1.0, float(w * h))
        aspect = orig_w / max(0.5, orig_h)

        if 2.0 <= orig_w <= max_orig_w and min_orig_h <= orig_h <= max_orig_h:
            # Utelukk helt fylte UI-knapper/prikker og ultratynne rammer
            if 0.10 <= fill <= 0.88 and 0.12 <= aspect <= 3.2 and area >= max(6, int(6 * scale)):
                glyphs.append([x, y, x + w, y + h])
        elif 2.8 <= orig_w <= 16.0 and 0.8 <= orig_h <= 4.8 and aspect >= 1.6 and area >= max(3, int(3 * scale)):
            dashes.append([x, y, x + w, y + h])

    if not glyphs or len(glyphs) > 140:
        return []

    # Fest minustegn ('-') direkte til venstre for et udekket siffer (f.eks. '-4')
    merged = [list(g) for g in glyphs]
    for dx0, dy0, dx1, dy1 in dashes:
        dcy = (dy0 + dy1) * 0.5
        best_idx = -1
        best_dist = 1e9
        for idx, (gx0, gy0, gx1, gy1) in enumerate(merged):
            gh = gy1 - gy0
            if (gy0 + gh * 0.15) <= dcy <= (gy1 - gh * 0.15):
                gap = gx0 - dx1
                if (-3.0 * scale) <= gap <= max(5.5 * scale, gh * 0.68) and gap < best_dist:
                    best_dist = gap
                    best_idx = idx
        if best_idx >= 0:
            g = merged[best_idx]
            g[0] = min(g[0], dx0)
            g[1] = min(g[1], dy0)
            g[2] = max(g[2], dx1)
            g[3] = max(g[3], dy1)

    # Slå sammen svært tette nabotegn på samme linje til ett samlet token (f.eks. udekket '12', '-4', '42')
    merged.sort(key=lambda b: (b[1], b[0]))
    grouped = []
    for g in merged:
        attached = False
        gh = g[3] - g[1]
        gcy = (g[1] + g[3]) * 0.5
        for ex in grouped:
            eh = ex[3] - ex[1]
            ecy = (ex[1] + ex[3]) * 0.5
            if abs(gcy - ecy) <= max(gh, eh) * 0.35:
                gap = g[0] - ex[2]
                if (-2.0 * scale) <= gap <= max(gh, eh) * 0.45:
                    ex[0] = min(ex[0], g[0])
                    ex[1] = min(ex[1], g[1])
                    ex[2] = max(ex[2], g[2])
                    ex[3] = max(ex[3], g[3])
                    attached = True
                    break
        if not attached:
            grouped.append(list(g))

    if not grouped or len(grouped) > 100:
        return []

    crops = []
    for x0, y0, x1, y1 in grouped:
        h = max(1, y1 - y0)
        pad_y = max(3, int(round(h * 0.20)))
        pad_l = max(4, int(round(h * 0.35)))
        pad_r = max(6, int(round(h * 0.65)))
        rx0 = max(0, x0 - 1)
        ry0 = max(0, y0 - 1)
        rx1 = min(W, x1 + 1)
        ry1 = min(H, y1 + 1)
        sub = gray[ry0:ry1, rx0:rx1].astype(np.float32)
        bg_patch = gray[max(0, y0 - 8):min(H, y1 + 8), max(0, x0 - 8):min(W, x1 + 8)]
        bg_val = float(np.percentile(bg_patch, 92))
        fg_val = float(np.percentile(sub, 5))
        if bg_val - fg_val > 15.0:
            norm = np.clip((sub - fg_val) / (bg_val - fg_val), 0.0, 1.0)
            sub_u8 = (norm * 255.0).astype(np.uint8)
        else:
            sub_u8 = sub.astype(np.uint8)
        sub_bgr = cv2.cvtColor(sub_u8, cv2.COLOR_GRAY2BGR)
        canvas = np.full(
            (sub_bgr.shape[0] + pad_y * 2, sub_bgr.shape[1] + pad_l + pad_r, 3),
            255,
            dtype=np.uint8,
        )
        canvas[pad_y:pad_y + sub_bgr.shape[0], pad_l:pad_l + sub_bgr.shape[1]] = sub_bgr
        sc_48 = 48.0 / max(1, canvas.shape[0])
        up = cv2.resize(
            canvas,
            (max(24, int(round(canvas.shape[1] * sc_48))), 48),
            interpolation=cv2.INTER_CUBIC,
        )
        crops.append(up)

    try:
        rec_res, _ = engine.text_recognizer(crops)
    except Exception:
        return []

    rescued = []
    num_pat = re.compile(r"^-?\d+(?:[.,]\d+)?$")
    tok_pat = re.compile(r"^[A-Za-z0-9_\-\+\*\/=\{\}\[\]\(\)\.,:;<>!]+$")

    for (x0, y0, x1, y1), (raw_txt, raw_sc) in zip(grouped, rec_res):
        if not raw_txt:
            continue
        try:
            sc_f = float(raw_sc)
        except Exception:
            sc_f = 0.0
        txt = unicodedata.normalize("NFKC", str(raw_txt)).strip()
        txt = _normalize_numeric_dashes(txt)
        if not txt or any(_is_cjk_char(c) for c in txt):
            continue

        is_num = bool(num_pat.match(txt))
        is_clean_tok = bool(tok_pat.match(txt)) and len(txt) <= 8
        if is_num:
            if sc_f < 0.22:
                continue
            # Ikke dupliser avklipt siffer-kant som nesten rører en eksisterende DBNet-boks
            if _touches_existing_on_row(x0, y0, x1, y1, margin_px=max(1.5, (y1 - y0) * 0.15)):
                continue
        elif is_clean_tok:
            if sc_f < 0.58:
                continue
            # Ikke redde avklipte bokstaver (f.eks. 'e', 'b', 't') helt inntil en eksisterende ord-boks!
            if _touches_existing_on_row(x0, y0, x1, y1, margin_px=max(4.0, (y1 - y0) * 0.65)):
                continue
        else:
            continue

        ox0 = (x0 - border_px) / scale
        oy0 = (y0 - border_px) / scale
        ox1 = (x1 - border_px) / scale
        oy1 = (y1 - border_px) / scale
        rescued.append(
            {
                "top": oy0,
                "bottom": oy1,
                "left": ox0,
                "right": ox1,
                "height": max(1.0, oy1 - oy0),
                "width": max(1.0, ox1 - ox0),
                "center_y": (oy0 + oy1) * 0.5,
                "text": txt,
                "score": sc_f,
            }
        )

    return rescued


def reconstruct_layout(boxes) -> str:
    """
    2D proporsjonal romlig layout-rekonstruksjon som bevarer avstander i BÅDE bredde (kolonner)
    og høyde (tomme rader) mellom tall, tabeller, kode og Kattis-bokser.
    """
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
            center_close = abs(b["center_y"] - row_cy) <= min_h * 0.65

            if ratio > 0.32 or center_close:
                sc = ratio + (0.25 if center_close else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_row = r

        if best_row is not None:
            best_row.append(b)
        else:
            rows.append([b])

    row_stats = []
    for r in rows:
        r.sort(key=lambda b: b["left"])
        cy = _median([b["center_y"] for b in r])
        h = max(1.0, _median([b["height"] for b in r]))
        row_stats.append((r, cy, h, cy - 0.5 * h, cy + 0.5 * h))
    row_stats.sort(key=lambda item: item[1])

    # 1. Estimer median bokstavhøyde og tegnbredde (char_w) i originale bildepiksler
    med_h = (
        _median([item[2] for item in row_stats])
        if len(row_stats) >= 3
        else _median([b["height"] for b in boxes])
    )
    med_h = max(6.0, med_h)

    per_char = [b["width"] / len(b["text"]) for b in boxes if len(b["text"]) >= 3]
    if not per_char:
        per_char = [b["width"] / len(b["text"]) for b in boxes if len(b["text"]) >= 2]

    if per_char:
        char_w = min(med_h * 0.98, max(max(4.5, med_h * 0.42), _median(per_char)))
    else:
        med_w = _median([b["width"] for b in boxes])
        char_w = min(med_h * 0.95, max(max(4.5, med_h * 0.50), med_w * 1.25))

    global_min_x = min(b["left"] for b in boxes)
    global_max_x = max(b["right"] for b in boxes)
    raw_cols = (global_max_x - global_min_x) / char_w
    max_grid_cols = 110.0
    grid_char_w = char_w if raw_cols <= max_grid_cols else (global_max_x - global_min_x) / max_grid_cols

    # 2. Kolonne-snapping av venstreankere (eliminerer 1-3 px detektor-jitter på justerte kolonner!)
    anchor_xs = []
    for r, _, _, _, _ in row_stats:
        if not r:
            continue
        anchor_xs.append(r[0]["left"])
        for j in range(1, len(r)):
            if (r[j]["left"] - r[j - 1]["right"]) > char_w * 1.75:
                anchor_xs.append(r[j]["left"])
    anchor_xs.sort()

    clusters = []
    snap_tol = char_w * 0.45
    idx_a = 0
    while idx_a < len(anchor_xs):
        grp = [anchor_xs[idx_a]]
        start_x = anchor_xs[idx_a]
        idx_a += 1
        while idx_a < len(anchor_xs) and (anchor_xs[idx_a] - start_x) <= snap_tol:
            grp.append(anchor_xs[idx_a])
            idx_a += 1
        clusters.append((grp[0], grp[-1], _median(grp)))

    def _snap_x(x: float) -> float:
        for lo, hi, med in clusters:
            if (lo - 0.5) <= x <= (hi + 0.5):
                return med
        return x

    snapped_min_x = min(global_min_x, clusters[0][2] if clusters else global_min_x)

    # 3. Estimer vertikal linjeavstand (line_pitch) for eksakt proporsjonal høydebevaring
    normal_dys = []
    for i in range(1, len(row_stats)):
        dy = row_stats[i][1] - row_stats[i - 1][1]
        if med_h * 0.85 <= dy <= med_h * 2.65:
            normal_dys.append(dy)
    if normal_dys:
        min_dy = min(normal_dys)
        unit_cluster = [d for d in normal_dys if d <= min_dy * 1.38]
        line_pitch = _median(unit_cluster)
    else:
        line_pitch = max(10.0, med_h * 1.55)

    formatted_rows = []
    for i, (r, cy, rh, r_top, r_bot) in enumerate(row_stats):
        if i > 0:
            _, prev_cy, prev_h, _, prev_bot = row_stats[i - 1]
            if max(prev_h, rh) > 1.45 * min(prev_h, rh):
                effective_dy = max(0.0, r_top - prev_bot) + min(prev_h, rh)
            else:
                effective_dy = cy - prev_cy
            ratio = effective_dy / max(1.0, line_pitch)
            if ratio >= 1.52:
                blanks = max(1, min(12, int(round(ratio)) - 1))
                for _ in range(blanks):
                    formatted_rows.append("")

        parts = []
        cur_col = 0
        last_item = None
        for b in r:
            t = _normalize_numeric_dashes(b["text"].strip())
            if not t:
                continue
            if last_item is None:
                x_snap = _snap_x(b["left"])
                indent_px = max(0.0, x_snap - snapped_min_x)
                if indent_px > char_w * 0.75 and len(row_stats) >= 2:
                    target_col = max(1, min(110, int(round(indent_px / grid_char_w))))
                    parts.append(" " * target_col)
                    cur_col = target_col
            else:
                h_gap = b["left"] - last_item["right"]
                if h_gap > char_w * 1.75:
                    x_snap = _snap_x(b["left"])
                    target_col = int(round(max(0.0, x_snap - snapped_min_x) / grid_char_w))
                    if target_col > cur_col + 1:
                        spaces = min(80, target_col - cur_col)
                    else:
                        spaces = max(2, min(80, int(round(h_gap / grid_char_w))))
                    parts.append(" " * spaces)
                    cur_col += spaces
                elif h_gap > char_w * 0.18:
                    prev_end = last_item["text"].strip()[-1]
                    cur_start = t[0]
                    if prev_end == "-" and cur_start.isdigit() and h_gap <= char_w * 0.45:
                        pass
                    else:
                        parts.append(" ")
                        cur_col += 1
                else:
                    prev_end = last_item["text"].strip()[-1]
                    cur_start = t[0]
                    glue = (
                        (cur_start in ".,;:)]}?!")
                        or (prev_end in "([{\\/")
                        or (prev_end == "-" and cur_start.isdigit())
                    )
                    if not glue:
                        parts.append(" ")
                        cur_col += 1

            parts.append(t)
            cur_col += len(t)
            last_item = b

        line_str = "".join(parts).rstrip()
        if line_str:
            formatted_rows.append(line_str)

    # Fjern kun tomme linjer i topp/bunn (bevar med vilje innrykk på linje 1 i 2D-rutenett!)
    while formatted_rows and not formatted_rows[0]:
        formatted_rows.pop(0)
    while formatted_rows and not formatted_rows[-1]:
        formatted_rows.pop()

    output = "\n".join(formatted_rows)
    return fix_ocr_numeric_traps(_normalize_numeric_dashes(output))


def recognize_image_with_boxes(image_path: str):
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

    # Pass 2.5: OpenCV CC-redning av isolerte enkeltsifre / negative tall som DBNet hopper over!
    cc_boxes = rescue_isolated_glyphs_cv2(engine, prep_img, boxes, scale, border_px)
    for cb in cc_boxes:
        if not any(_box_2d_overlap_ratio(b1, cb) > 0.25 for b1 in boxes):
            boxes.append(cb)

    # Redningspass 3: hvis fortsatt helt tom og bildet ikke ble invertert, prøv invertert
    if not boxes and not was_dark:
        inv_img, inv_scale, inv_border, _ = preprocess_for_rapidocr(
            img_np, force_invert=True
        )
        res_inv, _ = engine(inv_img, use_cls=False, box_thresh=0.30, unclip_ratio=1.8)
        boxes = extract_boxes_from_rapidocr(res_inv, scale=inv_scale, border=inv_border)
        if boxes:
            cc_inv = rescue_isolated_glyphs_cv2(engine, inv_img, boxes, inv_scale, inv_border)
            for cb in cc_inv:
                if not any(_box_2d_overlap_ratio(b1, cb) > 0.25 for b1 in boxes):
                    boxes.append(cb)

    for b in boxes:
        b["text"] = fix_ocr_numeric_traps(_normalize_numeric_dashes(b["text"]))

    text = reconstruct_layout(boxes)
    export_boxes = [
        {
            "left": round(float(b["left"]), 2),
            "top": round(float(b["top"]), 2),
            "right": round(float(b["right"]), 2),
            "bottom": round(float(b["bottom"]), 2),
            "text": b["text"],
            "score": round(float(b["score"]), 3),
        }
        for b in boxes
    ]
    return text, export_boxes


def recognize_image_to_text(image_path: str) -> str:
    text, _ = recognize_image_with_boxes(image_path)
    return text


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
            text, boxes = recognize_image_with_boxes(path)
            sys.stdout.write(
                json.dumps({"ok": True, "text": text, "boxes": boxes}, ensure_ascii=False)
                + "\n"
            )
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(
                json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False) + "\n"
            )
            sys.stdout.flush()


def run_ocr_on_file(image_path: str, as_json: bool = False):
    try:
        text, boxes = recognize_image_with_boxes(image_path)
        if as_json:
            print(json.dumps({"text": text, "boxes": boxes}, ensure_ascii=False))
        elif text:
            print(text)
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
        as_json = "--json" in sys.argv[1:]
        args_clean = [a for a in sys.argv[1:] if a not in ("--json", "--ocr")]
        if not args_clean:
            sys.stderr.write("Mangler bildefil.\n")
            sys.exit(1)
        run_ocr_on_file(args_clean[0], as_json=as_json)
    else:
        sys.stderr.write(
            "Bruk: ocr_engine.py --serve | --grab-clipboard <dest_img> <dest_thumb> | --ocr [--json] <image_path>\n"
        )
        sys.exit(1)
