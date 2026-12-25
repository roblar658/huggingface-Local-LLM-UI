r"""
Avansert lokal mattesymbol- og 2D-formel-OCR for Hugging Face Local Assistant.

Kjenner igjen alle vanlige matematiske symboler og 2D-konstruksjoner uten eksterne
modellnedlastinger ved hjelp av:
  1. Multi-font malbank (Cambria Math, Cambria, Segoe UI Symbol, Times, Arial, Consolas) med
     rask vektorisert NCC + 4-retnings gradient-HOG + topologisk hulltelling + komponenttelling (n_cc)
     + aspektforhold, sammenlignet mot både 78+ mattesymboler OG forvekselbare ASCII/kursiv-tegn.
  2. Inline mattelinje-splitter: oppdager mattesymboler INNI brede DBNet-linjebokser (som
     PP-OCRv4 ellers dropper eller forvrenger, f.eks. ∀, ∈, ℝ, ∃, ⇒, ≠, ÷, ∂, ∇, ∞, ⊆, ≈, ±),
     låser mattesymbolene på eksakt X-posisjon og lar text_recognizer lese de rene ASCII-bitene imellom!
  3. Strukturdetektorer for:
     - Store operatorer (∑, ∏, ∫, ∬, ∭, ∮, ⋃, ⋂) med øvre/nedre grenser (∑_{n=1}^{∞}, ∫_{0}^{∞})
     - Kvadratrot / n-te rot med horisontal overstrek (√(...), \sqrt[3]{...})
     - Horisontale brøkstreker (\frac{teller}{nevner})
     - Sammensatte multi-komponent-symboler (÷, ≡, ≈, ±, ∓, ≠, ≤, ≥, ⊆, ⊇, ∥, ∴, ∵, ⇒, ⇔)
     - Hevet/senket skrift (eksponenter og indekser) i matematiske uttrykk.
"""

import math
import os
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
except Exception:
    cv2 = None


# Komplett katalog av vanlige matematiske symboler (78 symboler)
MATH_SYMBOLS: List[str] = [
    # Store operatorer (rekker, produkter, integraler, mengder)
    "∑", "∏", "∫", "∬", "∭", "∮", "⋃", "⋂",
    # Kalkulus & røtter
    "√", "∂", "∇", "∞",
    # Relasjoner & ulikheter
    "≤", "≥", "⩽", "⩾", "≠", "≈", "≡", "∼", "≃", "≅", "∝", "≪", "≫",
    # Aritmetikk & binære operatorer
    "±", "∓", "×", "÷", "⊕", "⊗",
    # Logikk, kvantorer & piler
    "∀", "∃", "∄", "¬", "∧", "∨", "⇒", "⇐", "⇔", "→", "←", "↔", "↦", "∴", "∵",
    # Mengdelære
    "∈", "∉", "⊂", "⊃", "⊆", "⊇", "∪", "∩", "∅",
    # Tallmengder (tavlefet / blackboard bold)
    "ℝ", "ℤ", "ℕ", "ℚ", "ℂ",
    # Geometri
    "⊥", "∥", "∠",
    # Greske små bokstaver
    "α", "β", "γ", "δ", "ε", "ζ", "η", "θ", "λ", "μ", "ξ", "π", "ρ", "σ", "τ", "φ", "χ", "ψ", "ω",
    # Greske store bokstaver
    "Γ", "Δ", "Θ", "Λ", "Ξ", "Π", "Σ", "Φ", "Ψ", "Ω",
]

BIG_OPERATORS = {"∑", "∏", "∫", "∬", "∭", "∮", "⋃", "⋂"}

ASCII_CONFUSABLES: List[str] = (
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    + list("+-=<>()[]{}|/\\.,:;!?*&#~^_")
    + [
        # Sammenhengende flersiffer- og flertegns-klynger (hindrer at '000' / '88' / 'Ou' / 'er' / 'll'
        # feilklassifiseres som brede mattesymboler som '⇔', '∞', '∝' eller 'Π' — uten å blokkere ekte '∞' med '00'/'oo'!)
        "000", "0000", "10", "100", "88", "80", "08", "99", "66",
        "ooo", "OOO", "Ou", "ou", "er", "re", "in", "on", "an", "en",
        "mm", "nn", "rn", "cl", "ll", "fi", "fl", "ff", "ti", "tt", "tr", "st", "ar", "or",
    ]
)

ARROW_MATH_SYMBOLS = {"→", "←", "↔", "⇒", "⇐", "⇔", "↦"}

STRICT_MARGIN_MATH = {
    "×", "∨", "∧", "∪", "∩", "⊂", "⊃", "∼", "∥", "Γ", "Λ", "Ξ", "Π", "Σ", "∝", "∞",
    "α", "γ", "ε", "η", "ι", "κ", "ν", "ρ", "τ", "υ", "χ", "ω", "δ", "σ",
    "ℝ", "ℤ", "ℕ", "ℚ", "ℂ", "∂", "¬",
}


def _find_windows_math_fonts() -> List[Tuple[str, int, str]]:
    win_dir = os.environ.get("WINDIR", r"C:\Windows")
    fdir = os.path.join(win_dir, "Fonts")
    candidates = [
        ("cambria.ttc", 1, "math"),       # Cambria Math
        ("seguisym.ttf", 0, "math"),      # Segoe UI Symbol
        ("cambria.ttc", 0, "serif"),      # Cambria Regular
        ("cambriai.ttf", 0, "italic"),    # Cambria Italic
        ("times.ttf", 0, "serif"),        # Times New Roman
        ("timesi.ttf", 0, "italic"),      # Times Italic
        ("arial.ttf", 0, "sans"),         # Arial
        ("consola.ttf", 0, "mono"),       # Consolas
    ]
    found = []
    for fname, idx, kind in candidates:
        p = os.path.join(fdir, fname)
        if os.path.exists(p):
            found.append((p, idx, kind))
    return found


def _render_char_binary(ch: str, font: ImageFont.FreeTypeFont, canvas_size: int = 112) -> Optional[np.ndarray]:
    try:
        img = Image.new("L", (canvas_size, canvas_size), 255)
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((canvas_size // 4, canvas_size // 4), ch, font=font)
        if not bbox:
            return None
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if w < 2 or h < 2:
            return None
        ox = (canvas_size - w) // 2 - bbox[0]
        oy = (canvas_size - h) // 2 - bbox[1]
        draw.text((ox, oy), ch, fill=0, font=font)
        arr = np.array(img, dtype=np.uint8)
        mask = (arr < 180).astype(np.uint8) * 255
        ys, xs = np.where(mask > 0)
        if len(xs) < 6:
            return None
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = mask[y0:y1, x0:x1]
        ch_h, ch_w = crop.shape
        if ch_h >= 12 and ch_w >= 8:
            border_full = (
                crop[0, :].mean() > 235
                and crop[-1, :].mean() > 235
                and crop[:, 0].mean() > 235
                and crop[:, -1].mean() > 235
            )
            inner = crop[3:-3, 3:-3]
            if border_full and inner.size > 0 and inner.mean() < 15.0:
                return None
        return crop
    except Exception:
        return None


def _count_holes_and_ccs(bin_crop: np.ndarray) -> Tuple[int, int]:
    """Returnerer `(n_holes, n_fg_components)` for et binært tegn."""
    if cv2 is None:
        return 0, 1
    h, w = bin_crop.shape
    if h < 3 or w < 3:
        return 0, 1

    fg = (bin_crop > 0).astype(np.uint8) * 255
    num_fg, _, stats_fg, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_fg_area = max(3, int(round(h * w * 0.005)))
    n_cc = 0
    for i in range(1, num_fg):
        if int(stats_fg[i, cv2.CC_STAT_AREA]) >= min_fg_area:
            n_cc += 1
    n_cc = max(1, min(n_cc, 4))

    padded = np.zeros((h + 4, w + 4), dtype=np.uint8)
    padded[2:-2, 2:-2] = fg
    inv = 255 - padded
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    min_hole_area = max(3, int(round(h * w * 0.008)))
    holes = 0
    for i in range(1, num_l):
        lx = int(stats[i, cv2.CC_STAT_LEFT])
        ly = int(stats[i, cv2.CC_STAT_TOP])
        lw = int(stats[i, cv2.CC_STAT_WIDTH])
        lh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if lx == 0 or ly == 0 or (lx + lw) >= (w + 4) or (ly + lh) >= (h + 4):
            continue
        if area >= min_hole_area:
            holes += 1
    return min(holes, 4), n_cc


def extract_glyph_features(bin_crop: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, int, int]]:
    """
    Beregner kompakte, normaliserte trekk for ett binært tegn:
      - blur_vec: 1024-dim L2-normalisert glattet blekk-vektor (32x32, aspektbevarende sentrert)
      - hog_vec:  64-dim L2-normalisert 4-retnings gradient-HOG på 4x4 rutenett
      - log_ar:   ln(width / height)
      - fill:     blekkandel i bounding box
      - holes:    antall lukkede hvite hull
      - n_cc:     antall sammenhengende forgrunnskomponenter (f.eks. ÷=3, ≡=3, ≈=2, ±=2, !=2, ∫=1)
    """
    if cv2 is None or bin_crop is None or bin_crop.size == 0:
        return None
    h, w = bin_crop.shape[:2]
    if h < 2 or w < 2:
        return None

    ink_mask = (bin_crop > 0).astype(np.uint8) * 255
    ink_cnt = int(np.count_nonzero(ink_mask))
    if ink_cnt < 4:
        return None

    ar = float(w) / max(1.0, float(h))
    log_ar = math.log(max(0.08, min(12.0, ar)))
    fill = float(ink_cnt) / max(1.0, float(w * h))
    holes, n_cc = _count_holes_and_ccs(ink_mask)

    inner = 28.0
    sc = min(inner / max(1.0, float(w)), inner / max(1.0, float(h)))
    nw = max(1, min(28, int(round(w * sc))))
    nh = max(1, min(28, int(round(h * sc))))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(ink_mask, (nw, nh), interpolation=interp)

    canvas = np.zeros((32, 32), dtype=np.float32)
    ox = (32 - nw) // 2
    oy = (32 - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = (resized > 85).astype(np.float32)

    # Skarpere GaussianBlur (0.90) bevarer kroker/streker (∫ vs !, ℝ vs R, ∂ vs d, ∇ vs V)
    blurred = cv2.GaussianBlur(canvas, (0, 0), sigmaX=0.90)
    b_vec = blurred.ravel().astype(np.float32)
    b_vec = b_vec - float(b_vec.mean())
    b_norm = float(np.linalg.norm(b_vec))
    if b_norm < 1e-5:
        return None
    b_vec /= b_norm

    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) % math.pi
    bin_idx = np.clip((ang / (math.pi / 4.0)).astype(np.int32), 0, 3)

    hog = np.zeros((4, 4, 4), dtype=np.float32)
    for cy in range(4):
        y0, y1 = cy * 8, (cy + 1) * 8
        for cx in range(4):
            x0, x1 = cx * 8, (cx + 1) * 8
            m_cell = mag[y0:y1, x0:x1]
            b_cell = bin_idx[y0:y1, x0:x1]
            for b_i in range(4):
                hog[cy, cx, b_i] = float(m_cell[b_cell == b_i].sum())

    h_vec = hog.ravel()
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm > 1e-5:
        h_vec /= h_norm

    return b_vec, h_vec, log_ar, fill, holes, n_cc


class MathSymbolClassifier:
    """Rask vektorisert mattesymbol-klassifiserer med innebygd negativ ASCII-sjekk."""

    def __init__(self):
        self.ready = False
        self.math_labels: List[str] = []
        self.math_blur: Optional[np.ndarray] = None
        self.math_hog: Optional[np.ndarray] = None
        self.math_log_ar: Optional[np.ndarray] = None
        self.math_holes: Optional[np.ndarray] = None
        self.math_ncc: Optional[np.ndarray] = None

        self.ascii_labels: List[str] = []
        self.ascii_blur: Optional[np.ndarray] = None
        self.ascii_hog: Optional[np.ndarray] = None
        self.ascii_log_ar: Optional[np.ndarray] = None
        self.ascii_holes: Optional[np.ndarray] = None
        self.ascii_ncc: Optional[np.ndarray] = None

        self._build_bank()

    def _build_bank(self):
        if cv2 is None:
            return
        font_specs = _find_windows_math_fonts()
        if not font_specs:
            return

        math_fonts = []
        ascii_fonts = []
        for path, idx, kind in font_specs:
            try:
                f = ImageFont.truetype(path, size=44, index=idx)
                if kind == "math":
                    math_fonts.append((f, kind))
                    ascii_fonts.append((f, kind))
                else:
                    ascii_fonts.append((f, kind))
                    if kind in ("serif", "italic"):
                        math_fonts.append((f, kind))
            except Exception:
                continue

        if not math_fonts:
            return

        m_labels, m_blurs, m_hogs, m_ars, m_holes, m_nccs = [], [], [], [], [], []
        common_serif_math = {
            "π", "α", "β", "γ", "δ", "θ", "λ", "μ", "σ", "ω", "Δ", "Σ", "Π", "Ω",
            "±", "×", "÷", "≤", "≥", "≠", "≈", "∞", "√", "∫", "∑", "∏", "∂",
        }
        for sym in MATH_SYMBOLS:
            seen_for_sym = []
            for font, kind in math_fonts:
                if kind != "math" and sym not in common_serif_math:
                    continue
                crop = _render_char_binary(sym, font)
                if crop is None:
                    continue
                feat = extract_glyph_features(crop)
                if feat is None:
                    continue
                b_vec, h_vec, lar, _, holes, ncc = feat
                if any(float(np.dot(b_vec, prev)) > 0.988 for prev in seen_for_sym):
                    continue
                seen_for_sym.append(b_vec)
                m_labels.append(sym)
                m_blurs.append(b_vec)
                m_hogs.append(h_vec)
                m_ars.append(lar)
                m_holes.append(holes)
                m_nccs.append(ncc)

        a_labels, a_blurs, a_hogs, a_ars, a_holes, a_nccs = [], [], [], [], [], []
        for ch in ASCII_CONFUSABLES:
            seen_for_ch = []
            for font, _ in ascii_fonts:
                crop = _render_char_binary(ch, font)
                if crop is None:
                    continue
                feat = extract_glyph_features(crop)
                if feat is None:
                    continue
                b_vec, h_vec, lar, _, holes, ncc = feat
                if any(float(np.dot(b_vec, prev)) > 0.988 for prev in seen_for_ch):
                    continue
                seen_for_ch.append(b_vec)
                a_labels.append(ch)
                a_blurs.append(b_vec)
                a_hogs.append(h_vec)
                a_ars.append(lar)
                a_holes.append(holes)
                a_nccs.append(ncc)

        if m_blurs and a_blurs:
            self.math_labels = m_labels
            self.math_blur = np.stack(m_blurs, axis=0)
            self.math_hog = np.stack(m_hogs, axis=0)
            self.math_log_ar = np.array(m_ars, dtype=np.float32)
            self.math_holes = np.array(m_holes, dtype=np.int32)
            self.math_ncc = np.array(m_nccs, dtype=np.int32)

            self.ascii_labels = a_labels
            self.ascii_blur = np.stack(a_blurs, axis=0)
            self.ascii_hog = np.stack(a_hogs, axis=0)
            self.ascii_log_ar = np.array(a_ars, dtype=np.float32)
            self.ascii_holes = np.array(a_holes, dtype=np.int32)
            self.ascii_ncc = np.array(a_nccs, dtype=np.int32)
            self.ready = True

    def _score_against(
        self,
        b_vec: np.ndarray,
        h_vec: np.ndarray,
        log_ar: float,
        holes: int,
        n_cc: int,
        blur_mat: np.ndarray,
        hog_mat: np.ndarray,
        lar_arr: np.ndarray,
        holes_arr: np.ndarray,
        ncc_arr: np.ndarray,
    ) -> np.ndarray:
        ncc = blur_mat @ b_vec
        hog = hog_mat @ h_vec
        ar_diff = np.abs(lar_arr - log_ar)
        ar_pen = np.where(ar_diff <= 0.45, ar_diff * 0.18, 0.35 + ar_diff * 0.45)
        hole_diff = np.abs(holes_arr - holes)
        hole_pen = np.where(hole_diff == 0, 0.0, 0.05 * hole_diff)
        cc_diff = np.abs(ncc_arr - n_cc)
        cc_pen = np.where(cc_diff == 0, 0.0, 0.075 * cc_diff)
        return (0.60 * ncc + 0.40 * hog) - ar_pen - hole_pen - cc_pen

    def classify(
        self,
        bin_crop: np.ndarray,
        allowed_symbols: Optional[set] = None,
        min_score: float = 0.72,
        min_margin: float = 0.05,
        in_math_context: bool = False,
        is_tall_operator: bool = False,
    ) -> Optional[Tuple[str, float, float]]:
        if not self.ready:
            return None
        feat = extract_glyph_features(bin_crop)
        if feat is None:
            return None
        b_vec, h_vec, log_ar, fill, holes, n_cc = feat

        if fill > 0.88 or fill < 0.04:
            return None

        m_scores = self._score_against(
            b_vec, h_vec, log_ar, holes, n_cc,
            self.math_blur, self.math_hog, self.math_log_ar, self.math_holes, self.math_ncc,
        )
        if allowed_symbols is not None:
            mask = np.array([lbl in allowed_symbols for lbl in self.math_labels], dtype=bool)
            if not np.any(mask):
                return None
            m_scores = np.where(mask, m_scores, -10.0)

        best_m_idx = int(np.argmax(m_scores))
        best_m_score = float(m_scores[best_m_idx])
        best_sym = self.math_labels[best_m_idx]

        if best_sym == "⩽":
            best_sym = "≤"
        elif best_sym == "⩾":
            best_sym = "≥"

        a_scores = self._score_against(
            b_vec, h_vec, log_ar, holes, n_cc,
            self.ascii_blur, self.ascii_hog, self.ascii_log_ar, self.ascii_holes, self.ascii_ncc,
        )
        best_a_idx = int(np.argmax(a_scores))
        best_a_score = float(a_scores[best_a_idx])
        best_ascii = self.ascii_labels[best_a_idx]
        margin = best_m_score - best_a_score

        req_score = min_score
        req_margin = min_margin
        if best_sym in STRICT_MARGIN_MATH and not in_math_context:
            req_score = max(req_score, 0.79)
            req_margin = max(req_margin, 0.085)
        elif in_math_context:
            req_score = max(0.66, min_score - 0.03)
            req_margin = max(0.025, min_margin - 0.015)

        if best_sym == "∞":
            if log_ar < 0.22:
                return None
            # Ekte '∞' har en tydelig innsnevring i midten (i motsetning til brede ovale '00'/'000')
            if not _is_valid_infinity_geometry(bin_crop):
                return None
        if best_sym in ARROW_MATH_SYMBOLS:
            if not _is_valid_arrow_geometry(bin_crop, best_sym):
                return None
        if best_sym == "∫" and log_ar > -0.35:
            return None
        # Høyt display-integraltegn (∫) ligner sterkt på skråstilt kursiv 'I' i 32x32, men skiller seg på høyde + S-krok!
        if (
            best_sym == "∫"
            and is_tall_operator
            and best_m_score >= 0.80
            and best_ascii in ("I", "l", "J", "f", "/")
            and margin >= 0.0
        ):
            return best_sym, best_m_score, max(margin, 0.05)

        if best_sym in ("∑", "∏") and best_ascii in ("E", "M", "W", "H", "N") and margin < 0.055:
            return None
        if best_sym == "×" and best_ascii in ("x", "X") and not in_math_context:
            return None
        if best_sym in ("ℝ", "ℤ", "ℕ", "ℚ", "ℂ") and best_ascii in ("R", "Z", "N", "Q", "C") and margin < 0.045:
            return None
        if best_sym == "Σ" and in_math_context and bin_crop.shape[0] >= 26:
            best_sym = "∑"
        if best_sym == "Π" and in_math_context and bin_crop.shape[0] >= 26:
            best_sym = "∏"

        if best_m_score >= req_score and margin >= req_margin:
            return best_sym, best_m_score, margin
        return None


_MATH_CLASSIFIER: Optional[MathSymbolClassifier] = None


def get_math_classifier() -> MathSymbolClassifier:
    global _MATH_CLASSIFIER
    if _MATH_CLASSIFIER is None:
        _MATH_CLASSIFIER = MathSymbolClassifier()
    return _MATH_CLASSIFIER


# ============================================================================
# 2. HJELPEFUNKSJONER & STRUKTURDETEKTORER
# ============================================================================

def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 == 1 else 0.5 * (float(s[m - 1]) + float(s[m]))


def _extract_local_ink_mask(prep_img: np.ndarray, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(prep_img, cv2.COLOR_RGB2GRAY) if prep_img.ndim == 3 else prep_img
    H, W = gray.shape[:2]
    small_w = max(8, W // 2)
    small_h = max(8, H // 2)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    k_small = max(11, min(35, int(round(14.0 * scale)) | 1))
    bg_small = cv2.medianBlur(small, k_small)
    bg_local = cv2.resize(bg_small, (W, H), interpolation=cv2.INTER_LINEAR)
    diff = np.clip(bg_local.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    mask = (diff > 30).astype(np.uint8) * 255
    return gray, mask


def _is_in_box(cx: float, cy: float, b: dict, pad: float = 2.0) -> bool:
    return (b["left"] - pad) <= cx <= (b["right"] + pad) and (b["top"] - pad) <= cy <= (b["bottom"] + pad)


def _overlap_ratio_xy(a: dict, b: dict) -> float:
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


def _has_math_symbol(text: str) -> bool:
    return any(ch in text for ch in MATH_SYMBOLS)


def _has_math_context_around(boxes: List[dict], x0: float, y0: float, x1: float, y1: float, ref_h: float) -> bool:
    cy = 0.5 * (y0 + y1)
    hits = 0
    for b in boxes:
        if abs(b["center_y"] - cy) > ref_h * 2.5:
            continue
        h_dist = max(b["left"] - x1, x0 - b["right"])
        if h_dist > ref_h * 6.5:
            continue
        t = b["text"].strip()
        if not t:
            continue
        if _has_math_symbol(t) or any(op in t for op in ("=", "<", ">", "+", "-", "/", "^", "_", "\\frac", "\\sqrt")):
            hits += 2
        elif re.match(r"^[A-Za-z0-9\(\)\[\]\|]{1,4}$", t):
            hits += 1
    return hits >= 2


def _make_box(ox0: float, oy0: float, ox1: float, oy1: float, text: str, score: float) -> dict:
    return {
        "left": float(ox0),
        "top": float(oy0),
        "right": float(ox1),
        "bottom": float(oy1),
        "width": max(1.0, float(ox1 - ox0)),
        "height": max(1.0, float(oy1 - oy0)),
        "center_y": 0.5 * float(oy0 + oy1),
        "text": text,
        "score": float(score),
    }


def _is_valid_arrow_geometry(bin_crop: np.ndarray, sym: str) -> bool:
    """
    Streng geometrisk sjekk for pil-symboler (`→`, `←`, `↔`, `⇒`, `⇐`, `⇔`, `↦`):
    En ekte pil har et horisontalt skaft (enkelt eller dobbelt) med luft over og under
    i skaftpartiet, mens sammenhengende sifre som `000` / `888` / `OOO` har >= 3 hull / høy fyll
    og fyller helt opp til topp- og bunnkanten i midten!
    """
    if bin_crop is None or bin_crop.size == 0:
        return False
    h, w = bin_crop.shape[:2]
    if w < 6 or h < 4 or w < h * 0.90:
        return False
    fg = bin_crop > 0
    fill = float(fg.mean())
    if fill > 0.62:
        return False
    holes, _ = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    if holes >= 3:
        return False

    # Velg faktisk skaft-område (unngå selve pilspissene!)
    if sym in ("⇒", "→", "↦"):
        sx0, sx1 = int(round(w * 0.16)), max(int(round(w * 0.16)) + 1, int(round(w * 0.52)))
    elif sym in ("⇐", "←"):
        sx0, sx1 = int(round(w * 0.48)), max(int(round(w * 0.48)) + 1, int(round(w * 0.84)))
    else:
        sx0, sx1 = int(round(w * 0.34)), max(int(round(w * 0.34)) + 1, int(round(w * 0.66)))

    shaft = fg[:, sx0:sx1]
    edge_h = max(1, int(round(h * 0.15)))
    top_ink = float(shaft[:edge_h, :].mean())
    bot_ink = float(shaft[h - edge_h:, :].mean())

    if sym in ("⇒", "⇐", "⇔"):
        if top_ink > 0.18 or bot_ink > 0.18:
            return False
    else:
        if top_ink > 0.14 or bot_ink > 0.14:
            return False
    return True


def _is_valid_infinity_geometry(bin_crop: np.ndarray) -> bool:
    """Skiller ekte '∞' (<= 2 hull) fra sammenhengende flersiffer-klumper som '000' (>= 3 hull)."""
    if bin_crop is None or bin_crop.size == 0:
        return False
    h, w = bin_crop.shape[:2]
    if w < 6 or h < 4:
        return False
    fg = bin_crop > 0
    if float(fg.mean()) > 0.68:
        return False
    holes, _ = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    if holes >= 3:
        return False
    return True


def is_leading_bullet_cc(
    c0: Tuple[int, int, int, int, int],
    rest_ccs: List[Tuple[int, int, int, int, int]],
    line_mask: np.ndarray,
    scale: float,
) -> bool:
    """
    Pikselbasert deteksjon av et ekte listepunkt (`•`, `●`, `▪`, `■`, `◦`) helt til venstre på en linje.
    Skiller sikkert mellom et midtstilt kulepunkt med luft til høyre (f.eks. `• 0 ≤ N`)
    og et desimalpunktum på grunnlinjen (`0.5` / `.5`) eller anførselstegn øverst.
    """
    if not rest_ccs:
        return False
    x0, y0, x1, y1, area = c0
    bw = float(x1 - x0)
    bh = float(y1 - y0)
    if bw < 2.0 or bh < 2.0:
        return False

    rest_hs = [float(c[3] - c[1]) for c in rest_ccs if (c[3] - c[1]) >= 5]
    if not rest_hs:
        return False
    rest_h = _median(rest_hs)
    rest_top = min(float(c[1]) for c in rest_ccs)
    rest_bot = max(float(c[3]) for c in rest_ccs)
    row_span = max(rest_h, rest_bot - rest_top)

    # 1. Kompakt, omtrent kvadratisk størrelse (22%..68% av teksthøyden)
    if bh < max(3.0, rest_h * 0.22) or bh > rest_h * 0.70:
        return False
    ar = bw / max(1.0, bh)
    if ar < 0.60 or ar > 1.55:
        return False

    # 2. Vertikalt midtstilt — IKKE lite punktum nede på grunnlinjen (som '.') og IKKE øverst (som ''')
    cy = 0.5 * (y0 + y1)
    rel_cy = (cy - rest_top) / max(1.0, row_span)
    if not (0.20 <= rel_cy <= 0.76):
        return False
    if float(y1) >= rest_bot - row_span * 0.04 and bh < rest_h * 0.34:
        return False
    if float(y0) < rest_top + row_span * 0.08:
        return False

    # 3. Tydelig horisontalt mellomrom til neste tegn til høyre (skiller fra `.0` / `.5`)
    next_x0 = min(c[0] for c in rest_ccs)
    gap = float(next_x0 - x1)
    if gap < max(3.5 * scale, rest_h * 0.34):
        return False

    # 4. Solid prikk/firkant (`•`, `●`, `▪`) eller hul sirkel (`◦`)
    fill = float(area) / max(1.0, bw * bh)
    crop = line_mask[y0:y1, x0:x1]
    holes, n_cc = _count_holes_and_ccs(crop)
    if n_cc != 1:
        return False
    is_solid = fill >= 0.48
    is_hollow = (0.24 <= fill <= 0.66) and holes == 1 and (0.76 <= ar <= 1.28)
    return is_solid or is_hollow


def _is_equals_sign_crop(bin_crop: np.ndarray) -> bool:
    """Returnerer True hvis binærutklippet eksakt er et '=' (to flate parallelle horisontale streker)."""
    if cv2 is None or bin_crop is None or bin_crop.size == 0:
        return False
    h, w = bin_crop.shape[:2]
    if w < 6 or h < 4 or w < h * 0.90 or w > h * 4.5:
        return False
    fg = (bin_crop > 0).astype(np.uint8) * 255
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    bars = []
    for i in range(1, num_l):
        lw = int(stats[i, cv2.CC_STAT_WIDTH])
        lh = int(stats[i, cv2.CC_STAT_HEIGHT])
        lx = int(stats[i, cv2.CC_STAT_LEFT])
        ly = int(stats[i, cv2.CC_STAT_TOP])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        bars.append((lx, ly, lw, lh, area))
    if len(bars) != 2:
        return False
    bars.sort(key=lambda b: b[1])
    b0, b1 = bars
    for (_, _, bw, bh, area) in (b0, b1):
        if bw < w * 0.72 or (bw / max(1.0, float(bh))) < 2.2:
            return False
        if (area / max(1.0, float(bw * bh))) < 0.68:
            return False
    gap = b1[1] - (b0[1] + b0[3])
    if gap < 1 or gap > max(b0[3], b1[3]) * 3.2:
        return False
    if abs(b0[2] - b1[2]) > max(2.0, w * 0.22):
        return False
    return True


def _prep_crop_for_rapid_recognizer(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Lager et rent 48px-høyt kontrastnormalisert BGR-utklipp for RapidOCR text_recognizer."""
    H, W = gray.shape[:2]
    h = max(1, y1 - y0)
    pad_y = max(3, int(round(h * 0.22)))
    pad_l = max(4, int(round(h * 0.30)))
    pad_r = max(6, int(round(h * 0.55)))
    rx0 = max(0, x0 - 1)
    ry0 = max(0, y0 - 1)
    rx1 = min(W, x1 + 1)
    ry1 = min(H, y1 + 1)
    sub = gray[ry0:ry1, rx0:rx1].astype(np.float32)
    bg_patch = gray[max(0, y0 - 8):min(H, y1 + 8), max(0, x0 - 8):min(W, x1 + 8)]
    bg_val = float(np.percentile(bg_patch, 92)) if bg_patch.size > 0 else 255.0
    fg_val = float(np.percentile(sub, 5)) if sub.size > 0 else 0.0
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
    return cv2.resize(
        canvas,
        (max(24, int(round(canvas.shape[1] * sc_48))), 48),
        interpolation=cv2.INTER_CUBIC,
    )


def _line_needs_inline_math_scan(box: dict, force_math_mode: bool) -> bool:
    """Avgjør om en bred DBNet-linjeboks kan inneholde tapte/forvrengte inline mattesymboler."""
    txt = box["text"].strip()
    if len(txt) < 3:
        return False
    if force_math_mode:
        return True
    # Lav/middels OCR-tillit kombinert med operatorer/matte-tegn eller tomme hull ("a  b", "6  2")
    if _has_math_symbol(txt):
        return True
    if box["score"] < 0.87 and any(c in txt for c in "=<>+-/|^_~±≤≥≠≈←→⇒△"):
        return True
    if "  " in txt and any(c in txt for c in "=<>+-/"):
        return True
    if any(ch in txt for ch in ("＋", "－", "＝", "～", "△", "←", "→")):
        return True
    return False


def _refine_math_lines_by_glyph_split(
    engine,
    gray: np.ndarray,
    mask: np.ndarray,
    boxes: List[dict],
    clf: MathSymbolClassifier,
    scale: float,
    border_px: float,
    force_math_mode: bool,
) -> int:
    """
    Løser hovedproblemet til tekst-OCR på matematikk:
    Når DBNet samler en hel formellinje (f.eks. `∀ x ∈ ℝ, ∃ ε > 0 ⇒ |f(x) - L| < ε` eller
    `∂f / ∂x + ∇g = ∞, A ⊆ B`) i ÉN bred boks, mister/forvrenger PP-OCRv4 mattesymbolene!
    Denne funksjonen:
      1. Grupperer sammenhengende tegn inni linjeboksen vertikalt (slik at ÷, ≈, ≡, ±, ≤, ≥, ⊆, ⇒ samles).
      2. Kjører vektorisert `MathSymbolClassifier` på hver tegnklynge (< 0.15 ms/tegn).
      3. Hvis >= 1 sikkert mattesymbol oppdages, splittes linjen ved hvert mattesymbol, og kun
         de rene ASCII/tall-bitene mellom symbolene sendes i én samlet batch til `text_recognizer`!
    """
    if cv2 is None or engine is None or not hasattr(engine, "text_recognizer"):
        return 0

    H, W = mask.shape[:2]
    replacements: List[Tuple[int, List[dict]]] = []
    pending_rec_tasks: List[Tuple[int, int, np.ndarray, Tuple[float, float, float, float]]] = []
    total_math_found = 0

    for bi, b in enumerate(boxes):
        if not _line_needs_inline_math_scan(b, force_math_mode):
            continue
        bx0 = max(0, int(math.floor(b["left"] * scale + border_px)) - 2)
        by0 = max(0, int(math.floor(b["top"] * scale + border_px)) - 3)
        bx1 = min(W, int(math.ceil(b["right"] * scale + border_px)) + 2)
        by1 = min(H, int(math.ceil(b["bottom"] * scale + border_px)) + 3)
        bw = bx1 - bx0
        bh = by1 - by0
        if bw < 24 or bh < 10 or bh > 220:
            continue

        line_mask = mask[by0:by1, bx0:bx1]
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
        if num_l <= 2 or num_l > 220:
            continue

        raw_ccs = []
        for i in range(1, num_l):
            lx = int(stats[i, cv2.CC_STAT_LEFT])
            ly = int(stats[i, cv2.CC_STAT_TOP])
            lw = int(stats[i, cv2.CC_STAT_WIDTH])
            lh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < max(3, int(3 * scale)):
                continue
            raw_ccs.append([lx, ly, lx + lw, ly + lh, area])
        if len(raw_ccs) < 2:
            continue

        # Grupper vertikalt overlappende CCs til tegn-klynger (÷, ≡, ≈, ±, ≤, ≥, ⊆, ⇒, =, i, j, :, ;)
        raw_ccs.sort(key=lambda c: c[0])
        clusters: List[List[int]] = []
        for c in raw_ccs:
            lx0, ly0, lx1, ly1, area = c
            cw = lx1 - lx0
            attached = False
            for cl in reversed(clusters):
                cl_w = cl[2] - cl[0]
                ov_x = min(lx1, cl[2]) - max(lx0, cl[0])
                min_w = max(1, min(cw, cl_w))
                # Vertikal stabling med klar horisontal overlapp (men ikke to brede nabobokstaver som knapt overlapper)
                if ov_x >= min_w * 0.45 and max(lx1, cl[2]) - min(lx0, cl[0]) <= bh * 1.45:
                    cl[0] = min(cl[0], lx0)
                    cl[1] = min(cl[1], ly0)
                    cl[2] = max(cl[2], lx1)
                    cl[3] = max(cl[3], ly1)
                    cl[4] += area
                    attached = True
                    break
                if lx0 - cl[2] > bh * 0.5:
                    break
            if not attached:
                clusters.append([lx0, ly0, lx1, ly1, area])

        if len(clusters) < 2:
            continue

        # Klassifiser hver klynge som enten sikkert mattesymbol eller vanlig tekst-klynge
        math_hits_in_line: Dict[int, Tuple[str, float]] = {}
        line_has_strong_math = False
        b_txt_raw = b["text"].strip()
        alpha_words = re.findall(r"[A-Za-zÆØÅæøå]{3,}", b_txt_raw)
        is_clean_prose_line = (
            b["score"] >= 0.84
            and len(alpha_words) >= 2
            and not _has_math_symbol(b_txt_raw)
            and not any(op in b_txt_raw for op in "=<>+-/|^_~")
            and "  " not in b_txt_raw
        )

        # Sjekk om venstre-klynge #0 er et ekte listepunkt (`•`, `●`, `▪`, `◦`) helt til venstre på raden!
        is_leftmost_on_row = not any(
            oi != bi
            and abs(ob["center_y"] - b["center_y"]) <= max(b["height"], ob["height"]) * 0.60
            and ob["right"] < b["left"] + 2.0
            for oi, ob in enumerate(boxes)
        )
        if is_leftmost_on_row and len(clusters) >= 2:
            c0_t = (clusters[0][0], clusters[0][1], clusters[0][2], clusters[0][3], clusters[0][4])
            rest_t = [(c[0], c[1], c[2], c[3], c[4]) for c in clusters[1:]]
            if is_leading_bullet_cc(c0_t, rest_t, line_mask, scale):
                math_hits_in_line[0] = ("*", 0.96)

        for ci, (cx0, cy0, cx1, cy1, c_area) in enumerate(clusters):
            if ci in math_hits_in_line:
                continue
            cw = cx1 - cx0
            ch = cy1 - cy0
            if cw < 4 or ch < max(5, int(bh * 0.24)):
                continue
            prev_touch = ci > 0 and (cx0 - clusters[ci - 1][2]) <= max(2, int(bh * 0.14))
            next_touch = (ci + 1 < len(clusters)) and (clusters[ci + 1][0] - cx1) <= max(2, int(bh * 0.14))
            # I en ren prosasetning med høy OCR-tillit skal vi ALDRI bryte opp bokstaver som sitter
            # helt inntil nabobokstaver inni et vanlig ord (f.eks. 'Ou' i 'Output', 'll' i 'toll', 'er' i 'kilometer')!
            if is_clean_prose_line and (prev_touch or next_touch):
                continue
            crop = line_mask[cy0:cy1, cx0:cx1]
            # Ikke la sammenhengende flersiffer-klumper (f.eks. '000' med høy bredde + høy fyll) matche mattesymboler!
            c_fill = float(c_area) / max(1.0, float(cw * ch))
            if cw > bh * 1.45 and c_fill > 0.50:
                c_holes, _ = _count_holes_and_ccs(crop)
                if c_holes >= 2:
                    continue
            # Streng margin på første runde slik at vanlig tekst/kode ALDRI splittes ved en feil!
            res = clf.classify(
                crop,
                min_score=0.73 if (force_math_mode and not is_clean_prose_line) else 0.78,
                min_margin=0.045 if (force_math_mode and not is_clean_prose_line) else 0.072,
                in_math_context=force_math_mode and not is_clean_prose_line,
            )
            if res is not None:
                sym, sc, margin = res
                # Hvis midt inni et tett ord (begge sider berører tett), krev svært tydelig margin (hindrer falske treff i norske ord!)
                if prev_touch and next_touch and margin < 0.12 and sym in STRICT_MARGIN_MATH:
                    continue
                math_hits_in_line[ci] = (sym, sc)
                if margin >= 0.07 or sym in ("∀", "∃", "∈", "∉", "ℝ", "ℤ", "ℕ", "ℚ", "ℂ", "⇒", "⇔", "→", "≠", "≈", "≡", "±", "÷", "∂", "∇", "∞", "∑", "∏", "∫", "√", "≤", "≥", "⊆", "⊇", "∅"):
                    line_has_strong_math = True

        if not math_hits_in_line or (not force_math_mode and not line_has_strong_math):
            continue

        # Andre runde (nå som linjen er BEKREFTET som mattelinje): fang opp eventuelle greske bokstaver
        # samt frittstående '=' (hindrer at små isolerte '=' mellom mattesymboler feilleses som 'II' / '"^'!)
        for ci, (cx0, cy0, cx1, cy1, c_area) in enumerate(clusters):
            if ci in math_hits_in_line:
                continue
            cw = cx1 - cx0
            ch = cy1 - cy0
            if cw < 4 or ch < max(4, int(bh * 0.16)):
                continue
            crop = line_mask[cy0:cy1, cx0:cx1]
            if _is_equals_sign_crop(crop):
                math_hits_in_line[ci] = ("=", 0.96)
                continue
            if ch < max(5, int(bh * 0.24)):
                continue
            c_fill = float(c_area) / max(1.0, float(cw * ch))
            if cw > bh * 1.45 and c_fill > 0.50:
                c_holes, _ = _count_holes_and_ccs(crop)
                if c_holes >= 2:
                    continue
            res = clf.classify(
                crop,
                min_score=0.73 if force_math_mode else 0.76,
                min_margin=0.042 if force_math_mode else 0.055,
                in_math_context=True,
            )
            if res is not None:
                sym, sc, _ = res
                math_hits_in_line[ci] = (sym, sc)

        # Bygg segmenter i eksakt venstre-til-høyre rekkefølge: [tekst-spenn, mattesymbol, tekst-spenn, ...]
        line_new_boxes: List[Optional[dict]] = []
        rep_idx = len(replacements)
        span_start: Optional[int] = None

        def _flush_span(s_idx: int, e_idx: int):
            sub_cl = clusters[s_idx:e_idx]
            if not sub_cl:
                return
            sx0 = bx0 + min(c[0] for c in sub_cl)
            sy0 = by0 + min(c[1] for c in sub_cl)
            sx1 = bx0 + max(c[2] for c in sub_cl)
            sy1 = by0 + max(c[3] for c in sub_cl)
            ox0 = (sx0 - border_px) / scale
            oy0 = (sy0 - border_px) / scale
            ox1 = (sx1 - border_px) / scale
            oy1 = (sy1 - border_px) / scale
            slot_idx = len(line_new_boxes)
            line_new_boxes.append(None)
            crop_bgr = _prep_crop_for_rapid_recognizer(gray, sx0, sy0, sx1, sy1)
            pending_rec_tasks.append((rep_idx, slot_idx, crop_bgr, (ox0, oy0, ox1, oy1)))

        for ci, (cx0, cy0, cx1, cy1, _) in enumerate(clusters):
            if ci in math_hits_in_line:
                if span_start is not None:
                    _flush_span(span_start, ci)
                    span_start = None
                sym, sc = math_hits_in_line[ci]
                ox0 = (bx0 + cx0 - border_px) / scale
                oy0 = (by0 + cy0 - border_px) / scale
                ox1 = (bx0 + cx1 - border_px) / scale
                oy1 = (by0 + cy1 - border_px) / scale
                line_new_boxes.append(_make_box(ox0, oy0, ox1, oy1, sym, min(0.95, sc)))
                total_math_found += 1
            else:
                if span_start is None:
                    span_start = ci
        if span_start is not None:
            _flush_span(span_start, len(clusters))

        replacements.append((bi, line_new_boxes))

    if not replacements:
        return 0

    # Kjør ÉN samlet batch gjennom text_recognizer for alle gjenværende ASCII/tall-biter!
    if pending_rec_tasks:
        crops_batch = [t[2] for t in pending_rec_tasks]
        try:
            rec_out, _ = engine.text_recognizer(crops_batch)
        except Exception:
            rec_out = [("", 0.0)] * len(crops_batch)

        for (rep_idx, slot_idx, _, coords), (raw_txt, raw_sc) in zip(pending_rec_tasks, rec_out):
            txt = unicodedata.normalize("NFKC", str(raw_txt or "")).strip()
            # Rydd evt. fullwidth-tegn
            txt = txt.replace("＋", "+").replace("－", "-").replace("＝", "=").replace("＜", "<").replace("＞", ">")
            try:
                sc_f = float(raw_sc)
            except Exception:
                sc_f = 0.0
            if txt and sc_f >= 0.15:
                ox0, oy0, ox1, oy1 = coords
                replacements[rep_idx][1][slot_idx] = _make_box(ox0, oy0, ox1, oy1, txt, sc_f)

    # Erstatt de gamle linjeboksene i omvendt indeksrekkefølge
    for bi, new_list in reversed(replacements):
        valid = [nb for nb in new_list if nb is not None and nb["text"].strip()]
        if valid:
            boxes[bi : bi + 1] = valid

    return total_math_found


def _detect_composite_math_symbols(
    comps: List[dict],
    mask: np.ndarray,
    boxes: List[dict],
    clf: MathSymbolClassifier,
    scale: float,
    border_px: float,
    ref_h_prep: float,
    consumed: set,
) -> List[dict]:
    added = []
    n = len(comps)
    for i in range(n):
        if i in consumed:
            continue
        c = comps[i]
        cw, ch = float(c["w"]), float(c["h"])
        if cw < 3.0 * scale or cw > ref_h_prep * 1.9 or ch > ref_h_prep * 1.35:
            continue

        stack_ids = [i]
        for j in range(n):
            if j == i or j in consumed:
                continue
            o = comps[j]
            ow, oh = float(o["w"]), float(o["h"])
            if ow > ref_h_prep * 1.9 or oh > ref_h_prep * 1.25:
                continue
            ov_x = min(c["x1"], o["x1"]) - max(c["x0"], o["x0"])
            min_w = min(cw, ow)
            if ov_x < min_w * 0.45:
                continue
            if abs(o["cx"] - c["cx"]) > max(cw, ow) * 0.40:
                continue
            gap_y = max(o["y0"] - c["y1"], c["y0"] - o["y1"])
            if -ref_h_prep * 0.20 <= gap_y <= ref_h_prep * 0.60:
                stack_ids.append(j)

        if len(stack_ids) not in (2, 3):
            continue

        group = [comps[k] for k in stack_ids]
        ux0 = min(g["x0"] for g in group)
        uy0 = min(g["y0"] for g in group)
        ux1 = max(g["x1"] for g in group)
        uy1 = max(g["y1"] for g in group)
        uh = float(uy1 - uy0)
        uw = float(ux1 - ux0)
        if uh < ref_h_prep * 0.35 or uh > ref_h_prep * 1.75 or uw > ref_h_prep * 1.95:
            continue

        group_sorted = sorted(group, key=lambda g: g["cy"])
        crop = mask[uy0:uy1, ux0:ux1]
        ox0 = (ux0 - border_px) / scale
        oy0 = (uy0 - border_px) / scale
        ox1 = (ux1 - border_px) / scale
        oy1 = (uy1 - border_px) / scale
        in_math = _has_math_context_around(boxes, ox0, oy0, ox1, oy1, ref_h_prep / scale)

        if len(group_sorted) == 2 and _is_equals_sign_crop(crop):
            if in_math:
                added.append(_make_box(ox0, oy0, ox1, oy1, "=", 0.94))
                for k in stack_ids:
                    consumed.add(k)
            continue

        target_set = {"÷", "≡", "≈", "±", "∓", "⊆", "⊇", "≤", "≥", "⩽", "⩾", "≠", "≃", "≅", "⇒", "⇐", "⇔", "∴", "∵"}
        res = clf.classify(
            crop,
            allowed_symbols=target_set,
            min_score=0.70,
            min_margin=0.05,
            in_math_context=in_math,
        )
        if res is not None:
            sym, sc, _ = res
            added.append(_make_box(ox0, oy0, ox1, oy1, sym, min(0.95, sc)))
            for k in stack_ids:
                consumed.add(k)

    return added


def _detect_radical_roots(
    comps: List[dict],
    labels: np.ndarray,
    boxes: List[dict],
    scale: float,
    border_px: float,
    ref_h_prep: float,
    consumed: set,
) -> List[dict]:
    """
    Detekterer kvadratrot / n-te rot (`√(...)` / `\\sqrt[n]{...}`) ved å inspisere KUN
    rot-komponentens egne piksler (`labels == c["label"]`), slik at radikanden inni roten
    ikke forstyrrer deteksjonen!
    """
    new_boxes = []
    boxes_to_remove = set()

    for idx, c in enumerate(comps):
        if idx in consumed:
            continue
        x0, y0, x1, y1 = c["x0"], c["y0"], c["x1"], c["y1"]
        w, h = float(c["w"]), float(c["h"])
        if h < ref_h_prep * 0.80 or h > max(150.0 * scale, ref_h_prep * 6.0):
            continue
        if w < h * 0.72:
            continue
        if c["fill"] > 0.36 or c["fill"] < 0.03:
            continue

        # KRITISK: Bruk KUN pikslene som tilhører selve rot-komponenten (ikke radikanden under overstreken!)
        sub = labels[y0:y1, x0:x1] == c["label"]

        # 1. Sjekk horisontal overstrek langs toppen (øverste 22%) som dekker høyre 45%+ av bredden
        top_band = sub[: max(2, int(round(h * 0.22))), :]
        top_col_has_ink = np.any(top_band, axis=0)
        bar_start = -1
        cur_run = 0
        best_run = 0
        best_start = -1
        for col in range(int(w)):
            if top_col_has_ink[col]:
                if cur_run == 0:
                    bar_start = col
                cur_run += 1
                if cur_run > best_run:
                    best_run = cur_run
                    best_start = bar_start
            else:
                cur_run = 0

        if best_run < w * 0.42 or (best_start + best_run) < w * 0.82 or best_start < max(3, int(w * 0.08)):
            continue

        # 2. Selve rot-komponenten skal IKKE ha blekk i rommet under overstreken til høyre (åpen ramme!)
        under_top = max(3, int(round(h * 0.26)))
        under_right = sub[under_top:, best_start + max(1, int(best_run * 0.12)):]
        if under_right.size == 0 or float(under_right.mean()) > 0.04:
            continue

        # 3. V-bunn på venstre side (nederste 30% har blekk i venstre krok, tomt til høyre)
        bot_band = sub[int(round(h * 0.70)):, :]
        bot_left = bot_band[:, : max(2, best_start + 3)]
        bot_right = bot_band[:, min(int(w) - 1, best_start + max(3, int(best_run * 0.18))):]
        if float(bot_left.mean()) < 0.03 or (bot_right.size > 0 and float(bot_right.mean()) > 0.03):
            continue

        rad_ox0 = (x0 + best_start - border_px) / scale
        rad_ox1 = (x1 - border_px) / scale
        rad_oy0 = (y0 - border_px) / scale
        rad_oy1 = (y1 - border_px) / scale
        full_ox0 = (x0 - border_px) / scale

        inner_ids = []
        for bi, b in enumerate(boxes):
            if bi in boxes_to_remove:
                continue
            bcx = 0.5 * (b["left"] + b["right"])
            bcy = b["center_y"]
            if (rad_ox0 - 4.0) <= bcx <= (rad_ox1 + 4.0) and (rad_oy0 - 2.0) <= bcy <= (rad_oy1 + 6.0):
                if b["left"] < rad_ox0 - 1.5 and b["text"].strip() in ("v", "V", "/", "\\", "√"):
                    boxes_to_remove.add(bi)
                    continue
                inner_ids.append(bi)

        index_id = None
        for bi, b in enumerate(boxes):
            if bi in boxes_to_remove or bi in inner_ids:
                continue
            bcx = 0.5 * (b["left"] + b["right"])
            bcy = b["center_y"]
            if (
                (full_ox0 - 4.0) <= bcx <= (rad_ox0 + 1.0)
                and (rad_oy0 - 4.0) <= bcy <= (rad_oy0 + (rad_oy1 - rad_oy0) * 0.55)
                and b["height"] < (rad_oy1 - rad_oy0) * 0.65
                and len(b["text"].strip()) <= 2
            ):
                index_id = bi
                break

        if inner_ids:
            inner_sorted = sorted(inner_ids, key=lambda bi: boxes[bi]["left"])
            rad_txt = " ".join(boxes[bi]["text"].strip() for bi in inner_sorted).strip()
            for bi in inner_ids:
                boxes_to_remove.add(bi)
            idx_txt = ""
            if index_id is not None:
                idx_txt = boxes[index_id]["text"].strip()
                boxes_to_remove.add(index_id)

            if idx_txt:
                expr = f"\\sqrt[{idx_txt}]{{{rad_txt}}}"
            elif len(rad_txt) == 1 and rad_txt.isalnum():
                expr = f"√{rad_txt}"
            else:
                expr = f"√({rad_txt})"

            new_b = _make_box(full_ox0, rad_oy0, rad_ox1, rad_oy1, expr, 0.92)
            for bi, b in enumerate(boxes):
                if bi not in boxes_to_remove and _overlap_ratio_xy(b, new_b) > 0.60:
                    if b["text"].strip() in ("v", "V", "/", "√"):
                        boxes_to_remove.add(bi)
            new_boxes.append(new_b)
            consumed.add(idx)

    if boxes_to_remove:
        boxes[:] = [b for i, b in enumerate(boxes) if i not in boxes_to_remove]
    boxes.extend(new_boxes)
    return new_boxes


def _detect_horizontal_fractions(
    comps: List[dict],
    boxes: List[dict],
    scale: float,
    border_px: float,
    ref_h_prep: float,
    img_w_prep: int,
    consumed: set,
) -> int:
    merged_count = 0
    ref_h = ref_h_prep / scale

    for idx, c in enumerate(comps):
        if idx in consumed:
            continue
        w, h = float(c["w"]), float(c["h"])
        if h > max(6.0, ref_h_prep * 0.28):
            continue
        if w < max(10.0 * scale, ref_h_prep * 0.75) or w > img_w_prep * 0.55:
            continue
        if (w / max(1.0, h)) < 3.0 or c["fill"] < 0.65:
            continue

        bx0 = (c["x0"] - border_px) / scale
        by0 = (c["y0"] - border_px) / scale
        bx1 = (c["x1"] - border_px) / scale
        by1 = (c["y1"] - border_px) / scale
        bw = max(1.0, bx1 - bx0)
        bcy = 0.5 * (by0 + by1)
        bar_cx = 0.5 * (bx0 + bx1)

        # KRITISK: En ekte brøkstrek ligger ALDRI inni en eksisterende symbolboks (som understreken i ≤ / ≥ / ⊆ / =)!
        inside_existing_symbol = False
        for b in boxes:
            bt = b["text"].strip()
            if bt in ("-", "—", "–", "_", "−"):
                continue
            if (b["left"] - 2.0) <= bar_cx <= (b["right"] + 2.0) and (b["top"] - 2.0) <= bcy <= (b["bottom"] + 2.0):
                inside_existing_symbol = True
                break
        if inside_existing_symbol:
            continue

        num_ids = []
        den_ids = []
        x_pad = max(4.0, ref_h * 0.35)
        max_vert = min(max(ref_h * 2.1, bw * 0.85), ref_h * 2.6)

        for bi, b in enumerate(boxes):
            bt = b["text"].strip()
            if not bt or bt in ("-", "—", "–", "_", "−", "≤", "≥", "<", ">", "=", "≠", "≈"):
                continue
            bcx = 0.5 * (b["left"] + b["right"])
            if not ((bx0 - x_pad) <= bcx <= (bx1 + x_pad)):
                continue
            if b["width"] > bw * 1.45 + ref_h * 0.5:
                continue
            if b["bottom"] <= bcy + 2.0 and (bcy - b["bottom"]) <= max_vert and (bcy - b["top"]) <= ref_h * 2.8:
                num_ids.append(bi)
            elif b["top"] >= bcy - 2.0 and (b["top"] - bcy) <= max_vert and (b["bottom"] - bcy) <= ref_h * 2.8:
                den_ids.append(bi)

        if not num_ids or not den_ids:
            continue

        num_left = min(boxes[i]["left"] for i in num_ids)
        num_right = max(boxes[i]["right"] for i in num_ids)
        den_left = min(boxes[i]["left"] for i in den_ids)
        den_right = max(boxes[i]["right"] for i in den_ids)
        num_cx = 0.5 * (num_left + num_right)
        den_cx = 0.5 * (den_left + den_right)
        if abs(num_cx - bar_cx) > bw * 0.45 + 4.0 or abs(den_cx - bar_cx) > bw * 0.45 + 4.0:
            continue

        num_sorted = sorted(num_ids, key=lambda i: boxes[i]["left"])
        den_sorted = sorted(den_ids, key=lambda i: boxes[i]["left"])
        num_txt = " ".join(boxes[i]["text"].strip() for i in num_sorted).strip()
        den_txt = " ".join(boxes[i]["text"].strip() for i in den_sorted).strip()
        if not num_txt or not den_txt:
            continue
        # Sammenligningsoperatorer (≤, ≥, <, >) forekommer aldri som ren teller/nevner i en brøk!
        if any(op in num_txt for op in ("≤", "≥")) or any(op in den_txt for op in ("≤", "≥")):
            continue
        if len(num_txt.split()) > 6 or len(den_txt.split()) > 6:
            continue

        all_used = set(num_ids) | set(den_ids)
        for bi, b in enumerate(boxes):
            if bi in all_used:
                continue
            if b["text"].strip() in ("-", "—", "–", "_", "−"):
                if abs(b["center_y"] - bcy) <= 4.0 and b["left"] >= bx0 - 4.0 and b["right"] <= bx1 + 4.0:
                    all_used.add(bi)

        fx0 = min(bx0, num_left, den_left)
        fx1 = max(bx1, num_right, den_right)
        fy0 = min(boxes[i]["top"] for i in num_ids)
        fy1 = max(boxes[i]["bottom"] for i in den_ids)

        frac_text = f"\\frac{{{num_txt}}}{{{den_txt}}}"
        boxes[:] = [b for i, b in enumerate(boxes) if i not in all_used]
        boxes.append(_make_box(fx0, fy0, fx1, fy1, frac_text, 0.90))
        consumed.add(idx)
        merged_count += 1

    return merged_count


def _attach_big_operator_limits(boxes: List[dict], ref_h: float) -> None:
    if len(boxes) < 2:
        return

    remove_ids = set()
    for i, op_b in enumerate(boxes):
        if i in remove_ids:
            continue
        op_txt = op_b["text"].strip()
        is_big_op = op_txt in BIG_OPERATORS
        is_lim = op_txt == "lim"
        if not is_big_op and not is_lim:
            continue

        is_integral = op_txt in ("∫", "∬", "∭", "∮")
        op_cx = 0.5 * (op_b["left"] + op_b["right"])
        op_w = op_b["width"]
        op_h = op_b["height"]

        sup_ids = []
        sub_ids = []

        for j, cand in enumerate(boxes):
            if j == i or j in remove_ids:
                continue
            ct = cand["text"].strip()
            if not ct or ct in BIG_OPERATORS or len(ct) > 16:
                continue
            if cand["height"] > max(op_h * 0.78, ref_h * 1.15):
                continue

            ccx = 0.5 * (cand["left"] + cand["right"])
            ccy = cand["center_y"]

            if is_integral:
                in_x = (op_b["left"] - op_w * 0.50) <= ccx <= (op_b["right"] + max(op_w * 1.8, ref_h * 1.8))
                if not in_x:
                    continue
                if (op_b["top"] - ref_h * 1.45) <= ccy <= (op_b["top"] + op_h * 0.34):
                    sup_ids.append(j)
                elif (op_b["bottom"] - op_h * 0.34) <= ccy <= (op_b["bottom"] + ref_h * 1.45):
                    sub_ids.append(j)
            else:
                x_tol = max(op_w * 0.95, ref_h * 1.1)
                if abs(ccx - op_cx) > x_tol:
                    continue
                if not is_lim and cand["bottom"] <= op_b["top"] + op_h * 0.25 and (op_b["top"] - cand["bottom"]) <= ref_h * 1.25:
                    sup_ids.append(j)
                elif cand["top"] >= op_b["bottom"] - op_h * 0.25 and (cand["top"] - op_b["bottom"]) <= ref_h * 1.25:
                    sub_ids.append(j)

        if not sup_ids and not sub_ids:
            continue

        new_txt = op_txt
        if sub_ids:
            sub_ids.sort(key=lambda idx: boxes[idx]["left"])
            sub_str = "".join(boxes[idx]["text"].strip() for idx in sub_ids)
            new_txt += f"_{{{sub_str}}}"
            for idx in sub_ids:
                remove_ids.add(idx)
                op_b["left"] = min(op_b["left"], boxes[idx]["left"])
                op_b["right"] = max(op_b["right"], boxes[idx]["right"])
                op_b["bottom"] = max(op_b["bottom"], boxes[idx]["bottom"])
        if sup_ids:
            sup_ids.sort(key=lambda idx: boxes[idx]["left"])
            sup_str = "".join(boxes[idx]["text"].strip() for idx in sup_ids)
            new_txt += f"^{{{sup_str}}}"
            for idx in sup_ids:
                remove_ids.add(idx)
                op_b["left"] = min(op_b["left"], boxes[idx]["left"])
                op_b["right"] = max(op_b["right"], boxes[idx]["right"])
                op_b["top"] = min(op_b["top"], boxes[idx]["top"])

        op_b["text"] = new_txt
        op_b["width"] = max(1.0, op_b["right"] - op_b["left"])
        op_b["height"] = max(1.0, op_b["bottom"] - op_b["top"])
        op_b["center_y"] = 0.5 * (op_b["top"] + op_b["bottom"])

    if remove_ids:
        boxes[:] = [b for idx, b in enumerate(boxes) if idx not in remove_ids]


def _attach_math_scripts(boxes: List[dict], ref_h: float) -> None:
    if len(boxes) < 2:
        return
    has_any_math = any(
        _has_math_symbol(b["text"]) or "\\frac" in b["text"] or "\\sqrt" in b["text"]
        for b in boxes
    )
    if not has_any_math:
        return

    boxes.sort(key=lambda b: (b["center_y"], b["left"]))
    remove_ids = set()

    for j, sc_b in enumerate(boxes):
        if j in remove_ids:
            continue
        st = sc_b["text"].strip()
        if not st or len(st) > 8 or st in BIG_OPERATORS or "\\frac" in st:
            continue
        if sc_b["height"] > ref_h * 0.85:
            continue
        if not re.match(r"^[A-Za-z0-9\+\-−∞αβγδεθλμπσω,\(\)]+$", st):
            continue

        best_base = -1
        best_gap = 1e9
        for i, base in enumerate(boxes):
            if i == j or i in remove_ids:
                continue
            bt = base["text"].strip()
            if (
                not bt
                or bt in BIG_OPERATORS
                or bt == "lim"
                or bt in ("=", "+", "-", "−", "≤", "≥", "≠", "≈", "→", "⇒", ",")
            ):
                continue
            if base["height"] < sc_b["height"] * 1.15:
                continue
            gap_x = sc_b["left"] - base["right"]
            if -ref_h * 0.15 <= gap_x <= ref_h * 0.65 and gap_x < best_gap:
                is_sup = (
                    sc_b["center_y"] < base["center_y"] - base["height"] * 0.22
                    and sc_b["bottom"] <= base["bottom"] - base["height"] * 0.15
                    and sc_b["top"] >= base["top"] - base["height"] * 1.05
                )
                is_sub = (
                    sc_b["center_y"] > base["center_y"] + base["height"] * 0.22
                    and sc_b["top"] >= base["top"] + base["height"] * 0.15
                    and sc_b["bottom"] <= base["bottom"] + base["height"] * 1.05
                )
                if is_sup or is_sub:
                    best_gap = gap_x
                    best_base = i

        if best_base >= 0:
            base = boxes[best_base]
            is_sup = sc_b["center_y"] < base["center_y"]
            script_tok = st if len(st) == 1 else f"{{{st}}}"
            base["text"] = f"{base['text']}^{script_tok}" if is_sup else f"{base['text']}_{script_tok}"
            base["right"] = max(base["right"], sc_b["right"])
            base["width"] = max(1.0, base["right"] - base["left"])
            remove_ids.add(j)

    if remove_ids:
        boxes[:] = [b for idx, b in enumerate(boxes) if idx not in remove_ids]


# ============================================================================
# 3. HOVED-PIPELINE: ENHANCE_MATH_OCR_BOXES
# ============================================================================

def enhance_math_ocr_boxes(
    prep_img: np.ndarray,
    boxes: List[dict],
    scale: float,
    border_px: float,
    force_math_mode: bool = False,
    engine=None,
) -> Tuple[List[dict], int]:
    r"""
    Beriker OCR-bokser med full mattesymbol- og 2D-formelgjenkjenning:
      0. Inline mattelinje-splitter: gjenkjenner mattesymboler INNI brede linjebokser!
      1. Kvadratrøtter / n-te røtter med overstrek (√(...), \sqrt[n]{...})
      2. Udekkede store operatorer (∑, ∏, ∫, ∬, ∭, ∮, ⋃, ⋂) & sammensatte/isolerte mattesymboler
      3. Re-verifisering av mistenkelige 1–2-tegns bokser
      4. Horisontale brøkstreker (\frac{teller}{nevner})
      5. Øvre/nedre grenser på ∑, ∏, ∫, lim + hevet/senket skrift (`x^2`, `a_n`)!
    """
    if cv2 is None or prep_img is None or prep_img.size == 0:
        return boxes, 0

    clf = get_math_classifier()
    if not clf.ready:
        return boxes, 0

    gray, mask = _extract_local_ink_mask(prep_img, scale)
    H, W = mask.shape[:2]
    if H < 14 or W < 14:
        return boxes, 0

    math_hits = 0

    # 0. Splitt og gjenkjenn mattesymboler INNI brede linjebokser (løser ∀, ∈, ℝ, ∃, ⇒, ≠, ÷, ∂, ∇, ∞, ⊆, ≈, ± i setninger!)
    math_hits += _refine_math_lines_by_glyph_split(
        engine, gray, mask, boxes, clf, scale, border_px, force_math_mode
    )

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_l <= 1 or num_l > 950:
        return boxes, math_hits

    ref_h = _median([b["height"] for b in boxes if b["height"] >= 6.0]) if boxes else 16.0
    ref_h = max(8.0, min(64.0, ref_h))
    ref_h_prep = ref_h * scale
    margin_lim = border_px * 0.40

    comps: List[dict] = []
    for i in range(1, num_l):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if x < margin_lim or y < margin_lim or (x + w) > (W - margin_lim) or (y + h) > (H - margin_lim):
            continue
        if area < max(4, int(4 * scale)):
            continue
        if h > max(180.0 * scale, ref_h_prep * 6.5) or w > W * 0.72:
            continue
        comps.append(
            {
                "label": i,
                "x0": x,
                "y0": y,
                "x1": x + w,
                "y1": y + h,
                "w": w,
                "h": h,
                "cx": x + w * 0.5,
                "cy": y + h * 0.5,
                "area": area,
                "fill": float(area) / max(1.0, float(w * h)),
            }
        )

    if not comps:
        return boxes, math_hits

    consumed = set()

    # A. Kvadratrøtter med horisontal overstrek (√(...))
    roots = _detect_radical_roots(comps, labels, boxes, scale, border_px, ref_h_prep, consumed)
    math_hits += len(roots)

    # B. Udekkede CCs (store operatorer ∑, ∏, ∫, ∮ + frittstående symboler)
    def _is_covered_by_boxes(c_item: dict) -> bool:
        ocx = (c_item["cx"] - border_px) / scale
        ocy = (c_item["cy"] - border_px) / scale
        for b in boxes:
            if _is_in_box(ocx, ocy, b, pad=2.0):
                return True
        return False

    uncovered_comps = []
    uncovered_indices = []
    for ci, c in enumerate(comps):
        if ci in consumed:
            continue
        if not _is_covered_by_boxes(c):
            uncovered_comps.append(c)
            uncovered_indices.append(ci)

    # B1. Sammensatte 2–3-komponent mattesymboler (÷, ≡, ≈, ±, ∓, ⊆, ⊇, ∥, ∴, ∵)
    sub_consumed = set()
    comp_boxes = _detect_composite_math_symbols(
        uncovered_comps, mask, boxes, clf, scale, border_px, ref_h_prep, sub_consumed
    )
    for sc_i in sub_consumed:
        consumed.add(uncovered_indices[sc_i])
    for cb in comp_boxes:
        if not any(_overlap_ratio_xy(b, cb) > 0.35 for b in boxes):
            boxes.append(cb)
            math_hits += 1

    # B2. Enkelt-komponent udekkede mattesymboler (høye ∑, ∏, ∫, ∮ + ∞, π, α, ∂, ∇, ∈, ∀, ∃, ℝ...)
    for local_i, c in enumerate(uncovered_comps):
        if local_i in sub_consumed:
            continue
        ci = uncovered_indices[local_i]
        orig_w = c["w"] / scale
        orig_h = c["h"] / scale
        if orig_h < max(6.0, ref_h * 0.40) or orig_h > max(145.0, ref_h * 6.0):
            continue
        if orig_w < 3.0 or orig_w > max(110.0, ref_h * 4.5):
            continue
        if c["h"] <= max(5.5, ref_h_prep * 0.28) and (c["w"] / max(1.0, float(c["h"]))) >= 2.8:
            continue

        ox0 = (c["x0"] - border_px) / scale
        oy0 = (c["y0"] - border_px) / scale
        ox1 = (c["x1"] - border_px) / scale
        oy1 = (c["y1"] - border_px) / scale

        is_tall = orig_h >= ref_h * 1.28
        in_math = force_math_mode or is_tall or _has_math_context_around(boxes, ox0, oy0, ox1, oy1, ref_h)
        # Bruk komponentens egen maske så evt. nærliggende grenser (0, ∞) ikke forurenser ∫!
        crop = (labels[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255

        allowed = BIG_OPERATORS if (is_tall and orig_h >= ref_h * 1.65) else None
        res = clf.classify(
            crop,
            allowed_symbols=allowed,
            min_score=0.66 if is_tall else (0.70 if force_math_mode else 0.74),
            min_margin=0.025 if is_tall else (0.035 if force_math_mode else 0.055),
            in_math_context=in_math,
            is_tall_operator=is_tall,
        )
        if res is not None:
            sym, sc, _ = res
            boxes.append(_make_box(ox0, oy0, ox1, oy1, sym, min(0.95, sc)))
            consumed.add(ci)
            math_hits += 1

    # B3. Sammenføy nabostilte integraltegn (∫ ∫ -> ∬, ∫ ∫ ∫ -> ∭)
    int_indices = [i for i, b in enumerate(boxes) if b["text"].strip() == "∫"]
    if len(int_indices) >= 2:
        int_indices.sort(key=lambda i: boxes[i]["left"])
        drop_ints = set()
        k = 0
        while k < len(int_indices):
            grp = [int_indices[k]]
            while k + 1 < len(int_indices):
                prev_b = boxes[grp[-1]]
                next_b = boxes[int_indices[k + 1]]
                gap = next_b["left"] - prev_b["right"]
                if (
                    abs(next_b["center_y"] - prev_b["center_y"]) <= prev_b["height"] * 0.25
                    and -prev_b["width"] * 0.3 <= gap <= prev_b["width"] * 0.75
                    and len(grp) < 3
                ):
                    grp.append(int_indices[k + 1])
                    k += 1
                else:
                    break
            if len(grp) >= 2:
                first = boxes[grp[0]]
                first["text"] = "∬" if len(grp) == 2 else "∭"
                for gi in grp[1:]:
                    first["right"] = max(first["right"], boxes[gi]["right"])
                    first["top"] = min(first["top"], boxes[gi]["top"])
                    first["bottom"] = max(first["bottom"], boxes[gi]["bottom"])
                    drop_ints.add(gi)
                first["width"] = max(1.0, first["right"] - first["left"])
                first["height"] = max(1.0, first["bottom"] - first["top"])
            k += 1
        if drop_ints:
            boxes[:] = [b for idx, b in enumerate(boxes) if idx not in drop_ints]

    # C. Re-verifiser mistenkelige 1–2-tegns bokser
    SUSPECT_MAP: Dict[str, set] = {
        "f": {"∫", "∮"}, "J": {"∫", "∮"}, "S": {"∫", "∮", "∑"}, "/": {"∫", "≠"},
        "E": {"∑", "∈", "∃", "≡"}, "M": {"∑"}, "W": {"∑", "ω", "Ω"}, "3": {"∃", "ε", "ξ"},
        "8": {"∞"}, "oo": {"∞"}, "00": {"∞"}, "o0": {"∞"}, "0o": {"∞"},
        "n": {"π", "∏", "∩", "η"}, "TT": {"π", "∏", "Π"}, "II": {"∏", "∥", "Π"}, "H": {"∏", "∥"},
        "A": {"∀", "Δ", "Λ"}, "V": {"∇", "∨", "∀", "√"}, "v": {"∨", "√", "ν"},
        "u": {"∪", "μ"}, "U": {"∪", "⋃"}, "c": {"⊂", "⊆"}, "C": {"⊂", "⊆", "ℂ"},
        "e": {"∈", "ε"}, "a": {"α", "∂"}, "d": {"∂", "δ"}, "b": {"β"}, "y": {"γ", "ψ"},
        "g": {"γ"}, "p": {"ρ", "π"}, "w": {"ω"}, "t": {"±", "τ", "⊥"}, "T": {"⊥", "Γ"},
        "R": {"ℝ"}, "Z": {"ℤ"}, "N": {"ℕ"}, "Q": {"ℚ", "Θ", "Ω"}, "P": {"Π", "ρ"},
        "#": {"≠"}, "=": {"≈", "≡", "≠", "⇒", "⇔"}, "~": {"≈", "∼", "≃"},
        "+": {"±", "∓", "⊕"}, "-": {"→", "←", "↔", "÷", "∓", "±"},
        "->": {"→", "↦"}, "<-": {"←"}, "=>": {"⇒"}, "<=>": {"⇔"},
        "O": {"∅", "Θ", "Ω", "⊕", "⊗"}, "0": {"∅", "Θ", "θ"},
        "x": {"×", "χ"}, "X": {"×", "χ"}, "L": {"∠", "⊥"},
    }
    for b in boxes:
        bt = b["text"].strip()
        if not bt or len(bt) > 2 or _has_math_symbol(bt):
            continue
        is_tall = b["height"] >= ref_h * 1.28
        cand_syms = SUSPECT_MAP.get(bt)
        if cand_syms is None and not is_tall and b["score"] >= 0.78:
            continue
        in_math = force_math_mode or is_tall or _has_math_context_around(
            boxes, b["left"], b["top"], b["right"], b["bottom"], ref_h
        )
        if not in_math:
            continue
        if b["score"] >= 0.93 and not is_tall and bt not in ("oo", "00", "TT", "II", "#", "~", "->", "=>"):
            continue

        px0 = max(0, int(math.floor(b["left"] * scale + border_px)) - 2)
        py0 = max(0, int(math.floor(b["top"] * scale + border_px)) - 2)
        px1 = min(W, int(math.ceil(b["right"] * scale + border_px)) + 2)
        py1 = min(H, int(math.ceil(b["bottom"] * scale + border_px)) + 2)
        if px1 - px0 < 4 or py1 - py0 < 5:
            continue
        patch = mask[py0:py1, px0:px1]
        ys, xs = np.where(patch > 0)
        if len(xs) < 6:
            continue
        crop = patch[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        res = clf.classify(
            crop,
            allowed_symbols=cand_syms if (cand_syms and not is_tall) else None,
            min_score=0.68 if is_tall else 0.75,
            min_margin=0.035 if is_tall else 0.065,
            in_math_context=True,
        )
        if res is not None:
            sym, sc, _ = res
            b["text"] = sym
            b["score"] = max(b["score"], min(0.95, sc))
            math_hits += 1

    # D. Knytt hevet/senket skrift før brøkstrek slik at f.eks. n^2 i nevneren blir `n^2` inni `\frac{1}{n^2}`!
    if math_hits > 0 or force_math_mode:
        _attach_math_scripts(boxes, ref_h)

    # E. Horisontale brøkstreker (\frac{teller}{nevner}) — hopp over streker som allerede er dekket av eksisterende symbolbokser (f.eks. understreken i ≤/≥)!
    frac_hits = _detect_horizontal_fractions(comps, boxes, scale, border_px, ref_h_prep, W, consumed)
    math_hits += frac_hits

    # F. Knytt øvre/nedre grenser til ∑, ∏, ∫, ∬, ∮, ⋃, ⋂, lim
    _attach_big_operator_limits(boxes, ref_h)

    # G. Andre runde scripts (f.eks. eksponent på parentes eller brøk)
    if math_hits > 0 or force_math_mode:
        _attach_math_scripts(boxes, ref_h)

    return boxes, math_hits
