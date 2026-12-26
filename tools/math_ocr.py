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


# Komplett katalog av vanlige matematiske symboler (95 symboler — inkl. flerdimensjonal kalkulus og HELE det greske mattealfabetet!)
ALL_GREEK_LOWER: List[str] = [
    "α", "β", "γ", "δ", "ε", "ϵ", "ζ", "η", "θ", "ϑ", "ι", "κ", "ϰ", "λ",
    "μ", "ν", "ξ", "π", "ϖ", "ρ", "ϱ", "σ", "ς", "τ", "υ", "φ", "ϕ", "χ", "ψ", "ω",
]
ALL_GREEK_UPPER: List[str] = [
    "Γ", "Δ", "Θ", "Λ", "Ξ", "Π", "Σ", "Υ", "Φ", "Ψ", "Ω",
]
ALL_GREEK_SYMBOLS = set(ALL_GREEK_LOWER) | set(ALL_GREEK_UPPER)

MATH_SYMBOLS: List[str] = [
    # Store operatorer (rekker, produkter, integraler inkl. linje-/flate-/volumintegraler, mengder)
    "∑", "∏", "∫", "∬", "∭", "∮", "∯", "∰", "⋃", "⋂",
    # Kalkulus, vektoranalyse & røtter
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
    # Geometri & vinkler (dobbel norm `‖` detekteres geometrisk fra to sidestilte `|`, så den aldri kolliderer med `i`)
    "⊥", "∥", "∠",
] + ALL_GREEK_LOWER + ALL_GREEK_UPPER

BIG_OPERATORS = {"∑", "∏", "∫", "∬", "∭", "∮", "∯", "∰", "⋃", "⋂"}

ASCII_CONFUSABLES: List[str] = (
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    + list("+-=<>()[]{}|/\\.,:;!?*&#~^_")
    + [
        # Sammenhengende flersiffer- og flertegns-klynger (hindrer at '000' / '88' / 'Ou' / 'er' / 'll'
        # feilklassifiseres som brede mattesymboler som '⇔', '∞', '∝' eller 'Π' — uten å blokkere ekte '∞' med '00'/'oo'!)
        "000", "0000", "10", "100", "88", "80", "08", "99", "66",
        "ooo", "OOO", "Ou", "ou", "er", "re", "in", "on", "an", "en",
        "mm", "nn", "rn", "cl", "ll", "fi", "fl", "ff", "ti", "tt", "tr", "st", "ar", "or",
        "ut", "ne", "se", "et", "at", "av", "og",
    ]
)

ARROW_MATH_SYMBOLS = {"→", "←", "↔", "⇒", "⇐", "⇔", "↦"}

STRICT_MARGIN_MATH = {
    "×", "∨", "∧", "∪", "∩", "⊂", "⊃", "∼", "∥", "Γ", "Λ", "Ξ", "Π", "Σ", "Υ", "∝", "∞",
    "α", "γ", "δ", "ε", "ϵ", "ζ", "η", "ϑ", "ι", "κ", "ϰ", "μ", "ν", "ϖ", "ρ", "ϱ", "σ", "ς", "τ", "υ", "χ", "ω",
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
        ("cambriab.ttf", 0, "bold"),      # Cambria Bold (matcher KaTeX/skjermvekt for store greske bokstaver som Φ, Ψ, Ω)
        ("times.ttf", 0, "serif"),        # Times New Roman
        ("timesi.ttf", 0, "italic"),      # Times Italic
        ("timesbd.ttf", 0, "bold"),       # Times Bold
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
        self.math_fill: Optional[np.ndarray] = None
        self.math_holes: Optional[np.ndarray] = None
        self.math_ncc: Optional[np.ndarray] = None

        self.ascii_labels: List[str] = []
        self.ascii_blur: Optional[np.ndarray] = None
        self.ascii_hog: Optional[np.ndarray] = None
        self.ascii_log_ar: Optional[np.ndarray] = None
        self.ascii_fill: Optional[np.ndarray] = None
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
                    if kind in ("serif", "italic", "bold", "sans"):
                        math_fonts.append((f, kind))
            except Exception:
                continue

        if not math_fonts:
            return

        m_labels, m_blurs, m_hogs, m_ars, m_fills, m_holes, m_nccs = [], [], [], [], [], [], []
        common_serif_math = (
            set(ALL_GREEK_SYMBOLS)
            | {"±", "×", "÷", "≤", "≥", "≠", "≈", "∞", "√", "∫", "∑", "∏", "∂"}
        )
        # Symmetrisk malbank: bruk bold-fonter (Cambria Bold / Times Bold) kun for greske symboler OG symmetrisk på ASCII_CONFUSABLES,
        # og ALDRI asymmetrisk dilatering som kunstig løfter greske symboler over vanlige bokstaver/sifre!
        for sym in MATH_SYMBOLS:
            seen_for_sym = []
            for font, kind in math_fonts:
                if kind == "sans" and sym not in ALL_GREEK_UPPER:
                    continue
                if kind == "bold" and sym not in ALL_GREEK_SYMBOLS:
                    continue
                if kind not in ("math", "sans", "bold") and sym not in common_serif_math:
                    continue
                # Bruk kursiv kun for små greske bokstaver (store greske som Φ, Ω, Δ er oppreiste i LaTeX/KaTeX!)
                if kind == "italic" and sym in ALL_GREEK_UPPER:
                    continue
                crop = _render_char_binary(sym, font)
                if crop is None:
                    continue
                variants = [crop]
                # Legg til skråstilt (~16° KaTeX/LaTeX Computer Modern) variant for alle integraltyper!
                if kind == "math" and sym in ("∫", "∬", "∭", "∮", "∯", "∰"):
                    ch_h, ch_w = crop.shape[:2]
                    shear = 0.28
                    extra_w = int(math.ceil(ch_h * shear)) + 4
                    M = np.array([[1.0, -shear, float(extra_w - 2)], [0.0, 1.0, 0.0]], dtype=np.float32)
                    warped = cv2.warpAffine(crop, M, (ch_w + extra_w, ch_h), flags=cv2.INTER_LINEAR, borderValue=0)
                    wmask = (warped > 96).astype(np.uint8) * 255
                    ys_w, xs_w = np.where(wmask > 0)
                    if len(xs_w) >= 8:
                        variants.append(wmask[int(ys_w.min()):int(ys_w.max()) + 1, int(xs_w.min()):int(xs_w.max()) + 1])
                for var_crop in variants:
                    feat = extract_glyph_features(var_crop)
                    if feat is None:
                        continue
                    b_vec, h_vec, lar, fl, holes, ncc = feat
                    if any(float(np.dot(b_vec, prev)) > 0.988 for prev in seen_for_sym):
                        continue
                    seen_for_sym.append(b_vec)
                    m_labels.append(sym)
                    m_blurs.append(b_vec)
                    m_hogs.append(h_vec)
                    m_ars.append(lar)
                    m_fills.append(fl)
                    m_holes.append(holes)
                    m_nccs.append(ncc)

        a_labels, a_blurs, a_hogs, a_ars, a_fills, a_holes, a_nccs = [], [], [], [], [], [], []
        for ch in ASCII_CONFUSABLES:
            seen_for_ch = []
            for font, _ in ascii_fonts:
                crop = _render_char_binary(ch, font)
                if crop is None:
                    continue
                feat = extract_glyph_features(crop)
                if feat is None:
                    continue
                b_vec, h_vec, lar, fl, holes, ncc = feat
                if any(float(np.dot(b_vec, prev)) > 0.988 for prev in seen_for_ch):
                    continue
                seen_for_ch.append(b_vec)
                a_labels.append(ch)
                a_blurs.append(b_vec)
                a_hogs.append(h_vec)
                a_ars.append(lar)
                a_fills.append(fl)
                a_holes.append(holes)
                a_nccs.append(ncc)

        if m_blurs and a_blurs:
            self.math_labels = m_labels
            self.math_blur = np.stack(m_blurs, axis=0)
            self.math_hog = np.stack(m_hogs, axis=0)
            self.math_log_ar = np.array(m_ars, dtype=np.float32)
            self.math_fill = np.array(m_fills, dtype=np.float32)
            self.math_holes = np.array(m_holes, dtype=np.int32)
            self.math_ncc = np.array(m_nccs, dtype=np.int32)

            self.ascii_labels = a_labels
            self.ascii_blur = np.stack(a_blurs, axis=0)
            self.ascii_hog = np.stack(a_hogs, axis=0)
            self.ascii_log_ar = np.array(a_ars, dtype=np.float32)
            self.ascii_fill = np.array(a_fills, dtype=np.float32)
            self.ascii_holes = np.array(a_holes, dtype=np.int32)
            self.ascii_ncc = np.array(a_nccs, dtype=np.int32)
            self.ready = True

    def _score_against(
        self,
        b_vec: np.ndarray,
        h_vec: np.ndarray,
        log_ar: float,
        fill: float,
        holes: int,
        n_cc: int,
        blur_mat: np.ndarray,
        hog_mat: np.ndarray,
        lar_arr: np.ndarray,
        fill_arr: np.ndarray,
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
            b_vec, h_vec, log_ar, fill, holes, n_cc,
            self.math_blur, self.math_hog, self.math_log_ar, self.math_fill, self.math_holes, self.math_ncc,
        )
        if allowed_symbols is not None:
            mask = np.array([lbl in allowed_symbols for lbl in self.math_labels], dtype=bool)
            if not np.any(mask):
                return None
            m_scores = np.where(mask, m_scores, -10.0)

        best_m_idx = int(np.argmax(m_scores))
        best_m_score = float(m_scores[best_m_idx])
        best_sym = self.math_labels[best_m_idx]

        # Skille symmetrisk stor `Φ` fra liten kursiv `ϕ` når begge har 2 lukkede hull og `Φ` scorer nesten likt
        if best_sym == "ϕ" and holes == 2 and -0.25 <= log_ar <= 0.22:
            fg_p = bin_crop > 0
            hp, wp = fg_p.shape[:2]
            if hp >= 10 and wp >= 8:
                top_cov_p = float(fg_p[:max(1, int(hp * 0.18)), :].any(axis=0).mean())
                bot_cov_p = float(fg_p[min(hp - 1, int(hp * 0.82)):, :].any(axis=0).mean())
                h2p, w2p = max(1, hp // 2), max(1, wp // 2)
                sym_v = abs(float(fg_p[:h2p, :].mean()) - float(fg_p[h2p:, :].mean()))
                if top_cov_p >= 0.25 and bot_cov_p >= 0.25 and sym_v <= 0.14:
                    phi_mask = np.array([lbl == "Φ" for lbl in self.math_labels], dtype=bool)
                    if np.any(phi_mask):
                        phi_sc = float(np.max(np.where(phi_mask, m_scores, -10.0)))
                        if phi_sc >= best_m_score - 0.06:
                            best_sym = "Φ"
                            best_m_score = max(best_m_score, phi_sc)

        if best_sym == "⩽":
            best_sym = "≤"
        elif best_sym == "⩾":
            best_sym = "≥"

        a_scores = self._score_against(
            b_vec, h_vec, log_ar, fill, holes, n_cc,
            self.ascii_blur, self.ascii_hog, self.ascii_log_ar, self.ascii_fill, self.ascii_holes, self.ascii_ncc,
        )
        # Ikke la et lite punktum/komma/apostrof (`.`, `,`, `'`) slå ut ekte mattesymboler med hull eller åpen struktur (`Φ`, `Θ`, `∞`),
        # MEN behold `.` for solide runde prikker/kulepunkter (`holes == 0` og `fill >= 0.66`) så `•` aldri blir `Φ`!
        if holes >= 1 or fill < 0.66:
            dot_mask = np.array([lbl not in (".", ",", "'", "`") for lbl in self.ascii_labels], dtype=bool)
            a_scores = np.where(dot_mask, a_scores, -10.0)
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

        if best_sym in ("Φ", "Θ", "θ", "ϕ", "∅") and holes == 0 and fill >= 0.60:
            return None

        if best_sym == "∞":
            if log_ar < 0.22:
                return None
            # Ekte '∞' har en tydelig innsnevring i midten (i motsetning til brede ovale '00'/'000')
            if not _is_valid_infinity_geometry(bin_crop):
                return None
        # Krev svært tydelig margin for sjeldne greske varianter som lett forveksles med sifre/bokstavpar (`1.` -> `ι`, `er` -> `ϖ`, `y` -> `η`, `3` -> `ϑ`)
        if best_sym in ("ι", "ϖ", "ς", "υ", "ϰ", "ϱ") and margin < (0.09 if in_math_context else 0.14):
            return None
        if best_sym == "ι" and best_ascii in ("1", "I", "l", "i", "|", "!") and margin < 0.14:
            return None
        if best_sym == "ϖ" and best_ascii in ("er", "en", "on", "ou", "oo", "w", "m") and margin < 0.14:
            return None
        if best_sym == "ϑ" and best_ascii in ("3", "8", "0", "9", "g") and margin < 0.10:
            return None
        if best_sym == "π":
            # Ekte `π` har to adskilte ben i bunnen (tomt midtfelt nederst) — hindrer at kursiv `E` eller `Z` matcher `π`!
            fg_pi = bin_crop > 0
            h_pi, w_pi = fg_pi.shape[:2]
            if h_pi >= 8 and w_pi >= 8:
                bot_band = fg_pi[min(h_pi - 1, int(h_pi * 0.76)):, :]
                bot_cov_pi = float(bot_band.any(axis=0).mean())
                bot_mid_pi = float(bot_band[:, int(w_pi * 0.35):max(int(w_pi * 0.35) + 1, int(w_pi * 0.65))].mean())
                if bot_cov_pi >= 0.70 and bot_mid_pi >= 0.38:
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
        if best_sym == "Σ" and in_math_context and (is_tall_operator or bin_crop.shape[0] >= 36):
            best_sym = "∑"
        if best_sym == "Π" and in_math_context and (is_tall_operator or bin_crop.shape[0] >= 36):
            best_sym = "∏"

        if best_m_score >= req_score and margin >= req_margin:
            return best_sym, best_m_score, margin
        return None

    def classify_ascii_char(
        self,
        bin_crop: np.ndarray,
        allowed_chars: Optional[set] = None,
        min_score: float = 0.58,
    ) -> Optional[Tuple[str, float]]:
        """Rask multi-font gjenkjenning av ett enkelt ASCII-tegn (siffer/variabel) som reserve for små brøktall/indekser."""
        if not self.ready or self.ascii_blur is None:
            return None
        feat = extract_glyph_features(bin_crop)
        if feat is None:
            return None
        b_vec, h_vec, log_ar, fill, holes, n_cc = feat
        if fill < 0.04 or fill > 0.92:
            return None
        scores = self._score_against(
            b_vec, h_vec, log_ar, fill, holes, n_cc,
            self.ascii_blur, self.ascii_hog, self.ascii_log_ar, self.ascii_fill, self.ascii_holes, self.ascii_ncc,
        )
        if allowed_chars is not None:
            mask = np.array([lbl in allowed_chars for lbl in self.ascii_labels], dtype=bool)
            if not np.any(mask):
                return None
            scores = np.where(mask, scores, -10.0)
        else:
            mask = np.array([len(lbl) == 1 for lbl in self.ascii_labels], dtype=bool)
            scores = np.where(mask, scores, -10.0)
            if holes >= 1 or fill < 0.68 or min(bin_crop.shape[:2]) >= 8:
                dot_mask = np.array([lbl not in (".", "`") for lbl in self.ascii_labels], dtype=bool)
                scores = np.where(dot_mask, scores, -10.0)
        best_i = int(np.argmax(scores))
        best_sc = float(scores[best_i])
        if best_sc >= min_score:
            return self.ascii_labels[best_i], best_sc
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
    """Skiller ekte '∞' (bredde >= 1.44, moderat fyll <= 0.62, <= 2 hull) fra sammenhengende '000'/'ne'."""
    if bin_crop is None or bin_crop.size == 0:
        return False
    h, w = bin_crop.shape[:2]
    if w < 6 or h < 4:
        return False
    ar = float(w) / max(1.0, float(h))
    if ar < 1.44:
        return False
    fg = bin_crop > 0
    if float(fg.mean()) > 0.62:
        return False
    holes, _ = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    if holes >= 3 or (h >= 18 and holes == 0):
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


def _classify_delimiter_crop(sub_mask: np.ndarray) -> Optional[str]:
    """
    Geometrisk klassifikator for høye og inline avgrensere: `(`, `)`, `[`, `]`, `{`, `}`, `|`.
    Skiller sikkert mellom:
      - `|` (rett vertikal strek)
      - `[` / `]` (flate horisontale topp/bunn-armer i de ytterste 8 % + rett vertikal stamme i midten)
      - `{` / `}` (skarp midtspiss + rett vertikal stamme ved 18..36 % og 64..82 % + utoverbøyde ender)
      - `(` / `)` (jevn parabolsk bue uten horisontale haker eller skarp midtspiss).
    """
    if sub_mask is None or sub_mask.size == 0:
        return None
    fg = sub_mask > 0
    h, w = fg.shape[:2]
    if h < 14 or w < 2:
        return None
    ar = float(w) / max(1.0, float(h))
    if ar > 0.52:
        return None
    fill = float(fg.mean())
    if fill < 0.06:
        return None

    def _band_stats(y_a: float, y_b: float) -> Optional[Tuple[float, float]]:
        r0 = max(0, int(round(h * y_a)))
        r1 = min(h, max(r0 + 1, int(round(h * y_b))))
        _, xs_b = np.where(fg[r0:r1, :])
        if len(xs_b) == 0:
            return None
        mean_x = float(xs_b.mean()) / max(1.0, float(w - 1))
        span_x = float(xs_b.max() - xs_b.min() + 1) / max(1.0, float(w))
        return mean_x, span_x

    st_vtop = _band_stats(0.0, 0.08)
    st_vbot = _band_stats(0.92, 1.0)
    st_top = _band_stats(0.0, 0.14)
    st_bot = _band_stats(0.86, 1.0)
    st_outer_t = _band_stats(0.14, 0.24)
    st_outer_b = _band_stats(0.76, 0.86)
    st_near_t = _band_stats(0.30, 0.40)
    st_near_b = _band_stats(0.60, 0.70)
    st_mid = _band_stats(0.42, 0.58)
    if not (st_vtop and st_vbot and st_top and st_bot and st_mid):
        return None

    x_top, _ = st_top
    x_bot, _ = st_bot
    _, span_vtop = st_vtop
    _, span_vbot = st_vbot
    x_mid, _ = st_mid
    x_ends = 0.5 * (x_top + x_bot)

    # 1. Rett vertikal strek `|` (determinant / absoluttverdi — kan ha fill == 1.00!)
    if ar <= 0.16 and fill >= 0.64 and abs(x_top - x_mid) <= 0.14 and abs(x_bot - x_mid) <= 0.14:
        return "|"
    if fill > 0.90:
        return None

    # Gjennomsnittlig radbredde i midtpartiet (utelukker lukkede bokstaver/bokser som 0/D/O)
    mid_rows = fg[int(round(h * 0.25)):max(int(round(h * 0.25)) + 1, int(round(h * 0.75))), :]
    row_spans = []
    for row in mid_rows:
        xs_r = np.where(row)[0]
        if len(xs_r) > 0:
            row_spans.append(float(xs_r[-1] - xs_r[0] + 1) / max(1.0, float(w)))
    if not row_spans:
        return None
    med_mid_row_span = _median(row_spans)

    # 2. Firkantparenteser `[` / `]`:
    #    Må ha brede, flate horisontale armer helt øverst (0..8%) og helt nederst (92..100%)
    #    OG helt rett vertikal stamme gjennom midtpartiet (liten krumming mellom outer og mid)!
    if (
        span_vtop >= 0.68
        and span_vbot >= 0.68
        and med_mid_row_span <= 0.46
        and st_outer_t
        and st_outer_b
    ):
        x_outer = 0.5 * (st_outer_t[0] + st_outer_b[0])
        straight_stem = abs(x_outer - x_mid) <= 0.10
        if straight_stem:
            if x_mid <= 0.36 and (x_ends - x_mid) >= 0.10:
                return "["
            if x_mid >= 0.64 and (x_mid - x_ends) >= 0.10:
                return "]"

    # 3. Krøllparenteser `{` / `}`:
    #    Skarp midtspiss (stor hopp fra x_mid til x_near allerede ved y=30..40%) + rett vertikal stamme
    #    mellom y=18..36% (liten endring fra x_near til x_outer), mens parabolsk `(` buer jevnt hele veien!
    if (
        st_outer_t
        and st_outer_b
        and st_near_t
        and st_near_b
        and med_mid_row_span <= 0.56
        and abs(x_top - x_bot) <= 0.24
    ):
        st_center = _band_stats(0.46, 0.54)
        if st_center:
            x_c = st_center[0]
            x_near = 0.5 * (st_near_t[0] + st_near_b[0])
            x_outer = 0.5 * (st_outer_t[0] + st_outer_b[0])
            # For `{`: x_c (spiss venstre) << x_near ≈ x_outer << x_ends (kroker høyre)
            tot_l = x_ends - x_c
            if tot_l >= 0.28 and (x_near - x_c) >= tot_l * 0.36 and abs(x_outer - x_near) <= 0.16 and (x_ends - x_outer) >= 0.14:
                return "{"
            # For `}`: x_c (spiss høyre) >> x_near ≈ x_outer >> x_ends (kroker venstre)
            tot_r = x_c - x_ends
            if tot_r >= 0.28 and (x_c - x_near) >= tot_r * 0.36 and abs(x_outer - x_near) <= 0.16 and (x_outer - x_ends) >= 0.14:
                return "}"

    # 4. Runde parenteser `(` / `)` (jevn symmetrisk bue, slank enkeltstrek i midten)
    if 0.08 <= fill <= 0.58 and 0.10 <= ar <= 0.48 and med_mid_row_span <= 0.56 and abs(x_top - x_bot) <= 0.24:
        if (x_ends - x_mid) >= 0.15:
            return "("
        if (x_mid - x_ends) >= 0.15:
            return ")"

    return None


def _classify_angle_bracket_crop(bin_crop: np.ndarray) -> Optional[str]:
    """
    Skiller høye vektor-/indreprodukt-vinkelparenteser `⟨` / `⟩` (`\\langle` / `\\rangle`)
    100 % fra runde parenteser `(` / `)` ved skarp lineær V-vinkel i kvartilpunktene
    (`frac_q >= 0.43` for rettlinjet `⟨`/`⟩` vs `0.15..0.32` for avrundet `(`/`)`)!
    """
    if bin_crop is None or bin_crop.size == 0:
        return None
    fg = bin_crop > 0
    h, w = fg.shape[:2]
    if h < 16 or w < 4:
        return None
    ar = float(w) / max(1.0, float(h))
    fill = float(fg.mean())
    if not (0.12 <= ar <= 0.46) or not (0.08 <= fill <= 0.55):
        return None
    holes, ncc = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    if holes != 0 or ncc != 1:
        return None
    xs_by_row = []
    for r in range(h):
        cxs = np.where(fg[r])[0]
        if len(cxs) > 0:
            xs_by_row.append(float(cxs.mean()) / max(1.0, float(w - 1)))
    if len(xs_by_row) < int(h * 0.85):
        return None
    n_r = len(xs_by_row)
    top_x = xs_by_row[0]
    bot_x = xs_by_row[-1]
    mid_x = xs_by_row[n_r // 2]
    q1 = xs_by_row[n_r // 4]
    q3 = xs_by_row[(3 * n_r) // 4]
    if abs(top_x - bot_x) > 0.28:
        return None
    ends_x = 0.5 * (top_x + bot_x)
    span = abs(ends_x - mid_x)
    if span < 0.40:
        return None
    frac_q = 0.5 * (abs(q1 - mid_x) + abs(q3 - mid_x)) / max(0.01, span)
    if frac_q < 0.43:
        return None
    return "⟨" if ends_x > mid_x else "⟩"


def _recognize_small_math_crop_fallback(
    raw_txt: str,
    raw_sc: float,
    mask_crop: np.ndarray,
    clf: MathSymbolClassifier,
    prefer_digits: bool = True,
) -> str:
    """Rydder/redder små brøktall og indekser (f.eks. '1', '3', '5', '15', 'x', '7') med multi-font mal-reserve."""
    txt = unicodedata.normalize("NFKC", str(raw_txt or "")).strip()
    txt = txt.replace("＋", "+").replace("－", "-").replace("＝", "=").replace("，", ",")
    if prefer_digits and txt in ("I", "l", "|", "i", "!"):
        txt = "1"
    elif prefer_digits and txt in ("O", "o"):
        txt = "0"

    # Hvis prefer_digits=True og recognizer allerede ga et rent siffer med grei tillit (>= 0.30), stol på det!
    if prefer_digits and txt and txt.isdigit() and raw_sc >= 0.30:
        return txt

    # Krev ekstra mal-verifisering hvis en forventet tall-teller/nevner ble lest som en enslig forvekselbar bokstav (f.eks. 't' for serif-'1'!)
    ambig_single_letter = prefer_digits and len(txt) == 1 and txt in ("t", "f", "r", "J", "j", "S", "s", "Z", "z", "B", "g", "q") and raw_sc < 0.85
    if txt and raw_sc >= 0.45 and not ambig_single_letter and re.match(r"^[A-Za-z0-9\+\-−\.\(\)]+$", txt):
        return txt

    if cv2 is None or mask_crop is None or mask_crop.size == 0 or not clf.ready:
        return txt

    num_l, _, stats, _ = cv2.connectedComponentsWithStats((mask_crop > 0).astype(np.uint8) * 255, connectivity=8)
    ccs = []
    for i in range(1, num_l):
        lx, ly, lw, lh, area = [int(stats[i, k]) for k in range(5)]
        if area >= 4:
            ccs.append((lx, ly, lx + lw, ly + lh))
    ccs.sort(key=lambda c: c[0])
    if not ccs or len(ccs) > 6:
        return txt

    digit_set = set("0123456789")
    alnum_set = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-")
    out_chars = []
    for (x0, y0, x1, y1) in ccs:
        sub = mask_crop[y0:y1, x0:x1]
        if prefer_digits:
            d_res = clf.classify_ascii_char(sub, allowed_chars=digit_set, min_score=0.56)
            a_res = clf.classify_ascii_char(sub, allowed_chars=alnum_set, min_score=0.56)
            if d_res and (not a_res or d_res[1] >= a_res[1] - 0.14 or (len(ccs) == 1 and d_res[0] == txt)):
                out_chars.append(d_res[0])
            elif a_res:
                out_chars.append(a_res[0])
        else:
            a_res = clf.classify_ascii_char(sub, allowed_chars=alnum_set, min_score=0.56)
            if a_res:
                out_chars.append(a_res[0])

    fb = "".join(out_chars)
    if fb and (ambig_single_letter or not txt or raw_sc < 0.45 or not re.match(r"^[A-Za-z0-9\+\-−\.\(\)]+$", txt)):
        return fb
    return txt


_MATH_UNICODE_TO_LATEX: Dict[str, str] = {
    "∇": r"\nabla",
    "∂": r"\partial",
    "×": r"\times",
    "·": r"\cdot",
    "Δ": r"\Delta",
    "∞": r"\infty",
    "±": r"\pm",
    "∓": r"\mp",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "≈": r"\approx",
    "≡": r"\equiv",
    "∈": r"\in",
    "∉": r"\notin",
    "⊂": r"\subset",
    "⊆": r"\subseteq",
    "⊃": r"\supset",
    "⊇": r"\supseteq",
    "→": r"\to",
    "⇒": r"\Rightarrow",
    "⇔": r"\Leftrightarrow",
    "∀": r"\forall",
    "∃": r"\exists",
    "ℝ": r"\mathbb{R}",
    "ℤ": r"\mathbb{Z}",
    "ℕ": r"\mathbb{N}",
    "ℚ": r"\mathbb{Q}",
    "ℂ": r"\mathbb{C}",
    "‖": r"\|",
    "⊥": r"\perp",
    "∥": r"\parallel",
    "∝": r"\propto",
    "∅": r"\emptyset",
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ϵ": r"\epsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "ϑ": r"\vartheta",
    "ι": r"\iota",
    "κ": r"\kappa",
    "ϰ": r"\varkappa",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ν": r"\nu",
    "ξ": r"\xi",
    "π": r"\pi",
    "ϖ": r"\varpi",
    "ρ": r"\rho",
    "ϱ": r"\varrho",
    "σ": r"\sigma",
    "ς": r"\varsigma",
    "τ": r"\tau",
    "υ": r"\upsilon",
    "φ": r"\varphi",
    "ϕ": r"\phi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
    "Γ": r"\Gamma",
    "Δ": r"\Delta",
    "Θ": r"\Theta",
    "Λ": r"\Lambda",
    "Ξ": r"\Xi",
    "Π": r"\Pi",
    "Σ": r"\Sigma",
    "Υ": r"\Upsilon",
    "Φ": r"\Phi",
    "Ψ": r"\Psi",
    "Ω": r"\Omega",
}


def _math_sym_to_latex(sym: str) -> str:
    return _MATH_UNICODE_TO_LATEX.get(sym, sym)


def _is_plus_sign_crop(bin_crop: np.ndarray) -> bool:
    """Returnerer True hvis binærutklippet er et rent '+'-tegn (horisontal + vertikal midtstang)."""
    if bin_crop is None or bin_crop.size == 0:
        return False
    fg = bin_crop > 0
    h, w = fg.shape[:2]
    if h < 7 or w < 7:
        return False
    ar = float(w) / max(1.0, float(h))
    if not (0.72 <= ar <= 1.38):
        return False
    fill = float(fg.mean())
    if not (0.14 <= fill <= 0.52):
        return False
    holes, ncc = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    if holes != 0 or ncc != 1:
        return False
    r0, r1 = int(h * 0.35), max(int(h * 0.35) + 1, int(h * 0.65))
    c0, c1 = int(w * 0.35), max(int(w * 0.35) + 1, int(w * 0.65))
    mid_row_cov = float(fg[r0:r1, :].any(axis=0).mean())
    mid_col_cov = float(fg[:, c0:c1].any(axis=1).mean())
    if mid_row_cov < 0.85 or mid_col_cov < 0.85:
        return False
    # Alle 4 hjørner må være nesten tomme (skiller '+' fra '×', 'H', '0', 't')
    qh, qw = max(1, int(h * 0.30)), max(1, int(w * 0.30))
    corners = (
        float(fg[:qh, :qw].mean()),
        float(fg[:qh, -qw:].mean()),
        float(fg[-qh:, :qw].mean()),
        float(fg[-qh:, -qw:].mean()),
    )
    return max(corners) <= 0.14


def _classify_overhead_accent(
    accent_crop: np.ndarray,
    base_w: int,
    base_h: int,
) -> Optional[str]:
    """
    Klassifiserer vektor-/enhetsvektor-aksent rett over en matematisk variabel:
      - 'vec': høyrepil (\\vec{F}, \\vec{r}, \\vec{S}, \\vec{n})
      - 'hat': enhetsvektor-hatt (\\hat{i}, \\hat{j}, \\hat{k}, \\hat{n})
      - 'bar': flat overstrek (\\bar{x})
    Avviser alltid vanlig prikk over 'i'/'j' og norske boller ('å').
    """
    if accent_crop is None or accent_crop.size == 0:
        return None
    fg = accent_crop > 0
    h, w = fg.shape[:2]
    if w < 5 or h < 2:
        return None
    ar = float(w) / max(1.0, float(h))
    fill = float(fg.mean())
    holes, _ = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    # Avvis ring (bolle i 'å') og rund prikk over 'i'/'j'
    if holes >= 1:
        return None
    if ar < 1.32 and fill >= 0.42:
        return None
    if h > max(8, int(base_h * 0.74)):
        return None
    if w < max(5, int(base_w * 0.38)):
        return None

    # 1. Høyrepil `\vec`: bredere enn høy, venstre side er tynn horisontal strek mens høyre tredjedel har pilhode
    if ar >= 1.50 and w >= max(7, int(base_w * 0.48)):
        l_end = max(1, int(round(w * 0.38)))
        r_start = min(w - 1, int(round(w * 0.62)))
        left_fg = fg[:, :l_end]
        right_fg = fg[:, r_start:]
        lys, _ = np.where(left_fg)
        rys, _ = np.where(right_fg)
        if len(lys) > 0 and len(rys) > 0:
            left_h = int(lys.max() - lys.min() + 1)
            right_h = int(rys.max() - rys.min() + 1)
            left_mass = float(left_fg.mean())
            right_mass = float(right_fg.mean())
            if (right_h >= left_h + 2 and right_h >= int(h * 0.72)) or (
                right_h > left_h and right_mass >= left_mass * 1.18
            ):
                return "vec"

    # 2. Enhetsvektor-hatt `\hat`: omvendt V (smal topp i midten, bred bunn med tomt midtparti nede)
    if 1.15 <= ar <= 3.6 and 0.16 <= fill <= 0.68 and h >= 3:
        t_end = max(1, int(round(h * 0.45)))
        b_start = min(h - 1, int(round(h * 0.55)))
        _, txs = np.where(fg[:t_end, :])
        _, bxs = np.where(fg[b_start:, :])
        if len(txs) > 0 and len(bxs) > 0:
            top_cx = float(txs.mean()) / max(1.0, float(w - 1))
            top_span = float(txs.max() - txs.min() + 1) / max(1.0, float(w))
            bot_span = float(bxs.max() - bxs.min() + 1) / max(1.0, float(w))
            bot_mid_fill = float(fg[b_start:, int(w * 0.34):max(int(w * 0.34) + 1, int(w * 0.66))].mean())
            if 0.32 <= top_cx <= 0.68 and top_span <= 0.62 and bot_span >= 0.72 and bot_mid_fill <= 0.25:
                return "hat"

    # 3. Overstrek `\bar`: solid flat horisontal strek bred nok over basen
    if ar >= 2.6 and fill >= 0.72 and w >= max(8, int(base_w * 0.58)) and h <= max(4, int(base_h * 0.24)):
        return "bar"

    return None


def _is_centered_cdot_cc(
    c: dict,
    eq_cy: float,
    eq_bot: float,
    ref_h_prep: float,
) -> bool:
    """
    Oppdager midtstilt prikkprodukt `·` (`\\cdot`) — tydelig hevet over grunnlinjen
    slik at vanlig punktum `.` eller komma `,` på grunnlinjen ALDRI mistolkes som `\\cdot`!
    """
    w = float(c["w"])
    h = float(c["h"])
    if w < 2.0 or h < 2.0:
        return False
    # En prikk `·` er liten og kompakt (<= 32 % av linjehøyde, høy fyll >= 0.54) — aldri en hel liten bokstav som `z`!
    if w > ref_h_prep * 0.32 or h > ref_h_prep * 0.32:
        return False
    ar = w / max(1.0, h)
    if not (0.55 <= ar <= 1.85):
        return False
    if float(c.get("fill", 0.0)) < 0.52:
        return False
    if abs(float(c["cy"]) - eq_cy) > ref_h_prep * 0.50:
        return False
    if float(c["y1"]) > eq_bot - ref_h_prep * 0.12:
        return False
    return True


def _recognize_math_expression_ccs(
    ccs: List[dict],
    gray: np.ndarray,
    mask: np.ndarray,
    engine,
    clf: MathSymbolClassifier,
    ref_h_prep: float,
    prefer_digits: bool = False,
    is_domain_only: bool = False,
) -> str:
    """
    Gjenkjenner korte sammensatte matteuttrykk for integral-grenser og brøktellere/-nevnere:
    f.eks. `\\partial S`, `\\partial E`, `\\partial \\Omega`, `\\partial f`, `\\partial^2 f`,
    `\\partial x^2`, `1-x-y`, `2\\pi`, `-\\infty`, `\\vec{r}`, `0`, `1`, `y`.
    """
    if not ccs or cv2 is None:
        return ""

    ordered = sorted(ccs, key=lambda c: c["x0"])
    # Grupper vertikalt overlappende CCs (f.eks. `i`/`j` med prikk, `=` med 2 streker, `\vec{r}` med pil over)
    clusters: List[List[dict]] = []
    for c in ordered:
        attached = False
        for cl in reversed(clusters):
            cl_x0 = min(x["x0"] for x in cl)
            cl_x1 = max(x["x1"] for x in cl)
            ov_x = min(c["x1"], cl_x1) - max(c["x0"], cl_x0)
            min_w = max(1, min(c["w"], cl_x1 - cl_x0))
            if ov_x >= min_w * 0.42 and (max(c["x1"], cl_x1) - min(c["x0"], cl_x0)) <= max(ref_h_prep * 1.6, 22):
                cl.append(c)
                attached = True
                break
            if c["x0"] - cl_x1 > max(ref_h_prep * 0.5, 10):
                break
        if not attached:
            clusters.append([c])

    if not clusters:
        return ""

    # Beregn lokal grunnlinje for eksponent-deteksjon (f.eks. `\partial^2 f`, `x^2`)
    cl_boxes = []
    for cl in clusters:
        x0 = min(x["x0"] for x in cl)
        y0 = min(x["y0"] for x in cl)
        x1 = max(x["x1"] for x in cl)
        y1 = max(x["y1"] for x in cl)
        cl_boxes.append({"ccs": cl, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": x1 - x0, "h": y1 - y0, "cy": 0.5 * (y0 + y1)})

    tall_hs = [b["h"] for b in cl_boxes if b["h"] >= max(6, int(ref_h_prep * 0.30))]
    loc_h = float(_median(tall_hs)) if tall_hs else max(8.0, ref_h_prep * 0.70)
    # Bruk nedre kvartil av høye tegn til grunnlinje slik at tegn med underheng (`y`, `g`, `p`, `q`) ikke drar grunnlinjen ned!
    base_bots = [float(b["y1"]) for b in cl_boxes if b["h"] >= loc_h * 0.65]
    loc_bot = float(np.percentile(base_bots, 35)) if base_bots else float(max(b["y1"] for b in cl_boxes))

    # Kjerne-mattesymboler som er vanlige i grenser og partielle deriverte
    expr_math_syms = {
        "∂", "∇", "∞", "π", "θ", "φ", "ϕ", "ρ", "Ω", "Σ", "Δ", "Γ", "Φ", "Ψ", "Λ",
        "α", "β", "γ", "δ", "ε", "η", "λ", "μ", "ν", "ξ", "σ", "τ", "χ", "ψ", "ω",
        "×", "±", "∓", "≤", "≥", "≠", "≈", "∈", "ℝ", "ℤ", "ℕ", "ℂ", "→",
    }

    def _rec_single_cluster(cb: dict, allow_digits_bias: bool) -> str:
        x0, y0, x1, y1 = cb["x0"], cb["y0"], cb["x1"], cb["y1"]
        w, h = cb["w"], cb["h"]
        sub_m = mask[y0:y1, x0:x1]
        if sub_m.size == 0:
            return ""

        # 1. Minus, pluss, likhetstegn, parenteser
        if len(cb["ccs"]) == 1 and h <= max(6, int(loc_h * 0.32)) and (float(w) / max(1.0, float(h))) >= 1.9 and float((sub_m > 0).mean()) >= 0.55:
            return "-"
        if _is_plus_sign_crop(sub_m):
            return "+"
        if len(cb["ccs"]) == 2 and _is_equals_sign_crop(sub_m):
            return "="
        if len(cb["ccs"]) == 1 and h >= max(10, int(loc_h * 0.85)) and w <= h * 0.48:
            d_ch = _classify_delimiter_crop(sub_m)
            if d_ch in ("(", ")", "[", "]"):
                return d_ch

        # 2. Overliggende vektor-aksent (`\vec`, `\hat`, `\bar`)
        if len(cb["ccs"]) == 2:
            top_c, bot_c = sorted(cb["ccs"], key=lambda x: x["y0"])
            if top_c["y1"] <= bot_c["y0"] + 3 and top_c["h"] <= bot_c["h"] * 0.55:
                acc_crop = mask[top_c["y0"]:top_c["y1"], top_c["x0"]:top_c["x1"]]
                acc = _classify_overhead_accent(acc_crop, bot_c["w"], bot_c["h"])
                if acc is not None:
                    base_cb = {
                        "ccs": [bot_c],
                        "x0": bot_c["x0"],
                        "y0": bot_c["y0"],
                        "x1": bot_c["x1"],
                        "y1": bot_c["y1"],
                        "w": bot_c["w"],
                        "h": bot_c["h"],
                        "cy": bot_c["cy"],
                    }
                    b_str = _rec_single_cluster(base_cb, allow_digits_bias=False)
                    if b_str:
                        if acc == "hat" and b_str in ("l", "1", "|", "I"):
                            b_str = "i"
                        return f"\\{acc}{{{b_str}}}"

        # 3. Mattesymbol-klassifisering (`∂`, `∇`, `∞`, greske bokstaver ...)
        m_res = clf.classify(
            sub_m,
            allowed_symbols=expr_math_syms,
            min_score=0.67,
            min_margin=0.045,
            in_math_context=True,
        )
        if m_res is not None:
            return _math_sym_to_latex(m_res[0])

        # 4. RapidOCR + multi-font fallback (kjør RapidOCR FØR kursiv-x-sjekk slik at ekte 'z' aldri overstyres til 'x'!)
        crop = _prep_crop_for_rapid_recognizer(gray, x0, y0, x1, y1)
        try:
            rec, _ = engine.text_recognizer([crop])
            rt, rs = rec[0] if rec else ("", 0.0)
        except Exception:
            rt, rs = "", 0.0
        rt_s = unicodedata.normalize("NFKC", str(rt or "")).strip()
        rt_s = rt_s.replace("＋", "+").replace("－", "-").replace("＝", "=").replace("，", ",")
        rs_f = float(rs or 0.0)

        # 4b. Sjekk berørende `∂x`/`∂y`/`∂z`/`∂f`/`∂P`/`∂Q` (f.eks. når liten `∂` berører `y` og leses som `'ay'`/`'6y'`/`'oy'`)!
        if (
            len(cb["ccs"]) == 1
            and w >= max(14, int(h * 0.90))
            and (
                (len(rt_s) == 2 and rt_s[0] in ("a", "o", "0", "6", "d", "a", "8", "e") and rt_s[1].isalpha())
                or (rs_f < 0.65 and w >= int(h * 1.05))
            )
        ):
            col_sum = (sub_m > 0).sum(axis=0)
            v_lo = max(3, int(round(w * 0.34)))
            v_hi = min(w - 4, int(round(w * 0.64)))
            if v_hi > v_lo:
                v_min_idx = v_lo + int(np.argmin(col_sum[v_lo:v_hi]))
                for split_x in (v_min_idx, min(w - 3, v_min_idx + 1)):
                    if split_x < 4 or split_x >= w - 3:
                        continue
                    left_p = sub_m[:, :split_x]
                    right_p = sub_m[:, split_x:]
                    lys, lxs = np.where(left_p > 0)
                    rys, rxs = np.where(right_p > 0)
                    if len(lxs) >= 10 and len(rxs) >= 8:
                        l_crop = left_p[int(lys.min()):int(lys.max()) + 1, int(lxs.min()):int(lxs.max()) + 1]
                        p_res = clf.classify(l_crop, allowed_symbols={"∂"}, min_score=0.65, min_margin=0.035, in_math_context=True)
                        if p_res is not None:
                            rx0_loc = x0 + split_x + int(rxs.min())
                            ry0_loc = y0 + int(rys.min())
                            rx1_loc = x0 + split_x + int(rxs.max()) + 1
                            ry1_loc = y0 + int(rys.max()) + 1
                            rcrop = _prep_crop_for_rapid_recognizer(gray, rx0_loc, ry0_loc, rx1_loc, ry1_loc)
                            try:
                                rrec, _ = engine.text_recognizer([rcrop])
                                rrt, rrs = rrec[0] if rrec else ("", 0.0)
                            except Exception:
                                rrt, rrs = "", 0.0
                            rrt_s = unicodedata.normalize("NFKC", str(rrt or "")).strip(".,;:'\"`")
                            if not rrt_s or float(rrs or 0.0) < 0.25:
                                rrt_s = _recognize_small_math_crop_fallback(
                                    rrt_s, float(rrs or 0.0), right_p[int(rys.min()):int(rys.max()) + 1, int(rxs.min()):int(rxs.max()) + 1], clf, prefer_digits=False
                                ).strip(".,;:'\"`")
                            if not rrt_s and len(rt_s) == 2 and rt_s[1].isalpha():
                                rrt_s = rt_s[1]
                            if rrt_s:
                                return f"\\partial {rrt_s}"

        if len(rt_s) == 1 and rt_s in "xyztfghuvwPQREDSCVabnmkij" and rs_f >= 0.20:
            if not is_domain_only and rt_s in ("c", "C") and _is_italic_math_x_crop(sub_m):
                return "x"
            return rt_s
        if not is_domain_only and len(cb["ccs"]) == 1 and (not rt_s or rt_s in ("c", "C", "x", "X") or rs_f < 0.40) and _is_italic_math_x_crop(sub_m):
            xz_chk = clf.classify_ascii_char(sub_m, allowed_chars={"x", "z", "Z"}, min_score=0.65)
            if xz_chk is None or xz_chk[0] == "x":
                return "x"
        out = _recognize_small_math_crop_fallback(rt_s, rs_f, sub_m, clf, prefer_digits=allow_digits_bias).strip(".,;:'\"`")
        if not is_domain_only and out in ("c", "C") and _is_italic_math_x_crop(sub_m):
            return "x"
        return out

    tokens: List[str] = []
    idx = 0
    while idx < len(cl_boxes):
        cb = cl_boxes[idx]
        # Et vanlig horisontalt minustegn (`-`) inni f.eks. `1-x-y` skal ALDRI bli tolket som eksponent!
        cb_is_minus = (
            len(cb["ccs"]) == 1
            and cb["h"] <= max(6, int(loc_h * 0.34))
            and (float(cb["w"]) / max(1.0, float(cb["h"]))) >= 1.8
            and float((mask[cb["y0"]:cb["y1"], cb["x0"]:cb["x1"]] > 0).mean()) >= 0.52
        )
        # Sjekk hevet eksponent inni uttrykket (f.eks. `\partial^2 f`, `x^2`, `r^2`)
        is_sup = (
            not cb_is_minus
            and bool(tokens)
            and tokens[-1] not in ("-", "+", "=", "(", ",")
            and cb["h"] <= loc_h * 0.78
            and float(cb["y1"]) <= loc_bot - loc_h * 0.24
            and float(cb["cy"]) <= (loc_bot - loc_h * 0.50)
        )
        if is_sup:
            sup_parts = []
            while idx < len(cl_boxes):
                scb = cl_boxes[idx]
                if scb["h"] <= loc_h * 0.80 and float(scb["y1"]) <= loc_bot - loc_h * 0.22:
                    st = _rec_single_cluster(scb, allow_digits_bias=True)
                    if st:
                        sup_parts.append(st)
                    idx += 1
                else:
                    break
            sup_str = "".join(sup_parts)
            if sup_str:
                sup_fmt = sup_str if len(sup_str) == 1 else f"{{{sup_str}}}"
                tokens[-1] = f"{tokens[-1]}^{sup_fmt}"
            continue

        # Sjekk om det er komma inni f.eks. `\partial(x,y)`
        if len(cb["ccs"]) == 1 and cb["h"] <= loc_h * 0.42 and cb["w"] <= loc_h * 0.35 and float(cb["y1"]) >= loc_bot - loc_h * 0.15:
            tokens.append("," if cb["h"] >= cb["w"] * 1.05 else ".")
            idx += 1
            continue

        tok = _rec_single_cluster(cb, allow_digits_bias=(prefer_digits and len(cl_boxes) == 1))
        if tok:
            tokens.append(tok)
        idx += 1

    # Sett sammen med riktig mellomrom etter LaTeX-kommandoer (f.eks. `\partial x`, `\partial S`, `\partial^2 f`)
    out = ""
    for tok in tokens:
        if not out:
            out = tok
        elif out.endswith("\\") or (re.search(r"\\[A-Za-z]+$", out) and re.match(r"^[A-Za-z]", tok)):
            out += " " + tok
        elif re.search(r"\\partial\^\S+$", out) and re.match(r"^[A-Za-z\\]", tok):
            out += " " + tok
        else:
            out += tok
    return out.strip()


def _recognize_fraction_part_with_math(
    raw_txt: str,
    raw_sc: float,
    m_crop: np.ndarray,
    gray: np.ndarray,
    clf: MathSymbolClassifier,
    engine,
    bx0: int,
    by0: int,
    rect: Tuple[int, int, int, int],
) -> str:
    """
    Gjenkjenner teller/nevner i en inline eller display brøk — støtter både rene tall (`1/3`, `2/15`)
    og flerdimensjonale partielle deriverte (`\\partial f`, `\\partial^2 f`, `\\partial x^2`, `\\partial Q`)!
    """
    txt = unicodedata.normalize("NFKC", str(raw_txt or "")).strip()
    txt = txt.replace("＋", "+").replace("－", "-").replace("＝", "=").replace("，", ",")
    if txt and txt.isdigit() and raw_sc >= 0.40:
        return txt

    if cv2 is not None and m_crop is not None and m_crop.size > 0 and clf.ready:
        fg = (m_crop > 0).astype(np.uint8) * 255
        nl, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        rx0, ry0, rx1, ry1 = rect
        sub_ccs = []
        for i in range(1, nl):
            lx, ly, lw, lh, area = [int(st[i, k]) for k in range(5)]
            if area < 4:
                continue
            sub_ccs.append(
                {
                    "x0": bx0 + rx0 + lx,
                    "y0": by0 + ry0 + ly,
                    "x1": bx0 + rx0 + lx + lw,
                    "y1": by0 + ry0 + ly + lh,
                    "w": lw,
                    "h": lh,
                    "cx": bx0 + rx0 + lx + 0.5 * lw,
                    "cy": by0 + ry0 + ly + 0.5 * lh,
                    "area": area,
                    "fill": float(area) / max(1.0, float(lw * lh)),
                }
            )
        if sub_ccs:
            part_h = float(max(c["y1"] for c in sub_ccs) - min(c["y0"] for c in sub_ccs))
            has_math_sym = False
            has_sup = False
            max_y1 = max(c["y1"] for c in sub_ccs)
            for c in sub_ccs:
                cm = fg[c["y0"] - (by0 + ry0):c["y1"] - (by0 + ry0), c["x0"] - (bx0 + rx0):c["x1"] - (bx0 + rx0)]
                res = clf.classify(
                    cm,
                    allowed_symbols={"∂", "∇", "∞", "π", "θ", "φ", "ϕ", "ρ", "Ω", "Δ", "α", "β", "γ", "λ", "μ", "σ", "ω"},
                    min_score=0.72,
                    min_margin=0.042,
                    in_math_context=True,
                )
                if res is not None:
                    has_math_sym = True
                if len(sub_ccs) >= 2 and c["h"] <= part_h * 0.68 and c["y1"] <= max_y1 - part_h * 0.24:
                    has_sup = True
            if has_math_sym or has_sup or len(sub_ccs) >= 2 and (not txt or raw_sc < 0.72):
                # Lag midlertidig full-bilde maske-referanse via `gray` eller bruk lokal slice
                full_mask_h, full_mask_w = gray.shape[:2]
                local_mask = np.zeros((full_mask_h, full_mask_w), dtype=np.uint8)
                local_mask[by0 + ry0:by0 + ry1, bx0 + rx0:bx0 + rx1] = fg
                expr = _recognize_math_expression_ccs(
                    sub_ccs,
                    gray,
                    local_mask,
                    engine,
                    clf,
                    max(10.0, part_h),
                    prefer_digits=(len(sub_ccs) == 1 and not has_math_sym),
                )
                if expr:
                    return expr

    return _recognize_small_math_crop_fallback(raw_txt, raw_sc, m_crop, clf, prefer_digits=True)


def _detect_inline_fractions_in_boxes(
    engine,
    gray: np.ndarray,
    mask: np.ndarray,
    boxes: List[dict],
    clf: MathSymbolClassifier,
    scale: float,
    border_px: float,
    ref_h_prep: float,
) -> int:
    """
    Oppdager små inline stablede brøker (f.eks. `(1/3, 1/5, 1/5, 2/15, 2/15)` inne i en
    vanlig tekstlinje!) direkte fra pikselkomponentene inni DBNet-linjebokser.
    Splitter linjen rent ved brøkene/parentesene, gjenkjenner teller, nevner og omgivende
    prosa i én batch, og setter sammen leselig inline-LaTeX (`$(\\frac{1}{3}, \\frac{1}{5}, ...)$`).
    """
    if cv2 is None or engine is None or not hasattr(engine, "text_recognizer"):
        return 0

    H, W = mask.shape[:2]
    replacements: List[Tuple[int, List[dict]]] = []
    # pending_rec: (rep_idx, item_type, item_idx, crop_bgr, mask_crop, prefer_digits)
    pending_rec = []
    # per replacement: list of tokens in left-to-right order
    rep_tokens_list = []
    total_fracs = 0

    for bi, b in enumerate(boxes):
        bx0 = max(0, int(math.floor(b["left"] * scale + border_px)) - 1)
        by0 = max(0, int(math.floor(b["top"] * scale + border_px)) - 1)
        bx1 = min(W, int(math.ceil(b["right"] * scale + border_px)) + 1)
        by1 = min(H, int(math.ceil(b["bottom"] * scale + border_px)) + 1)
        bw = bx1 - bx0
        bh = by1 - by0
        if bw < 16 or bh < max(18, int(round(ref_h_prep * 0.85))) or bh > 220:
            continue

        line_mask = mask[by0:by1, bx0:bx1]
        num_l, labels_l, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
        if num_l <= 3 or num_l > 360:
            continue

        ccs = []
        edge_sliver_h = max(6, int(round(bh * 0.16)))
        for i in range(1, num_l):
            lx = int(stats[i, cv2.CC_STAT_LEFT])
            ly = int(stats[i, cv2.CC_STAT_TOP])
            lw = int(stats[i, cv2.CC_STAT_WIDTH])
            lh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < max(3, int(3 * scale)):
                continue
            # Utelukk tynne avklippede fliser fra nabolinjene over/under som berører topp-/bunnkanten
            if (ly <= 1 or (ly + lh) >= (bh - 1)) and lh <= edge_sliver_h:
                continue
            ccs.append(
                {
                    "id": len(ccs),
                    "label": i,
                    "x0": lx,
                    "y0": ly,
                    "x1": lx + lw,
                    "y1": ly + lh,
                    "w": lw,
                    "h": lh,
                    "cx": lx + 0.5 * lw,
                    "cy": ly + 0.5 * lh,
                    "area": area,
                    "fill": float(area) / max(1.0, float(lw * lh)),
                }
            )
        if len(ccs) < 3:
            continue

        # 1. Finn solide horisontale brøkstreker med ekte teller rett over og nevner rett under
        used_cc_ids = set()
        frac_items = []
        bar_max_h = max(6, int(round(ref_h_prep * 0.25)))
        bar_min_w = max(9, int(round(ref_h_prep * 0.30)))

        # Sorter fra bredest til smalest strek
        bar_cands = [
            c for c in ccs
            if c["h"] <= bar_max_h
            and c["w"] >= bar_min_w
            and (float(c["w"]) / max(1.0, float(c["h"]))) >= 2.2
            and c["fill"] >= 0.70
            and (bh * 0.22) <= c["cy"] <= (bh * 0.78)
        ]
        bar_cands.sort(key=lambda c: -c["w"])

        for bar in bar_cands:
            if bar["id"] in used_cc_ids:
                continue
            num_ccs = []
            den_ccs = []
            x_tol = max(3.0, bar["h"] * 0.8)
            y_gap_max = max(8.0, bar["h"] * 3.5)

            for c in ccs:
                if c["id"] == bar["id"] or c["id"] in used_cc_ids:
                    continue
                ov_x = min(c["x1"], bar["x1"] + x_tol) - max(c["x0"], bar["x0"] - x_tol)
                if ov_x < c["w"] * 0.55:
                    continue
                if c["x0"] < bar["x0"] - max(5.0, bar["w"] * 0.25) or c["x1"] > bar["x1"] + max(5.0, bar["w"] * 0.25):
                    continue
                if c["y1"] <= bar["y0"] + 2 and (bar["y0"] - c["y1"]) <= y_gap_max:
                    num_ccs.append(c)
                elif c["y0"] >= bar["y1"] - 2 and (c["y0"] - bar["y1"]) <= y_gap_max:
                    den_ccs.append(c)

            if not num_ccs or not den_ccs:
                continue

            nx0 = min(c["x0"] for c in num_ccs)
            ny0 = min(c["y0"] for c in num_ccs)
            nx1 = max(c["x1"] for c in num_ccs)
            ny1 = max(c["y1"] for c in num_ccs)
            dx0 = min(c["x0"] for c in den_ccs)
            dy0 = min(c["y0"] for c in den_ccs)
            dx1 = max(c["x1"] for c in den_ccs)
            dy1 = max(c["y1"] for c in den_ccs)

            num_h = ny1 - ny0
            den_h = dy1 - dy0
            min_glyph_h = max(7, int(round(bar["h"] * 2.0)))
            if num_h < min_glyph_h or den_h < min_glyph_h:
                continue
            if (dy1 - ny0) < max(20, int(round(ref_h_prep * 0.82))):
                continue
            # Avvis `=` / `≡` / flate streker som teller/nevner
            if len(num_ccs) == 1 and (float(num_h) / max(1.0, float(nx1 - nx0))) < 0.35:
                continue
            if len(den_ccs) == 1 and (float(den_h) / max(1.0, float(dx1 - dx0))) < 0.35:
                continue

            fx0 = min(bar["x0"], nx0, dx0)
            fy0 = min(bar["y0"], ny0)
            fx1 = max(bar["x1"], nx1, dx1)
            fy1 = max(bar["y1"], dy1)

            used_cc_ids.add(bar["id"])
            for c in num_ccs:
                used_cc_ids.add(c["id"])
            for c in den_ccs:
                used_cc_ids.add(c["id"])

            frac_items.append(
                {
                    "kind": "frac",
                    "x0": fx0,
                    "y0": fy0,
                    "x1": fx1,
                    "y1": fy1,
                    "bar_cy": bar["cy"],
                    "num_rect": (nx0, ny0, nx1, ny1),
                    "den_rect": (dx0, dy0, dx1, dy1),
                    "num_txt": "",
                    "den_txt": "",
                }
            )

        if not frac_items:
            continue

        total_fracs += len(frac_items)
        frac_items.sort(key=lambda f: f["x0"])
        avg_bar_cy = _median([f["bar_cy"] for f in frac_items])

        # 2. Klassifiser parenteser `(`, `)`, `[`, `]` og tegnsetting (`,`, `.`, `;`) rett ved brøkene
        locked_tokens = list(frac_items)
        frac_min_x = min(f["x0"] for f in frac_items)
        frac_max_x = max(f["x1"] for f in frac_items)
        near_pad = max(14.0 * scale, ref_h_prep * 1.15)

        for c in ccs:
            if c["id"] in used_cc_ids:
                continue
            # Sjekk kun CCs som ligger i eller rett ved brøkområdet
            in_frac_zone = (frac_min_x - near_pad) <= c["cx"] <= (frac_max_x + near_pad)
            if not in_frac_zone:
                continue

            # Parentes / klamme rundt brøk(er)
            if c["h"] >= max(16, int(round(bh * 0.42))) and c["w"] <= c["h"] * 0.50:
                sub_c = (labels_l[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255
                delim = _classify_delimiter_crop(sub_c)
                if delim in ("(", ")", "[", "]", "{", "}"):
                    used_cc_ids.add(c["id"])
                    locked_tokens.append(
                        {
                            "kind": "delim",
                            "text": delim,
                            "x0": c["x0"],
                            "y0": c["y0"],
                            "x1": c["x1"],
                            "y1": c["y1"],
                        }
                    )
                    continue

        # Oppdater brøksone etter funne omsluttende parenteser
        zone_min_x = min(t["x0"] for t in locked_tokens)
        zone_max_x = max(t["x1"] for t in locked_tokens)

        for c in ccs:
            if c["id"] in used_cc_ids:
                continue
            # Komma, `+` eller `-` inni brøklisten eller punktum/komma rett etter avsluttende parentes/brøk
            if zone_min_x <= c["cx"] <= zone_max_x:
                sub_op = (labels_l[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255
                if _is_plus_sign_crop(sub_op) and abs(c["cy"] - avg_bar_cy) <= ref_h_prep * 0.45:
                    used_cc_ids.add(c["id"])
                    locked_tokens.append(
                        {
                            "kind": "op",
                            "text": " + ",
                            "x0": c["x0"],
                            "y0": c["y0"],
                            "x1": c["x1"],
                            "y1": c["y1"],
                        }
                    )
                    continue
                if (
                    c["h"] <= max(6, int(round(ref_h_prep * 0.24)))
                    and c["w"] >= max(6, int(round(ref_h_prep * 0.24)))
                    and (float(c["w"]) / max(1.0, float(c["h"]))) >= 2.0
                    and c["fill"] >= 0.60
                    and abs(c["cy"] - avg_bar_cy) <= ref_h_prep * 0.35
                ):
                    used_cc_ids.add(c["id"])
                    locked_tokens.append(
                        {
                            "kind": "op",
                            "text": " - ",
                            "x0": c["x0"],
                            "y0": c["y0"],
                            "x1": c["x1"],
                            "y1": c["y1"],
                        }
                    )
                    continue
                if c["h"] <= bh * 0.45 and c["w"] <= bh * 0.35 and c["cy"] >= avg_bar_cy - 2.0:
                    used_cc_ids.add(c["id"])
                    locked_tokens.append(
                        {
                            "kind": "punct",
                            "text": "," if (c["h"] >= c["w"] * 1.10 or c["y1"] > avg_bar_cy + ref_h_prep * 0.16) else ".",
                            "x0": c["x0"],
                            "y0": c["y0"],
                            "x1": c["x1"],
                            "y1": c["y1"],
                        }
                    )
                    continue
            elif 0.0 <= (c["x0"] - zone_max_x) <= max(10.0 * scale, ref_h_prep * 0.65):
                if c["h"] <= bh * 0.30 and c["w"] <= bh * 0.28 and c["cy"] >= avg_bar_cy and c["fill"] >= 0.55:
                    used_cc_ids.add(c["id"])
                    locked_tokens.append(
                        {
                            "kind": "trail_punct",
                            "text": "," if c["h"] >= c["w"] * 1.25 else ".",
                            "x0": c["x0"],
                            "y0": c["y0"],
                            "x1": c["x1"],
                            "y1": c["y1"],
                        }
                    )
                    continue

        locked_tokens.sort(key=lambda t: t["x0"])

        # 3. Samle gjenværende prosa-spenn (utenfor låste brøker/parenteser/komma) mellom de låste tokenene
        rem_ccs = [c for c in ccs if c["id"] not in used_cc_ids]
        rem_ccs.sort(key=lambda c: c["x0"])

        all_tokens = []
        r_idx = 0
        for tok in locked_tokens:
            span = []
            while r_idx < len(rem_ccs) and rem_ccs[r_idx]["cx"] < tok["x0"]:
                span.append(rem_ccs[r_idx])
                r_idx += 1
            if span:
                all_tokens.append(
                    {
                        "kind": "text",
                        "x0": min(c["x0"] for c in span),
                        "y0": min(c["y0"] for c in span),
                        "x1": max(c["x1"] for c in span),
                        "y1": max(c["y1"] for c in span),
                        "text": "",
                    }
                )
            all_tokens.append(tok)
        if r_idx < len(rem_ccs):
            span = rem_ccs[r_idx:]
            all_tokens.append(
                {
                    "kind": "text",
                    "x0": min(c["x0"] for c in span),
                    "y0": min(c["y0"] for c in span),
                    "x1": max(c["x1"] for c in span),
                    "y1": max(c["y1"] for c in span),
                    "text": "",
                }
            )

        rep_idx = len(replacements)
        rep_tokens_list.append((bi, bx0, by0, b["score"], all_tokens))
        replacements.append((bi, []))

        for ti, tok in enumerate(all_tokens):
            if tok["kind"] == "frac":
                nx0, ny0, nx1, ny1 = tok["num_rect"]
                dx0, dy0, dx1, dy1 = tok["den_rect"]
                ncrop = _prep_crop_for_rapid_recognizer(gray, bx0 + nx0, by0 + ny0, bx0 + nx1, by0 + ny1)
                dcrop = _prep_crop_for_rapid_recognizer(gray, bx0 + dx0, by0 + dy0, bx0 + dx1, by0 + dy1)
                pending_rec.append((rep_idx, "num", ti, ncrop, line_mask[ny0:ny1, nx0:nx1], True))
                pending_rec.append((rep_idx, "den", ti, dcrop, line_mask[dy0:dy1, dx0:dx1], True))
            elif tok["kind"] == "text":
                tcrop = _prep_crop_for_rapid_recognizer(
                    gray, bx0 + tok["x0"], by0 + tok["y0"], bx0 + tok["x1"], by0 + tok["y1"]
                )
                pending_rec.append(
                    (rep_idx, "text", ti, tcrop, line_mask[tok["y0"]:tok["y1"], tok["x0"]:tok["x1"]], False)
                )

    if not replacements:
        return 0

    # Én samlet batch til text_recognizer
    if pending_rec:
        try:
            rec_out, _ = engine.text_recognizer([p[3] for p in pending_rec])
        except Exception:
            rec_out = [("", 0.0)] * len(pending_rec)

        for (rep_idx, kind, ti, _, m_crop, pref_dig), (raw_txt, raw_sc) in zip(pending_rec, rec_out):
            try:
                sc_f = float(raw_sc)
            except Exception:
                sc_f = 0.0
            tok = rep_tokens_list[rep_idx][4][ti]
            if kind == "num":
                tok["num_txt"] = _recognize_fraction_part_with_math(raw_txt, sc_f, m_crop, gray, clf, engine, rep_tokens_list[rep_idx][1], rep_tokens_list[rep_idx][2], tok["num_rect"])
            elif kind == "den":
                tok["den_txt"] = _recognize_fraction_part_with_math(raw_txt, sc_f, m_crop, gray, clf, engine, rep_tokens_list[rep_idx][1], rep_tokens_list[rep_idx][2], tok["den_rect"])
            else:
                txt = unicodedata.normalize("NFKC", str(raw_txt or "")).strip()
                txt = txt.replace("＋", "+").replace("－", "-").replace("＝", "=").replace("，", ",")
                tok["text"] = txt
                tok["score"] = sc_f

    # Bygg rene utgangsbokser: slå sammen sammenhengende brøk-/parentes-uttrykk til `$...$` og behold ren prosa rundt!
    for rep_idx in range(len(replacements) - 1, -1, -1):
        bi, bx0, by0, orig_sc, all_tokens = rep_tokens_list[rep_idx]
        new_boxes = []
        idx = 0
        while idx < len(all_tokens):
            tok = all_tokens[idx]
            if tok["kind"] == "text":
                t_str = tok.get("text", "").strip()
                if t_str:
                    ox0 = (bx0 + tok["x0"] - border_px) / scale
                    oy0 = (by0 + tok["y0"] - border_px) / scale
                    ox1 = (bx0 + tok["x1"] - border_px) / scale
                    oy1 = (by0 + tok["y1"] - border_px) / scale
                    new_boxes.append(_make_box(ox0, oy0, ox1, oy1, t_str, max(0.5, tok.get("score", orig_sc))))
                idx += 1
                continue

            # Samle en sammenhengende mattegruppe (parenteser + brøker + komma + evt. avsluttende punktum)
            grp = []
            trail = ""
            while idx < len(all_tokens) and all_tokens[idx]["kind"] != "text":
                cur = all_tokens[idx]
                if cur["kind"] == "trail_punct":
                    trail += cur["text"]
                    grp.append(cur)
                    idx += 1
                    break
                grp.append(cur)
                idx += 1

            parts = []
            has_frac_in_grp = False
            for g in grp:
                if g["kind"] == "frac":
                    nt = g.get("num_txt", "").strip() or "?"
                    dt = g.get("den_txt", "").strip() or "?"
                    parts.append(f"\\frac{{{nt}}}{{{dt}}}")
                    has_frac_in_grp = True
                elif g["kind"] == "delim":
                    parts.append(g["text"])
                elif g["kind"] == "op":
                    parts.append(g["text"])
                elif g["kind"] == "punct":
                    parts.append(g["text"] + " ")

            expr = "".join(parts).strip()
            expr = re.sub(r"\s+([,\.\)\]])", r"\1", expr)
            if has_frac_in_grp:
                expr_out = f"${expr}${trail}"
            else:
                expr_out = f"{expr}{trail}"

            if expr_out.strip():
                ox0 = (bx0 + min(g["x0"] for g in grp) - border_px) / scale
                oy0 = (by0 + min(g["y0"] for g in grp) - border_px) / scale
                ox1 = (bx0 + max(g["x1"] for g in grp) - border_px) / scale
                oy1 = (by0 + max(g["y1"] for g in grp) - border_px) / scale
                new_boxes.append(_make_box(ox0, oy0, ox1, oy1, expr_out, 0.94))

        if new_boxes:
            boxes[bi : bi + 1] = new_boxes

    return total_fracs


def _detect_matrices_and_tall_delimiters(
    engine,
    gray: np.ndarray,
    mask: np.ndarray,
    comps: List[dict],
    labels: np.ndarray,
    boxes: List[dict],
    clf: MathSymbolClassifier,
    scale: float,
    border_px: float,
    ref_h_prep: float,
    consumed: set,
) -> int:
    """
    Oppdager høye matrise-/vektor-avgrensere (`( ... )`, `[ ... ]`, `{ ... }`, `| ... |`),
    leser ut hver celle i 2D-rutenettet (inkl. senkede indekser som `x_1..x_7` og eventuelt
    venstreside `X =` + avsluttende punktum), og sender ut ren LaTeX (`$$X = \\begin{pmatrix} ... \\end{pmatrix}.$$`).
    """
    if cv2 is None or engine is None or not hasattr(engine, "text_recognizer"):
        return 0

    H, W = mask.shape[:2]
    min_delim_h = max(30.0 * scale * 0.72, ref_h_prep * 1.65)
    max_delim_h = max(240.0 * scale, ref_h_prep * 14.0)

    # 1. Finn høye avgrenser-kandidater blant alle komponenter
    tall_delims = []
    for ci, c in enumerate(comps):
        if ci in consumed:
            continue
        w, h = float(c["w"]), float(c["h"])
        if h < min_delim_h or h > max_delim_h:
            continue
        if w > h * 0.45 or w < 2.0:
            continue
        sub = (labels[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255
        kind = _classify_delimiter_crop(sub)
        if kind is not None:
            tall_delims.append({"ci": ci, "kind": kind, **c})

    if not tall_delims:
        return 0

    # 2. Match par: () -> pmatrix, [] -> bmatrix, {} -> Bmatrix, || -> vmatrix
    pair_env = {
        ("(", ")"): "pmatrix",
        ("[", "]"): "bmatrix",
        ("{", "}"): "Bmatrix",
        ("|", "|"): "vmatrix",
    }
    matched_pairs = []
    used_delim_cis = set()

    open_delims = [d for d in tall_delims if d["kind"] in ("(", "[", "{", "|")]
    close_delims = [d for d in tall_delims if d["kind"] in (")", "]", "}", "|")]

    cand_pairs = []
    for ld in open_delims:
        for rd in close_delims:
            if ld["ci"] == rd["ci"]:
                continue
            env = pair_env.get((ld["kind"], rd["kind"]))
            if env is None:
                continue
            if rd["x0"] <= ld["x1"] + ref_h_prep * 0.45:
                continue
            h_avg = 0.5 * (ld["h"] + rd["h"])
            if abs(ld["h"] - rd["h"]) > h_avg * 0.22:
                continue
            if abs(ld["y0"] - rd["y0"]) > max(8.0, h_avg * 0.20):
                continue
            if abs(ld["y1"] - rd["y1"]) > max(8.0, h_avg * 0.20):
                continue
            cand_pairs.append((rd["x0"] - ld["x1"], ld, rd, env))

    cand_pairs.sort(key=lambda item: item[0])
    for _, ld, rd, env in cand_pairs:
        if ld["ci"] in used_delim_cis or rd["ci"] in used_delim_cis:
            continue
        matched_pairs.append((ld, rd, env))
        used_delim_cis.add(ld["ci"])
        used_delim_cis.add(rd["ci"])

    if not matched_pairs:
        return 0

    matrices_found = 0

    for ld, rd, env in matched_pairs:
        mx0 = ld["x1"] + 1
        mx1 = rd["x0"] - 1
        my0 = max(0, min(ld["y0"], rd["y0"]) - 3)
        my1 = min(H, max(ld["y1"], rd["y1"]) + 3)
        if mx1 - mx0 < 8 or my1 - my0 < 20:
            continue

        # Finn alle indre CCs
        in_ccs = []
        in_comp_indices = []
        for ci, c in enumerate(comps):
            if ci in consumed or ci == ld["ci"] or ci == rd["ci"]:
                continue
            if mx0 <= c["cx"] <= mx1 and my0 <= c["cy"] <= my1:
                in_ccs.append(c)
                in_comp_indices.append(ci)

        if len(in_ccs) < 2:
            continue

        # 2b. Sjekk om innsiden inneholder horisontale brøkstreker (f.eks. `(∂Q/∂x - ∂P/∂y)` eller `∇f = (∂f/∂x, ∂f/∂y, ∂f/∂z)`).
        #     Det er IKKE en 2-rads matrise, men et parentesuttrykk med brøker!
        has_interior_frac_bar = False
        for bc in in_ccs:
            if (
                bc["h"] <= max(6, int(round(ref_h_prep * 0.26)))
                and bc["w"] >= max(10, int(round(ref_h_prep * 0.35)))
                and (float(bc["w"]) / max(1.0, float(bc["h"]))) >= 2.2
                and bc["fill"] >= 0.65
            ):
                has_abv = any(
                    o is not bc
                    and min(o["x1"], bc["x1"] + 4) - max(o["x0"], bc["x0"] - 4) >= o["w"] * 0.45
                    and o["y1"] <= bc["y0"] + 2
                    and (bc["y0"] - o["y1"]) <= ref_h_prep * 0.85
                    for o in in_ccs
                )
                has_blw = any(
                    o is not bc
                    and min(o["x1"], bc["x1"] + 4) - max(o["x0"], bc["x0"] - 4) >= o["w"] * 0.45
                    and o["y0"] >= bc["y1"] - 2
                    and (o["y0"] - bc["y1"]) <= ref_h_prep * 0.85
                    for o in in_ccs
                )
                if has_abv and has_blw:
                    has_interior_frac_bar = True
                    break

        if has_interior_frac_bar:
            mat_cy_f = 0.5 * (my0 + my1)
            mat_h_f = float(my1 - my0)
            # Hvis det finnes et høyt integraltegn på samme rad (f.eks. Greens teorem!), la `_detect_display_big_op_equations` ta hele ligningen!
            has_big_op_on_row = False
            for ci_chk, c_chk in enumerate(comps):
                if ci_chk in consumed or ci_chk in in_comp_indices or ci_chk == ld["ci"] or ci_chk == rd["ci"]:
                    continue
                if abs(c_chk["cy"] - mat_cy_f) <= max(mat_h_f * 0.70, ref_h_prep * 1.5) and c_chk["h"] >= max(28.0 * scale * 0.72, ref_h_prep * 1.60):
                    sub_chk = (labels[c_chk["y0"]:c_chk["y1"], c_chk["x0"]:c_chk["x1"]] == c_chk["label"]).astype(np.uint8) * 255
                    if _classify_tall_integral_crop(sub_chk) is not None:
                        has_big_op_on_row = True
                        break
            if has_big_op_on_row:
                continue

            # Frittstående parentesuttrykk med brøker (f.eks. `∇f = (\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})`)
            eq_bot_f = mat_cy_f + ref_h_prep * 0.35
            inner_pairs = list(zip(in_comp_indices, in_ccs))
            inner_str, inner_used = _parse_math_segment_ccs(
                inner_pairs, gray, mask, labels, engine, clf, scale, ref_h_prep, mat_cy_f, eq_bot_f
            )
            if inner_str and "\\frac{" in inner_str:
                lhs_pairs = [
                    (ci_l, c_l) for ci_l, c_l in enumerate(comps)
                    if ci_l not in consumed
                    and ci_l not in in_comp_indices
                    and ci_l != ld["ci"]
                    and ci_l != rd["ci"]
                    and (ld["x0"] - ref_h_prep * 8.0) <= c_l["cx"] < ld["x0"]
                    and abs(c_l["cy"] - mat_cy_f) <= max(mat_h_f * 0.55, ref_h_prep * 1.2)
                ]
                lhs_str = ""
                lhs_used = set()
                if lhs_pairs:
                    lhs_bots = [float(c_l["y1"]) for _, c_l in lhs_pairs if c_l["h"] >= ref_h_prep * 0.45]
                    lhs_bot = float(_median(lhs_bots)) if lhs_bots else eq_bot_f
                    lhs_str, lhs_used = _parse_math_segment_ccs(
                        lhs_pairs, gray, mask, labels, engine, clf, scale, ref_h_prep, mat_cy_f, lhs_bot
                    )
                fx0_f = min([ld["x0"]] + [c_l["x0"] for ci_l, c_l in lhs_pairs if ci_l in lhs_used])
                fx1_f = rd["x1"]
                fy0_f = min(ld["y0"], rd["y0"])
                fy1_f = max(ld["y1"], rd["y1"])
                expr_full = f"{lhs_str} {ld['kind']}{inner_str}{rd['kind']}" if lhs_str else f"{ld['kind']}{inner_str}{rd['kind']}"
                ox0_f = (fx0_f - border_px) / scale
                oy0_f = (fy0_f - border_px) / scale
                ox1_f = (fx1_f - border_px) / scale
                oy1_f = (fy1_f - border_px) / scale
                boxes[:] = [
                    eb for eb in boxes
                    if not (
                        (ox0_f - 4.0) <= 0.5 * (eb["left"] + eb["right"]) <= (ox1_f + 4.0)
                        and (oy0_f - 4.0) <= eb["center_y"] <= (oy1_f + 4.0)
                    )
                ]
                boxes.append(_make_box(ox0_f, oy0_f, ox1_f, oy1_f, f"$${expr_full}$$", 0.94))
                consumed.add(ld["ci"])
                consumed.add(rd["ci"])
                for ci_u in inner_used:
                    consumed.add(ci_u)
                for ci_u in lhs_used:
                    consumed.add(ci_u)
                matrices_found += 1
            continue

        # 3. Del inn i matriserader via Y-projeksjon (finner rene hvite horisontale skiller mellom rader!)
        sub_h = my1 - my0
        proj = np.zeros(sub_h, dtype=np.int32)
        for c in in_ccs:
            r0 = max(0, c["y0"] - my0)
            r1 = min(sub_h, c["y1"] - my0)
            proj[r0:r1] += c["w"]

        row_bands = []
        in_band = False
        b_start = 0
        for ry in range(sub_h):
            if proj[ry] > 0 and not in_band:
                in_band = True
                b_start = ry
            elif proj[ry] == 0 and in_band:
                if (ry - b_start) >= max(6, int(ref_h_prep * 0.25)):
                    row_bands.append((my0 + b_start, my0 + ry))
                in_band = False
        if in_band and (sub_h - b_start) >= max(6, int(ref_h_prep * 0.25)):
            row_bands.append((my0 + b_start, my0 + sub_h))

        # Hvis projeksjonen bare ga 1 bånd (f.eks. ved tett linjeavstand), prøv Y-sentrum-klynging
        if len(row_bands) < 2:
            continue

        # Tilordne hver CC til sin matriserad
        mat_rows_ccs: List[List[dict]] = [[] for _ in row_bands]
        for c in in_ccs:
            best_r = min(
                range(len(row_bands)),
                key=lambda ri: abs(c["cy"] - 0.5 * (row_bands[ri][0] + row_bands[ri][1])),
            )
            mat_rows_ccs[best_r].append(c)
        mat_rows_ccs = [r for r in mat_rows_ccs if r]
        if len(mat_rows_ccs) < 2:
            continue

        # Estimer referanse-tegn-/sifferhøyde inni matrisen (for sikker skille mellom liten 'x' og stor 'X')
        all_tall_hs = [float(c["h"]) for c in in_ccs if c["h"] >= ref_h_prep * 0.45]
        cap_h = float(np.percentile(all_tall_hs, 85)) if all_tall_hs else ref_h_prep

        # 4. Del hver rad i celler (splitt ved tydelige horisontale mellomrom)
        row_cells = []  # List[List[dict]]
        rec_tasks = []  # (ri, ci_cell, kind, crop_bgr, mask_crop, prefer_digits)

        for ri, r_ccs in enumerate(mat_rows_ccs):
            r_ccs.sort(key=lambda c: c["x0"])
            r_h = max(10.0, _median([float(c["h"]) for c in r_ccs if c["h"] >= 6]))
            # Beregn naturlige mellomrom i raden
            cell_gap_thresh = max(6.0 * scale, r_h * 0.50)

            cells = [[r_ccs[0]]]
            for c in r_ccs[1:]:
                prev_right = max(p["x1"] for p in cells[-1])
                if float(c["x0"] - prev_right) > cell_gap_thresh:
                    cells.append([c])
                else:
                    cells[-1].append(c)

            parsed_row = []
            for cell_i, c_list in enumerate(cells):
                cx0 = min(c["x0"] for c in c_list)
                cy0 = min(c["y0"] for c in c_list)
                cx1 = max(c["x1"] for c in c_list)
                cy1 = max(c["y1"] for c in c_list)
                ox0 = (cx0 - border_px) / scale
                oy0 = (cy0 - border_px) / scale
                ox1 = (cx1 - border_px) / scale
                oy1 = (cy1 - border_px) / scale

                # Sjekk om cellen har base + senket indeks (f.eks. x_1 .. x_7):
                # Krev at base er venstre del og sub er forskjøvet tydelig nedover på både topp og bunn!
                c_list_sorted = sorted(c_list, key=lambda c: c["x0"])
                sub_split = None
                if len(c_list_sorted) >= 2:
                    # Slå evt. i/j-prikk sammen med stammen først
                    merged_cell = [list(c_list_sorted[:1])]
                    for cc in c_list_sorted[1:]:
                        prev_x0 = min(p["x0"] for p in merged_cell[-1])
                        prev_x1 = max(p["x1"] for p in merged_cell[-1])
                        ov = min(cc["x1"], prev_x1) - max(cc["x0"], prev_x0)
                        if ov >= min(cc["w"], prev_x1 - prev_x0) * 0.40:
                            merged_cell[-1].append(cc)
                        else:
                            merged_cell.append([cc])

                    if len(merged_cell) >= 2:
                        base_g = merged_cell[0]
                        sub_g = [x for grp in merged_cell[1:] for x in grp]
                        by_top = min(p["y0"] for p in base_g)
                        by_bot = max(p["y1"] for p in base_g)
                        bh_g = max(1.0, float(by_bot - by_top))
                        sy_top = min(p["y0"] for p in sub_g)
                        sy_bot = max(p["y1"] for p in sub_g)
                        sh_g = max(1.0, float(sy_bot - sy_top))
                        # Ikke forveksle desimaltall `0.49` (der 2. komponent er et lite punktum nede, etterfulgt av fulle sifre!)
                        first_sub_is_dot = (
                            len(merged_cell) >= 3
                            and (merged_cell[1][0]["h"] <= bh_g * 0.35)
                            and (merged_cell[1][0]["w"] <= bh_g * 0.35)
                        )
                        if (
                            not first_sub_is_dot
                            and sy_top >= by_top + bh_g * 0.14
                            and sy_bot >= by_bot + bh_g * 0.12
                            and sy_top <= by_bot
                            and sh_g <= cap_h * 0.88
                        ):
                            bx_0 = min(p["x0"] for p in base_g)
                            bx_1 = max(p["x1"] for p in base_g)
                            sx_0 = min(p["x0"] for p in sub_g)
                            sx_1 = max(p["x1"] for p in sub_g)
                            sub_split = (
                                (bx_0, by_top, bx_1, by_bot, bh_g),
                                (sx_0, sy_top, sx_1, sy_bot),
                            )

                # Sjekk eksisterende høy-tillits boks for vanlig (ikke-indeks) celle som f.eks. `0.49`
                existing_txt = None
                if sub_split is None:
                    cell_rect_orig = _make_box(ox0, oy0, ox1, oy1, "", 0.0)
                    for eb in boxes:
                        if eb["score"] >= 0.65 and _overlap_ratio_xy(eb, cell_rect_orig) >= 0.72:
                            if abs(eb["width"] - (ox1 - ox0)) <= max(8.0, (ox1 - ox0) * 0.40):
                                existing_txt = eb["text"].strip()
                                break

                cell_obj = {
                    "text": existing_txt or "",
                    "base_txt": "",
                    "sub_txt": "",
                    "is_sub": sub_split is not None,
                    "base_h": sub_split[0][4] if sub_split is not None else float(cy1 - cy0),
                }
                parsed_row.append(cell_obj)

                if sub_split is not None:
                    (bx_0, by_t, bx_1, by_b, _), (sx_0, sy_t, sx_1, sy_b) = sub_split
                    bcrop = _prep_crop_for_rapid_recognizer(gray, bx_0, by_t, bx_1, by_b)
                    scrop = _prep_crop_for_rapid_recognizer(gray, sx_0, sy_t, sx_1, sy_b)
                    rec_tasks.append((ri, cell_i, "base", bcrop, mask[by_t:by_b, bx_0:bx_1], False))
                    rec_tasks.append((ri, cell_i, "sub", scrop, mask[sy_t:sy_b, sx_0:sx_1], True))
                elif existing_txt is None:
                    ccrop = _prep_crop_for_rapid_recognizer(gray, cx0, cy0, cx1, cy1)
                    rec_tasks.append((ri, cell_i, "full", ccrop, mask[cy0:cy1, cx0:cx1], False))

            row_cells.append(parsed_row)

        # 5. Kjør én samlet batch for alle matriseceller som manglet eller hadde indeks
        if rec_tasks:
            try:
                rec_out, _ = engine.text_recognizer([t[3] for t in rec_tasks])
            except Exception:
                rec_out = [("", 0.0)] * len(rec_tasks)
            for (ri, cell_i, kind, _, m_crop, pref_dig), (raw_t, raw_sc) in zip(rec_tasks, rec_out):
                try:
                    sc_f = float(raw_sc)
                except Exception:
                    sc_f = 0.0
                val = _recognize_small_math_crop_fallback(raw_t, sc_f, m_crop, clf, prefer_digits=pref_dig)
                if kind == "base":
                    # Fjern evt. løs støy-tegnsetting på variabelbase (f.eks. 'x.' -> 'x')
                    val = val.strip(".,;:'\"`")
                    # Bruk liten bokstav hvis høyden tydelig er x-høyde (< 80 % av tall-/versalboks)
                    if len(val) == 1 and val in ("X", "C", "O", "P", "S", "U", "V", "W", "Z"):
                        if row_cells[ri][cell_i]["base_h"] <= cap_h * 0.80:
                            val = val.lower()
                    row_cells[ri][cell_i]["base_txt"] = val
                elif kind == "sub":
                    row_cells[ri][cell_i]["sub_txt"] = val.strip(".,;:'\"`")
                else:
                    row_cells[ri][cell_i]["text"] = val

        # Sett sammen celler til LaTeX-rader
        latex_rows = []
        for r_list in row_cells:
            entries = []
            for cell in r_list:
                if cell["is_sub"]:
                    bt = cell["base_txt"].strip() or "x"
                    st = cell["sub_txt"].strip()
                    if st:
                        tok = f"{bt}_{st}" if len(st) == 1 else f"{bt}_{{{st}}}"
                    else:
                        tok = bt
                    entries.append(tok)
                else:
                    entries.append(cell["text"].strip() or "?")
            latex_rows.append(" & ".join(entries))

        # 6. Sjekk venstreside `X =` rett til venstre for venstre matriseparentes, og evt. `.` rett til høyre
        mat_cy = 0.5 * (my0 + my1)
        mat_h = float(my1 - my0)
        full_x0 = ld["x0"]
        full_x1 = rd["x1"]
        full_y0 = min(ld["y0"], rd["y0"])
        full_y1 = max(ld["y1"], rd["y1"])

        lhs_prefix = ""
        eq_comp_ids = []
        # Se etter 2 stablede `=`-streker rett til venstre for `ld`
        left_bars = [
            (ci, c) for ci, c in enumerate(comps)
            if ci not in consumed
            and ci != ld["ci"]
            and (ld["x0"] - ref_h_prep * 2.2) <= c["cx"] <= ld["x0"]
            and abs(c["cy"] - mat_cy) <= mat_h * 0.32
            and c["h"] <= max(7, int(ref_h_prep * 0.25))
            and (float(c["w"]) / max(1.0, float(c["h"]))) >= 2.2
        ]
        eq_x0 = ld["x0"]
        has_eq = False
        if len(left_bars) >= 2:
            left_bars.sort(key=lambda item: item[1]["cy"])
            for i in range(len(left_bars) - 1):
                ci_a, ca = left_bars[i]
                ci_b, cb = left_bars[i + 1]
                ux0 = min(ca["x0"], cb["x0"])
                uy0 = min(ca["y0"], cb["y0"])
                ux1 = max(ca["x1"], cb["x1"])
                uy1 = max(ca["y1"], cb["y1"])
                if _is_equals_sign_crop(mask[uy0:uy1, ux0:ux1]):
                    has_eq = True
                    eq_x0 = ux0
                    eq_comp_ids = [ci_a, ci_b]
                    full_x0 = min(full_x0, ux0)
                    break

        lhs_box_ids = set()
        if has_eq:
            eq_orig_x0 = (eq_x0 - border_px) / scale
            mat_orig_cy = (mat_cy - border_px) / scale
            lhs_boxes = []
            for bi_ex, eb in enumerate(boxes):
                if abs(eb["center_y"] - mat_orig_cy) <= (mat_h / scale) * 0.40:
                    if (eq_orig_x0 - (ref_h_prep / scale) * 4.5) <= eb["right"] <= (eq_orig_x0 + 4.0):
                        lhs_boxes.append((bi_ex, eb))
            if lhs_boxes:
                lhs_boxes.sort(key=lambda item: item[1]["left"])
                lhs_prefix = " ".join(item[1]["text"].strip() for item in lhs_boxes) + " = "
                for bi_ex, eb in lhs_boxes:
                    lhs_box_ids.add(bi_ex)
                    full_x0 = min(full_x0, int(math.floor(eb["left"] * scale + border_px)))
            else:
                # Redde udekket venstreside-variabel (f.eks. enslig `A` som DBNet hoppet over rett til venstre for `=`)
                lhs_ccs = [
                    (ci, c) for ci, c in enumerate(comps)
                    if ci not in consumed
                    and ci not in eq_comp_ids
                    and (eq_x0 - ref_h_prep * 2.6) <= c["cx"] < eq_x0
                    and abs(c["cy"] - mat_cy) <= mat_h * 0.35
                    and c["h"] >= ref_h_prep * 0.42
                    and c["h"] <= ref_h_prep * 1.65
                ]
                if lhs_ccs:
                    lx0 = min(c["x0"] for _, c in lhs_ccs)
                    ly0 = min(c["y0"] for _, c in lhs_ccs)
                    lx1 = max(c["x1"] for _, c in lhs_ccs)
                    ly1 = max(c["y1"] for _, c in lhs_ccs)
                    lcrop = _prep_crop_for_rapid_recognizer(gray, lx0, ly0, lx1, ly1)
                    try:
                        lrec, _ = engine.text_recognizer([lcrop])
                        lt_raw, lsc_raw = lrec[0] if lrec else ("", 0.0)
                    except Exception:
                        lt_raw, lsc_raw = "", 0.0
                    lt = _recognize_small_math_crop_fallback(
                        lt_raw, float(lsc_raw or 0.0), mask[ly0:ly1, lx0:lx1], clf, prefer_digits=False
                    ).strip(".,;:'\"`")
                    if lt:
                        lhs_prefix = f"{lt} = "
                        full_x0 = min(full_x0, lx0)
                        for ci_l, _ in lhs_ccs:
                            eq_comp_ids.append(ci_l)
                    else:
                        lhs_prefix = "= "
                else:
                    lhs_prefix = "= "

        # Avsluttende punktum/komma rett til høyre for høyre matriseparentes
        trail_punct = ""
        trail_comp_ids = []
        for ci, c in enumerate(comps):
            if ci in consumed or ci == rd["ci"]:
                continue
            if 0.0 <= (c["x0"] - rd["x1"]) <= ref_h_prep * 1.1:
                if abs(c["cy"] - mat_cy) <= mat_h * 0.40 and c["h"] <= ref_h_prep * 0.35 and c["w"] <= ref_h_prep * 0.35 and c["fill"] >= 0.55:
                    trail_punct = "," if c["h"] >= c["w"] * 1.25 else "."
                    trail_comp_ids.append(ci)
                    full_x1 = max(full_x1, c["x1"])
                    break

        mat_latex = f"$${lhs_prefix}\\begin{{{env}}} " + r" \\ ".join(latex_rows) + f" \\end{{{env}}}{trail_punct}$$"

        orig_x0 = (full_x0 - border_px) / scale
        orig_y0 = (full_y0 - border_px) / scale
        orig_x1 = (full_x1 - border_px) / scale
        orig_y1 = (full_y1 - border_px) / scale
        mat_box = _make_box(orig_x0, orig_y0, orig_x1, orig_y1, mat_latex, 0.95)

        # Fjern alle gamle delbokser inni matrisen + absorberte LHS-bokser
        drop_box_ids = set(lhs_box_ids)
        for bi_ex, eb in enumerate(boxes):
            ecx = 0.5 * (eb["left"] + eb["right"])
            ecy = eb["center_y"]
            if (orig_x0 - 3.0) <= ecx <= (orig_x1 + 3.0) and (orig_y0 - 3.0) <= ecy <= (orig_y1 + 3.0):
                drop_box_ids.add(bi_ex)
        if drop_box_ids:
            boxes[:] = [b for bi_ex, b in enumerate(boxes) if bi_ex not in drop_box_ids]

        boxes.append(mat_box)
        consumed.add(ld["ci"])
        consumed.add(rd["ci"])
        for ci in in_comp_indices:
            consumed.add(ci)
        for ci in eq_comp_ids:
            consumed.add(ci)
        for ci in trail_comp_ids:
            consumed.add(ci)
        matrices_found += 1

    return matrices_found


def _classify_tall_integral_crop(sub_mask: np.ndarray) -> Optional[str]:
    """
    Geometrisk klassifikator for ALLE høye display-integraltegn i både oppreist Cambria Math /
    Segoe UI Symbol og skråstilt KaTeX / MathJax / LaTeX Computer Modern (~22° helning):
      - `∫`  (enkelt integral, 0 hull, S-kurve med bratt midtstamme og topp-/bunnkroker)
      - `∬`  (sammenhengende dobbeltintegral, 2 midtstammer)
      - `∭`  (sammenhengende trippelintegral, 3 midtstammer)
      - `∮`  (lukket linje-/kurveintegral med ring, 1 stamme + ring = 2 lukkede hull)
      - `∯`  (lukket flateintegral med ring, 2 stammer + ring = 3 lukkede hull)
      - `∰`  (lukket volumintegral med ring, 3 stammer + ring = 4 lukkede hull)
    Skiller 100 % fra vanlig skråstrek `/`, tall `8`/`0` og bokstaver `B`/`Φ`!
    """
    if sub_mask is None or sub_mask.size == 0:
        return None
    fg = sub_mask > 0
    h, w = fg.shape[:2]
    if h < 24 or w < 6:
        return None
    ar = float(w) / max(1.0, float(h))
    fill = float(fg.mean())
    if ar < 0.15 or ar > 1.75 or fill < 0.08 or fill > 0.58:
        return None

    def _band_mx(y_a: float, y_b: float) -> Optional[Tuple[float, float]]:
        r0 = max(0, int(round(h * y_a)))
        r1 = min(h, max(r0 + 1, int(round(h * y_b))))
        _, xs = np.where(fg[r0:r1, :])
        if len(xs) == 0:
            return None
        return float(xs.mean()) / max(1.0, float(w - 1)), float(xs.max() - xs.min() + 1) / max(1.0, float(w))

    b0 = _band_mx(0.0, 0.12)
    b1 = _band_mx(0.12, 0.25)
    b2 = _band_mx(0.25, 0.45)
    b3 = _band_mx(0.55, 0.75)
    b4 = _band_mx(0.75, 0.88)
    b5 = _band_mx(0.88, 1.0)
    if not (b0 and b1 and b2 and b3 and b4 and b5):
        return None

    holes, _ = _count_holes_and_ccs((fg.astype(np.uint8) * 255))

    def _count_runs_at(y_fracs: Tuple[float, ...]) -> int:
        counts = []
        for yf in y_fracs:
            row = fg[min(h - 1, max(0, int(round(h * yf)))), :]
            in_run = False
            cnt = 0
            for v in row:
                if v and not in_run:
                    cnt += 1
                    in_run = True
                elif not v:
                    in_run = False
            counts.append(cnt)
        return int(round(_median(counts))) if counts else 0

    # 1. Ringede integraler (`∮`, `∯`, `∰`) — lukket ring midt på skaper 1–4 hull (kan ha 1 hull på `∯` hvis ytre ovalkant bryter med 1px!),
    #    så antall integralstammer over/under ringen (`stem_runs_upper`, `stem_runs_lower`) skiller `∮` (1), `∯` (2) og `∰` (3) 100 %!
    if 1 <= holes <= 5 and 0.22 <= ar <= 1.72 and 0.11 <= fill <= 0.56:
        bm = _band_mx(0.36, 0.64)
        if bm is not None:
            mid_span = bm[1]
            top_bot_dx = b0[0] - b5[0]
            stem_runs_upper = _count_runs_at((0.20, 0.24, 0.28))
            stem_runs_lower = _count_runs_at((0.72, 0.76, 0.80))
            stem_runs = max(stem_runs_upper, stem_runs_lower)
            min_stem_runs = min(stem_runs_upper, stem_runs_lower)
            if mid_span >= 0.56 and top_bot_dx >= (0.20 if (holes <= 2 and min_stem_runs <= 1) else 0.08):
                if (holes >= 4 and 0.62 <= ar <= 1.70) or (min_stem_runs >= 3 and ar >= 0.72) or (holes == 3 and stem_runs >= 3 and ar >= 0.82):
                    return "∰"
                if (holes == 3 and 0.42 <= ar <= 1.30) or (min_stem_runs == 2 and ar >= 0.45) or (holes == 2 and stem_runs == 2 and ar >= 0.52):
                    return "∯"
                if min_stem_runs <= 1 and holes == 2 and 0.22 <= ar <= 0.78 and top_bot_dx >= 0.24:
                    return "∮"
                if min_stem_runs <= 1 and holes == 1 and 0.22 <= ar <= 0.68 and mid_span >= 0.62 and top_bot_dx >= 0.30 and b0[1] <= 0.65 and b5[1] <= 0.65:
                    return "∮"

    # 2. Enkelt integral (`∫`) — streng S-kurve som skiller 100 % fra `/` og fra kursiv `f` (som har bred tverrstrek i midten!)
    if holes == 0 and 0.16 <= ar <= 0.78 and 0.09 <= fill <= 0.36:
        if (
            (b0[0] - b5[0]) >= 0.38
            and b0[0] > b1[0]
            and b4[0] > b5[0]
            and b1[0] >= b2[0] - 0.05
            and b3[0] >= b4[0] - 0.05
        ):
            # Sjekk at midtstammen (26..74 %) er smal overalt — skiller 100 % fra kursiv `f` som har horisontal tverrstrek!
            mid_r0 = max(0, int(round(h * 0.26)))
            mid_r1 = min(h, max(mid_r0 + 1, int(round(h * 0.74))))
            max_mid_span = 0.0
            for rr in range(mid_r0, mid_r1):
                rxs = np.where(fg[rr, :])[0]
                if len(rxs) > 0:
                    sp = float(rxs.max() - rxs.min() + 1) / max(1.0, float(w))
                    if sp > max_mid_span:
                        max_mid_span = sp
            mid_dx = b2[0] - b3[0]
            hook_dx = (b0[0] - b1[0]) + (b4[0] - b5[0])
            if max_mid_span <= 0.44 and -0.05 <= mid_dx <= 0.20 and hook_dx >= 0.24 and hook_dx / max(0.01, abs(mid_dx)) >= 1.45:
                return "∫"

    # 3. Sammenhengende dobbelt-/trippelintegral (`∬`, `∭`, samt `∯`/`∰` dersom tynn oval brøt opp i 0 lukkede hull)
    if holes <= 1 and 0.48 <= ar <= 1.65 and 0.10 <= fill <= 0.44 and (b0[0] - b5[0]) >= 0.10:
        stem_runs_upper = _count_runs_at((0.20, 0.24, 0.28))
        stem_runs_lower = _count_runs_at((0.72, 0.76, 0.80))
        min_stem = min(stem_runs_upper, stem_runs_lower)
        mid_runs = _count_runs_at((0.42, 0.46, 0.50, 0.54, 0.58))
        bm0 = _band_mx(0.38, 0.62)
        if bm0 is not None and bm0[1] >= max(b1[1], b4[1]) + 0.16:
            if min_stem == 3 and mid_runs >= 5:
                return "∰"
            if min_stem == 2 and mid_runs >= 4:
                return "∯"
        if mid_runs == 3 and 0.70 <= ar <= 1.65:
            return "∭"
        if mid_runs == 2 and 0.48 <= ar <= 1.15:
            return "∬"

    return None


def _is_tall_integral_crop(sub_mask: np.ndarray) -> bool:
    """Bakoverkompatibel wrapper: True kun for enkelt display-integraltegn `∫`."""
    return _classify_tall_integral_crop(sub_mask) == "∫"


def _is_italic_math_x_crop(bin_crop: np.ndarray, allow_tiny: bool = False) -> bool:
    """
    Skiller KaTeX / Computer Modern kursiv `𝑥` (symmetrisk med blekk i alle 4 kvadranter
    og kryssende midtparti) fra ekte bokstav `c` (åpen på høyre midtkant, `mid_r < 0.08`),
    `m`/`w` (bred `ar > 1.32` eller 3 ben i nedre halvdel) og fra `a` (lukket hull `holes >= 1`).
    """
    if bin_crop is None or bin_crop.size == 0:
        return False
    fg = bin_crop > 0
    h, w = fg.shape[:2]
    min_dim = 7 if allow_tiny else 8
    if h < min_dim or w < min_dim:
        return False
    ar = float(w) / max(1.0, float(h))
    if not (0.84 <= ar <= 1.32):
        return False
    holes, _ = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    if holes >= 1:
        return False
    h2, w2 = max(1, h // 2), max(1, w // 2)
    tl = float(fg[:h2, :w2].mean())
    tr = float(fg[:h2, w2:].mean())
    bl = float(fg[h2:, :w2].mean())
    br = float(fg[h2:, w2:].mean())
    mid_l = float(fg[int(h * 0.30):max(int(h * 0.30) + 1, int(h * 0.70)), :max(1, int(w * 0.30))].mean())
    mid_r = float(fg[int(h * 0.30):max(int(h * 0.30) + 1, int(h * 0.70)), int(w * 0.65):].mean())
    center = float(fg[int(h * 0.35):max(int(h * 0.35) + 1, int(h * 0.65)), int(w * 0.30):max(int(w * 0.30) + 1, int(w * 0.70))].mean())
    # Avvis KaTeX kursiv `z` som har nesten tomt venstre midtparti (`mid_l <= 0.21`), mens KaTeX `x` har `mid_l >= 0.24` (eller `0.20` på bittesmå 8px eksponenter)!
    if mid_l < (0.20 if allow_tiny else 0.24):
        return False
    # Avvis `z`/`Z` (mangler `\`-diagonal: øvre-venstre og nedre-høyre mellomfelt er helt tomme!)
    ul_mid = float(fg[int(h * 0.24):max(int(h * 0.24) + 1, int(h * 0.48)), :max(1, int(w * 0.36))].mean())
    lr_mid = float(fg[int(h * 0.52):max(int(h * 0.52) + 1, int(h * 0.76)), int(w * 0.64):].mean())
    if ul_mid < 0.10 and lr_mid < 0.10:
        return False
    # Avvis versaler som `E`/`Z`/`I` som har heldekkende horisontale topp- og bunnstreker og åpent sentrum
    top_cov = float(fg[:max(1, int(h * 0.22)), :].any(axis=0).mean())
    bot_cov = float(fg[min(h - 1, int(h * 0.78)):, :].any(axis=0).mean())
    if top_cov >= 0.78 and bot_cov >= 0.78 and center < 0.42:
        return False
    return tl >= 0.35 and tr >= 0.48 and bl >= 0.42 and br >= 0.35 and mid_r >= 0.16 and center >= 0.46


def _is_italic_math_z_crop(bin_crop: np.ndarray, ref_cap_h: float, clf: MathSymbolClassifier, allow_tiny: bool = False) -> bool:
    """
    Skiller KaTeX / Computer Modern kursiv `𝑧` (lav x-høyde <= 78 % av sifferhøyde,
    kvadratisk aspect ratio ~0.80..1.28, lavt venstre midtparti <= 0.24 og sterk `z`-mal)
    100 % skalainvariant fra ekte siffer `2` (full versal-/sifferhøyde, ar ~0.65) og fra kursiv `𝑥`!
    """
    if bin_crop is None or bin_crop.size == 0 or not clf.ready:
        return False
    fg = bin_crop > 0
    h, w = fg.shape[:2]
    min_dim = 7 if allow_tiny else 8
    if h < min_dim or w < min_dim:
        return False
    if ref_cap_h >= 12.0 and float(h) > ref_cap_h * 0.78:
        return False
    ar = float(w) / max(1.0, float(h))
    if not (0.80 <= ar <= 1.28):
        return False
    holes, ncc = _count_holes_and_ccs((fg.astype(np.uint8) * 255))
    if holes != 0 or ncc != 1:
        return False
    mid_l = float(fg[int(h * 0.30):max(int(h * 0.30) + 1, int(h * 0.70)), :max(1, int(w * 0.30))].mean())
    if mid_l > 0.24:
        return False
    top_cov = float(fg[:max(1, int(h * 0.24)), :].any(axis=0).mean())
    bot_cov = float(fg[min(h - 1, int(h * 0.76)):, :].any(axis=0).mean())
    if top_cov < 0.58 or bot_cov < 0.62:
        return False
    # Når glyfen er tydelig x-høyde (<= 76 % av versalhøyde) OG kvadratisk (ar >= 0.84) med nesten tomt venstre midtparti,
    # kan den IKKE være et fullhøyde-siffer `2` (som alltid er full sifferhøyde og smal ar ~0.65) — la derfor ikke `2` slå ut `z`!
    is_clear_xheight_sq = (ref_cap_h >= 12.0 and float(h) <= ref_cap_h * 0.76 and ar >= 0.84 and mid_l <= 0.20) or allow_tiny
    cand_chars = {"z", "Z", "x", "c", "s", "r", "a", "e"} if is_clear_xheight_sq else {"z", "Z", "2", "x", "c", "s", "r", "a", "e"}
    ac = clf.classify_ascii_char(bin_crop, allowed_chars=cand_chars, min_score=0.52 if is_clear_xheight_sq else 0.60)
    return ac is not None and ac[0] in ("z", "Z")


def _try_split_nested_exponent(
    gray_patch: np.ndarray,
    mask_patch: np.ndarray,
    engine,
    clf: MathSymbolClassifier,
) -> Optional[str]:
    """
    Splitter en sammenslått nøstet eksponent (f.eks. `x^2` i `e^{x^2}`) der basen `x` sitter i
    nedre-venstre kvadrant og eksponenten `2` sitter i øvre-høyre kvadrant med tom øvre-venstre
    og tom nedre-høyre kvadrant! Returnerer f.eks. `'x^{2}'` hvis bekreftet, ellers None.
    """
    if cv2 is None or gray_patch is None or mask_patch is None or mask_patch.size == 0:
        return None
    fg = mask_patch > 0
    h, w = fg.shape[:2]
    if h < 12 or w < 12:
        return None

    # Sjekk diagonalt trappemønster: øvre-venstre og nedre-høyre er tomme; nedre-venstre og øvre-høyre har blekk!
    tl = float(fg[: max(1, int(h * 0.40)), : max(1, int(w * 0.44))].mean())
    br = float(fg[min(h - 1, int(h * 0.60)):, min(w - 1, int(w * 0.56)):].mean())
    bl = float(fg[min(h - 1, int(h * 0.48)):, : max(1, int(w * 0.56))].mean())
    tr = float(fg[: max(1, int(h * 0.52)), min(w - 1, int(w * 0.52)):].mean())
    if tl > 0.08 or br > 0.08 or bl < 0.25 or tr < 0.22:
        return None

    # Finn eksakt splitt ved å stramme blekkterskelen litt (bryter 1-piksels anti-alias-bro mellom `x` og `2`!)
    bg_val = float(np.percentile(gray_patch, 92))
    fg_val = float(np.percentile(gray_patch, 5))
    if bg_val - fg_val < 20.0:
        return None

    base_rect = None
    top_rect = None
    for frac in (0.48, 0.56, 0.64):
        thr = bg_val - (bg_val - fg_val) * frac
        tight = (gray_patch < thr).astype(np.uint8) * 255
        nl, _, st, _ = cv2.connectedComponentsWithStats(tight, connectivity=8)
        bl_ccs = []
        tr_ccs = []
        for i in range(1, nl):
            lx, ly, lw, lh, area = [int(st[i, k]) for k in range(5)]
            if area < 3:
                continue
            cx = lx + 0.5 * lw
            cy = ly + 0.5 * lh
            if cx <= w * 0.58 and cy >= h * 0.45:
                bl_ccs.append((lx, ly, lx + lw, ly + lh))
            elif cx >= w * 0.50 and cy <= h * 0.58:
                tr_ccs.append((lx, ly, lx + lw, ly + lh))
        if bl_ccs and tr_ccs:
            base_rect = (
                min(c[0] for c in bl_ccs),
                min(c[1] for c in bl_ccs),
                max(c[2] for c in bl_ccs),
                max(c[3] for c in bl_ccs),
            )
            top_rect = (
                min(c[0] for c in tr_ccs),
                min(c[1] for c in tr_ccs),
                max(c[2] for c in tr_ccs),
                max(c[3] for c in tr_ccs),
            )
            break

    if base_rect is None or top_rect is None:
        return None

    bx0, by0, bx1, by1 = base_rect
    tx0, ty0, tx1, ty1 = top_rect
    b_mask = mask_patch[by0:by1, bx0:bx1]
    t_mask = mask_patch[ty0:ty1, tx0:tx1]

    # Gjenkjenn nedre-venstre base (`x`, `t`, `y`, ...) og øvre-høyre eksponent (`2`, `3`, `n`, ...)
    b_txt = ""
    if _is_italic_math_x_crop(b_mask):
        b_txt = "x"
    else:
        bcrop = _prep_crop_for_rapid_recognizer(gray_patch, bx0, by0, bx1, by1)
        try:
            brec, _ = engine.text_recognizer([bcrop])
            br_t, br_s = brec[0] if brec else ("", 0.0)
        except Exception:
            br_t, br_s = "", 0.0
        b_txt = _recognize_small_math_crop_fallback(br_t, float(br_s or 0.0), b_mask, clf, prefer_digits=False).strip(".,;:'\"`")
        if b_txt in ("c", "C") and _is_italic_math_x_crop(b_mask):
            b_txt = "x"

    tcrop = _prep_crop_for_rapid_recognizer(gray_patch, tx0, ty0, tx1, ty1)
    try:
        trec, _ = engine.text_recognizer([tcrop])
        tr_t, tr_s = trec[0] if trec else ("", 0.0)
    except Exception:
        tr_t, tr_s = "", 0.0
    t_txt = _recognize_small_math_crop_fallback(tr_t, float(tr_s or 0.0), t_mask, clf, prefer_digits=True).strip(".,;:'\"`")

    if b_txt and t_txt and re.match(r"^[A-Za-z0-9]+$", b_txt) and re.match(r"^[+\-−]?[A-Za-z0-9]+$", t_txt):
        t_fmt = t_txt if len(t_txt) == 1 else f"{{{t_txt}}}"
        return f"{b_txt}^{t_fmt}"
    return None


def _parse_math_segment_ccs(
    seg_ccs: List[Tuple[int, dict]],
    gray: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    engine,
    clf: MathSymbolClassifier,
    scale: float,
    ref_h_prep: float,
    eq_cy: float,
    eq_bot: float,
    is_lhs_before_first_op: bool = False,
) -> Tuple[str, set]:
    """
    Parser ett horisontalt segment av en display-ligning (før, mellom eller etter store operatorer)
    i streng venstre-til-høyre rekkefølge med full støtte for flerdimensjonal kalkulus:
      - Stablede partielle brøker (`\\frac{\\partial Q}{\\partial x}`, `\\frac{\\partial P}{\\partial y}`)
      - Likhetstegn `=`, midtstilt prikkprodukt `\\cdot`, kryssprodukt `\\times`, `+`, `-`, `,`
      - Parenteser/klammer/normer `( ) [ ] { } | \\|`
      - Overliggende vektorpiler/enhetsvektorer (`\\vec{F}`, `\\vec{r}`, `\\vec{S}`, `\\hat{n}`, `\\hat{i}`, `\\bar{x}`)
      - Operatorer & greske symboler (`\\nabla`, `\\partial`, `\\Delta`, `\\infty`, `\\rho`, `\\theta`, `\\varphi`, `\\Omega`, ...)
      - Eksponenter inkl. nøstede eksponenter (`e^{x^2}`, `\\nabla^2`, `x^2`) og indekser (`F_1`, `D_u`)
      - Differensialer (`\\, dx`, `\\, dy`, `\\, dz`, `\\, dV`, `\\, dS`, `\\, dA`, `\\, dr`, `\\, d\\vec{r}`, `\\, d\\vec{S}`)
    """
    if not seg_ccs:
        return "", set()

    ordered = sorted(seg_ccs, key=lambda item: item[1]["x0"])
    used_cis = set()
    # structural tokens: dict with x0, y0, x1, y1, kind, text
    struct_tokens: List[dict] = []

    # 1. Finn stablede brøker inni segmentet (f.eks. `\frac{\partial Q}{\partial x}` i Greens teorem!)
    bar_max_h = max(6, int(round(ref_h_prep * 0.26)))
    bar_min_w = max(10, int(round(ref_h_prep * 0.35)))
    bar_cands = [
        (ci, c) for ci, c in ordered
        if c["h"] <= bar_max_h
        and c["w"] >= bar_min_w
        and (float(c["w"]) / max(1.0, float(c["h"]))) >= 2.2
        and c["fill"] >= 0.65
        and abs(c["cy"] - eq_cy) <= ref_h_prep * 1.1
    ]
    # Utelukk parallelle `=`-streker fra brøkstrek-kandidater
    eq_bar_cis = set()
    for i in range(len(bar_cands)):
        ci_a, ca = bar_cands[i]
        if ci_a in eq_bar_cis:
            continue
        for j in range(i + 1, len(bar_cands)):
            ci_b, cb = bar_cands[j]
            if ci_b in eq_bar_cis:
                continue
            if abs(ca["cx"] - cb["cx"]) <= max(4.0, ca["w"] * 0.25) and abs(ca["w"] - cb["w"]) <= max(4.0, ca["w"] * 0.25):
                ux0, uy0 = min(ca["x0"], cb["x0"]), min(ca["y0"], cb["y0"])
                ux1, uy1 = max(ca["x1"], cb["x1"]), max(ca["y1"], cb["y1"])
                if _is_equals_sign_crop(mask[uy0:uy1, ux0:ux1]):
                    eq_bar_cis.add(ci_a)
                    eq_bar_cis.add(ci_b)
                    used_cis.add(ci_a)
                    used_cis.add(ci_b)
                    struct_tokens.append({"x0": ux0, "y0": uy0, "x1": ux1, "y1": uy1, "kind": "eq", "text": "="})
                    break

    frac_bars = [(ci, c) for ci, c in bar_cands if ci not in eq_bar_cis]
    frac_bars.sort(key=lambda item: -item[1]["w"])
    for ci_bar, bar in frac_bars:
        if ci_bar in used_cis:
            continue
        x_tol = max(4.0, bar["h"] * 1.0)
        y_gap_max = max(12.0, ref_h_prep * 0.85)
        num_items = []
        den_items = []
        for ci, c in ordered:
            if ci == ci_bar or ci in used_cis:
                continue
            ov_x = min(c["x1"], bar["x1"] + x_tol) - max(c["x0"], bar["x0"] - x_tol)
            if ov_x < c["w"] * 0.50:
                continue
            if c["x0"] < bar["x0"] - max(6.0, bar["w"] * 0.25) or c["x1"] > bar["x1"] + max(6.0, bar["w"] * 0.25):
                continue
            if c["y1"] <= bar["y0"] + 2 and (bar["y0"] - c["y1"]) <= y_gap_max:
                num_items.append((ci, c))
            elif c["y0"] >= bar["y1"] - 2 and (c["y0"] - bar["y1"]) <= y_gap_max:
                den_items.append((ci, c))
        if not num_items or not den_items:
            continue
        ny0 = min(c["y0"] for _, c in num_items)
        ny1 = max(c["y1"] for _, c in num_items)
        dy0 = min(c["y0"] for _, c in den_items)
        dy1 = max(c["y1"] for _, c in den_items)
        if (ny1 - ny0) < max(7, int(bar["h"] * 1.8)) or (dy1 - dy0) < max(7, int(bar["h"] * 1.8)):
            continue
        num_txt = _recognize_math_expression_ccs(
            [c for _, c in num_items], gray, mask, engine, clf, max(10.0, float(ny1 - ny0)), prefer_digits=False
        )
        den_txt = _recognize_math_expression_ccs(
            [c for _, c in den_items], gray, mask, engine, clf, max(10.0, float(dy1 - dy0)), prefer_digits=False
        )
        if not num_txt or not den_txt:
            continue
        used_cis.add(ci_bar)
        for ci, _ in num_items:
            used_cis.add(ci)
        for ci, _ in den_items:
            used_cis.add(ci)
        fx0 = min(bar["x0"], min(c["x0"] for _, c in num_items), min(c["x0"] for _, c in den_items))
        fx1 = max(bar["x1"], max(c["x1"] for _, c in num_items), max(c["x1"] for _, c in den_items))
        struct_tokens.append(
            {
                "x0": fx0,
                "y0": min(bar["y0"], ny0),
                "x1": fx1,
                "y1": max(bar["y1"], dy1),
                "kind": "frac",
                "text": f"\\frac{{{num_txt}}}{{{den_txt}}}",
            }
        )

    # 2. Knytt overliggende vektor-aksenter (`\vec{F}`, `\vec{r}`, `\hat{n}`, `\bar{x}`) til sine base-CCs
    accent_map: Dict[int, str] = {}
    rem_after_frac = [(ci, c) for ci, c in ordered if ci not in used_cis]
    for ci_a, ca in rem_after_frac:
        if ci_a in used_cis:
            continue
        if ca["h"] > ref_h_prep * 0.55 or ca["cy"] >= eq_bot - ref_h_prep * 0.30:
            continue
        best_base = None
        best_score = -1e9
        for ci_b, cb in rem_after_frac:
            if ci_b == ci_a or ci_b in used_cis or ci_b in accent_map:
                continue
            if cb["h"] < ref_h_prep * 0.35 or cb["y0"] < ca["y1"] - 3:
                continue
            gap_y = cb["y0"] - ca["y1"]
            if gap_y > ref_h_prep * 0.55:
                continue
            ov_x = min(ca["x1"], cb["x1"]) - max(ca["x0"], cb["x0"])
            if ov_x < min(ca["w"], cb["w"]) * 0.25:
                continue
            # Fest ALDRI vektorpil på en parentes `(`/`)`/`[`/`]`!
            if cb["h"] >= ref_h_prep * 0.72 and cb["w"] <= cb["h"] * 0.48:
                sub_cb = (labels[cb["y0"]:cb["y1"], cb["x0"]:cb["x1"]] == cb["label"]).astype(np.uint8) * 255
                if _classify_delimiter_crop(sub_cb) in ("(", ")", "[", "]", "{", "}"):
                    continue
            sc_b = float(ov_x) / max(1.0, float(min(ca["w"], cb["w"]))) - 0.04 * float(gap_y)
            if sc_b > best_score:
                best_score = sc_b
                best_base = (ci_b, cb)
        if best_base is not None:
            ci_b, cb = best_base
            acc_sub = (labels[ca["y0"]:ca["y1"], ca["x0"]:ca["x1"]] == ca["label"]).astype(np.uint8) * 255
            acc = _classify_overhead_accent(acc_sub, cb["w"], cb["h"])
            if acc is not None:
                accent_map[ci_b] = acc
                used_cis.add(ci_a)

    # 3. Oppdag parenteser/klammer/normer (`(`, `)`, `[`, `]`, `{`, `}`, `|`, `\|`)
    delim_cands = []
    for ci, c in ordered:
        if ci in used_cis or ci in accent_map:
            continue
        if c["h"] >= ref_h_prep * 0.72 and c["w"] <= c["h"] * 0.52:
            sub_c = (labels[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255
            d_ch = _classify_delimiter_crop(sub_c)
            if d_ch is not None:
                # Ikke gjør en enslig `I` før `=` om til `|` på venstresiden av et integral!
                if d_ch == "|" and is_lhs_before_first_op and any(t["kind"] == "eq" and t["x0"] > c["x1"] for t in struct_tokens):
                    continue
                delim_cands.append((ci, c, d_ch))

    d_idx = 0
    while d_idx < len(delim_cands):
        ci_d, cd, d_ch = delim_cands[d_idx]
        if (
            d_ch == "|"
            and d_idx + 1 < len(delim_cands)
            and delim_cands[d_idx + 1][2] == "|"
            and (delim_cands[d_idx + 1][1]["x0"] - cd["x1"]) <= ref_h_prep * 0.28
            and abs(delim_cands[d_idx + 1][1]["cy"] - cd["cy"]) <= cd["h"] * 0.20
        ):
            ci_d2, cd2, _ = delim_cands[d_idx + 1]
            used_cis.add(ci_d)
            used_cis.add(ci_d2)
            struct_tokens.append(
                {
                    "x0": min(cd["x0"], cd2["x0"]),
                    "y0": min(cd["y0"], cd2["y0"]),
                    "x1": max(cd["x1"], cd2["x1"]),
                    "y1": max(cd["y1"], cd2["y1"]),
                    "kind": "delim",
                    "text": r"\|",
                }
            )
            d_idx += 2
            continue
        used_cis.add(ci_d)
        struct_tokens.append(
            {
                "x0": cd["x0"],
                "y0": cd["y0"],
                "x1": cd["x1"],
                "y1": cd["y1"],
                "kind": "delim",
                "text": d_ch,
            }
        )
        d_idx += 1

    # 4. Bygg en samlet venstre-til-høyre strøm av strukturelle tokens og gjenværende CCs
    stream: List[dict] = []
    for st in struct_tokens:
        stream.append({"is_struct": True, **st})
    for ci, c in ordered:
        if ci not in used_cis:
            stream.append({"is_struct": False, "ci": ci, "c": c, "x0": c["x0"], "x1": c["x1"], "y0": c["y0"], "y1": c["y1"]})
    stream.sort(key=lambda item: item["x0"])

    # Flerdimensjonale symboler og HELE det greske mattealfabetet som skal gjenkjennes direkte som enkelt-CCs i integrander
    seg_math_syms = {
        "∇", "∂", "×", "∞", "±", "∓", "≤", "≥", "≠", "≈", "≡", "∈", "∉", "ℝ", "ℤ", "ℕ", "ℂ", "→",
    } | ALL_GREEK_SYMBOLS

    def _classify_cc_as_math(ci_m: int, cm_dict: dict, prev_tok: Optional[str]) -> Optional[str]:
        if ci_m in accent_map:
            return None
        sub_m = (labels[cm_dict["y0"]:cm_dict["y1"], cm_dict["x0"]:cm_dict["x1"]] == cm_dict["label"]).astype(np.uint8) * 255
        # Etter `d` i f.eks. `dx` eller inni `(x, y, z)` må vi ikke forveksle kursiv `x` med kryssprodukt `×`!
        in_cross_ctx = prev_tok in (r"\nabla", r"\mathbf{u}", r"\mathbf{v}", r"\vec{u}", r"\vec{v}", r"\vec{F}", r"\vec{r}") or (
            prev_tok is not None and (prev_tok.startswith("\\vec{") or prev_tok.startswith("\\hat{") or (len(prev_tok) == 1 and prev_tok.isupper()))
        )
        allowed = seg_math_syms if in_cross_ctx else (seg_math_syms - {"×"})
        res = clf.classify(
            sub_m,
            allowed_symbols=allowed,
            min_score=0.68 if in_cross_ctx else 0.74,
            min_margin=0.025 if in_cross_ctx else 0.048,
            in_math_context=True,
        )
        if res is not None:
            sym = res[0]
            if sym == "×" and _is_italic_math_x_crop(sub_m) and not in_cross_ctx:
                return None
            return _math_sym_to_latex(sym)
        return None

    # Estimer lokal tekst-midtlinje for prikkprodukt `·` (mer presis enn sentrum av et 60pt integraltegn!)
    text_cy = eq_bot - ref_h_prep * 0.45

    def _is_baseline_punct_cc(c_p: dict, sub_p: np.ndarray, prev_tok_p: Optional[str] = None) -> bool:
        if c_p["h"] > ref_h_prep * 0.48 or c_p["w"] > ref_h_prep * 0.36:
            return False
        after_frac = prev_tok_p is not None and prev_tok_p.startswith("\\frac{")
        if after_frac:
            # Komma mellom brøker i f.eks. `(\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})`
            if float(c_p["cy"]) < eq_cy - ref_h_prep * 0.20:
                return False
        else:
            if float(c_p["y1"]) < eq_bot - ref_h_prep * 0.16 or float(c_p["y0"]) < eq_bot - ref_h_prep * 0.36:
                return False
        p_holes, _ = _count_holes_and_ccs(sub_p)
        return p_holes == 0

    def _is_special_cc(item: dict, prev_tok: Optional[str]) -> bool:
        if item["is_struct"]:
            return True
        c = item["c"]
        ci = item["ci"]
        if ci in accent_map:
            return True
        if _is_centered_cdot_cc(c, text_cy, eq_bot, ref_h_prep) or _is_centered_cdot_cc(c, eq_cy, eq_bot, ref_h_prep):
            return True
        if c["h"] <= max(6, int(ref_h_prep * 0.25)) and (float(c["w"]) / max(1.0, float(c["h"]))) >= 1.9 and c["fill"] >= 0.56:
            return True
        sub_m = (labels[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255
        if _is_plus_sign_crop(sub_m):
            return True
        if _is_baseline_punct_cc(c, sub_m, prev_tok):
            return True
        if float(c["y1"]) <= eq_bot - ref_h_prep * 0.22:
            return True
        if _classify_cc_as_math(ci, c, prev_tok) is not None:
            return True
        return False

    out_tokens: List[Tuple[str, float, float, float]] = []  # (latex_tok, x0, x1, h)
    s_i = 0
    while s_i < len(stream):
        it = stream[s_i]
        prev_t = out_tokens[-1][0] if out_tokens else None

        if it["is_struct"]:
            out_tokens.append((it["text"], float(it["x0"]), float(it["x1"]), float(it["y1"] - it["y0"])))
            s_i += 1
            continue

        ci_c = it["ci"]
        c = it["c"]
        used_cis.add(ci_c)

        # A. Midtstilt prikkprodukt (`\cdot`) — SJEKK ALLTID FØR eksponent så `·` aldri blir `^.`!
        if _is_centered_cdot_cc(c, text_cy, eq_bot, ref_h_prep) or _is_centered_cdot_cc(c, eq_cy, eq_bot, ref_h_prep):
            out_tokens.append((r"\cdot", float(c["x0"]), float(c["x1"]), float(c["h"])))
            s_i += 1
            continue

        # B. Hevet eksponent (`e^{x^2}`, `\nabla^2`, `x^2`, `\|v\|^2`)
        attachable_prev = (
            prev_t is not None
            and prev_t not in ("=", "+", "-", ",", "(", "[", "{", r"\cdot", r"\times", r"\pm", r"\mp")
        )
        is_tiny_dot = c["w"] <= ref_h_prep * 0.36 and c["h"] <= ref_h_prep * 0.36 and c["fill"] >= 0.35
        if attachable_prev and not is_tiny_dot and float(c["y1"]) <= eq_bot - ref_h_prep * 0.22:
            exp_grp = [(ci_c, c)]
            while s_i + 1 < len(stream) and not stream[s_i + 1]["is_struct"]:
                cn = stream[s_i + 1]["c"]
                ci_n = stream[s_i + 1]["ci"]
                if (
                    float(cn["y1"]) <= eq_bot - ref_h_prep * 0.22
                    and float(cn["x0"] - exp_grp[-1][1]["x1"]) <= ref_h_prep * 0.45
                    and not _is_centered_cdot_cc(cn, text_cy, eq_bot, ref_h_prep)
                ):
                    exp_grp.append((ci_n, cn))
                    used_cis.add(ci_n)
                    s_i += 1
                else:
                    break
            ex0 = min(x["x0"] for _, x in exp_grp)
            ey0 = min(x["y0"] for _, x in exp_grp)
            ex1 = max(x["x1"] for _, x in exp_grp)
            ey1 = max(x["y1"] for _, x in exp_grp)
            nested = _try_split_nested_exponent(gray[ey0:ey1, ex0:ex1], mask[ey0:ey1, ex0:ex1], engine, clf)
            if nested:
                pt, px0, _, ph = out_tokens[-1]
                out_tokens[-1] = (f"{pt}^{{{nested}}}", px0, float(ex1), ph)
            else:
                et = _recognize_math_expression_ccs([x for _, x in exp_grp], gray, mask, engine, clf, ref_h_prep, prefer_digits=True)
                if et:
                    et_fmt = et if len(et) == 1 else f"{{{et}}}"
                    pt, px0, _, ph = out_tokens[-1]
                    out_tokens[-1] = (f"{pt}^{et_fmt}", px0, float(ex1), ph)
            s_i += 1
            continue

        # C. Minus / pluss
        if c["h"] <= max(6, int(ref_h_prep * 0.25)) and (float(c["w"]) / max(1.0, float(c["h"]))) >= 1.9 and c["fill"] >= 0.56:
            out_tokens.append(("-", float(c["x0"]), float(c["x1"]), float(c["h"])))
            s_i += 1
            continue
        sub_c = (labels[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255
        if _is_plus_sign_crop(sub_c):
            out_tokens.append(("+", float(c["x0"]), float(c["x1"]), float(c["h"])))
            s_i += 1
            continue

        # D. Komma / punktum på grunnlinjen (strengt liten + 0 hull så vanlig `e` aldri fanges!)
        if _is_baseline_punct_cc(c, sub_c, prev_t):
            out_tokens.append(("," if c["h"] >= c["w"] * 1.05 else ".", float(c["x0"]), float(c["x1"]), float(c["h"])))
            s_i += 1
            continue

        # E. Senket indeks (`F_1`, `D_u`, `x_i`) — aldri rett på en brøk `\frac{...}{...}`!
        if (
            attachable_prev
            and not (prev_t is not None and prev_t.startswith("\\frac{"))
            and c["h"] <= ref_h_prep * 0.72
            and float(c["y0"]) >= text_cy + ref_h_prep * 0.08
            and float(c["y1"]) >= eq_bot + ref_h_prep * 0.08
            and float(c["x0"]) - out_tokens[-1][2] <= ref_h_prep * 0.45
        ):
            sub_grp = [(ci_c, c)]
            while s_i + 1 < len(stream) and not stream[s_i + 1]["is_struct"]:
                cn = stream[s_i + 1]["c"]
                ci_n = stream[s_i + 1]["ci"]
                if cn["h"] <= ref_h_prep * 0.72 and float(cn["y0"]) >= text_cy + ref_h_prep * 0.08 and float(cn["x0"] - sub_grp[-1][1]["x1"]) <= ref_h_prep * 0.35:
                    sub_grp.append((ci_n, cn))
                    used_cis.add(ci_n)
                    s_i += 1
                else:
                    break
            st_txt = _recognize_math_expression_ccs([x for _, x in sub_grp], gray, mask, engine, clf, ref_h_prep, prefer_digits=True)
            if st_txt:
                st_fmt = st_txt if len(st_txt) == 1 else f"{{{st_txt}}}"
                pt, px0, _, ph = out_tokens[-1]
                out_tokens[-1] = (f"{pt}_{st_fmt}", px0, float(sub_grp[-1][1]["x1"]), ph)
            s_i += 1
            continue

        # F. Vektor-/enhetsvektor-aksent (`\vec{F}`, `\vec{r}`, `\vec{S}`, `\hat{n}`, `\hat{i}`, `\bar{x}`)
        if ci_c in accent_map:
            acc = accent_map[ci_c]
            bcrop = _prep_crop_for_rapid_recognizer(gray, c["x0"], c["y0"], c["x1"], c["y1"])
            try:
                brec, _ = engine.text_recognizer([bcrop])
                bt_raw, bsc_raw = brec[0] if brec else ("", 0.0)
            except Exception:
                bt_raw, bsc_raw = "", 0.0
            bt = _recognize_small_math_crop_fallback(bt_raw, float(bsc_raw or 0.0), sub_c, clf, prefer_digits=False).strip(".,;:'\"`")
            if acc == "hat" and bt in ("l", "1", "|", "I"):
                bt = "i"
            if bt:
                if len(bt) == 1 and bt in ("v", "s", "a") and out_tokens and out_tokens[-1][0] == "d" and float(c["h"]) >= out_tokens[-1][3] * 0.84:
                    bt = bt.upper()
                vec_tok = f"\\{acc}{{{bt}}}"
                if out_tokens and out_tokens[-1][0] == "d" and (float(c["x0"]) - out_tokens[-1][2]) <= ref_h_prep * 0.48:
                    _, dx0, _, dh = out_tokens[-1]
                    prev_before_d = out_tokens[-2][0] if len(out_tokens) >= 2 else None
                    pref_d = "d" if prev_before_d == r"\cdot" else "\\, d"
                    out_tokens[-1] = (f"{pref_d}{vec_tok}", dx0, float(c["x1"]), dh)
                else:
                    out_tokens.append((vec_tok, float(c["x0"]), float(c["x1"]), float(c["h"])))
            s_i += 1
            continue

        # G. Mattesymbol (`\nabla`, `\partial`, `\times`, `\Delta`, greske bokstaver ...)
        m_latex = _classify_cc_as_math(ci_c, c, prev_t)
        if m_latex is not None:
            if out_tokens and out_tokens[-1][0] == "d" and m_latex in (r"\theta", r"\varphi", r"\phi", r"\rho", r"\sigma") and (float(c["x0"]) - out_tokens[-1][2]) <= ref_h_prep * 0.45:
                _, dx0, _, dh = out_tokens[-1]
                out_tokens[-1] = (f"\\, d{m_latex}", dx0, float(c["x1"]), dh)
            else:
                out_tokens.append((m_latex, float(c["x0"]), float(c["x1"]), float(c["h"])))
            s_i += 1
            continue

        # H. Vanlig variabel / funksjon / differensial (`e`, `f`, `x`, `y`, `z`, `F`, `P`, `Q`, `dx`, `dy`, `dz`, `dV`, `dS`, `dA`)
        tok_grp = [(ci_c, c)]
        while s_i + 1 < len(stream):
            nxt = stream[s_i + 1]
            if _is_special_cc(nxt, prev_t):
                break
            cn = nxt["c"]
            if float(cn["x0"] - tok_grp[-1][1]["x1"]) > max(2.8 * scale, ref_h_prep * 0.16):
                break
            tok_grp.append((nxt["ci"], cn))
            used_cis.add(nxt["ci"])
            s_i += 1

        tx0 = min(x["x0"] for _, x in tok_grp)
        ty0 = min(x["y0"] for _, x in tok_grp)
        tx1 = max(x["x1"] for _, x in tok_grp)
        ty1 = max(x["y1"] for _, x in tok_grp)
        tok_label_set = {x["label"] for _, x in tok_grp}
        lbl_patch = labels[ty0:ty1, tx0:tx1]
        has_foreign = bool(np.any((lbl_patch > 0) & (~np.isin(lbl_patch, list(tok_label_set)))))
        if has_foreign:
            m_tok = (np.isin(lbl_patch, list(tok_label_set))).astype(np.uint8) * 255
            # Masker ut fremmede nabokomponenter (f.eks. `,` under haler på kursiv `y`) før OCR
            clean_gray = gray.copy()
            foreign_dil = cv2.dilate(((lbl_patch > 0) & (~np.isin(lbl_patch, list(tok_label_set)))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            bg_fill = int(np.percentile(gray[max(0, ty0 - 4):min(gray.shape[0], ty1 + 4), max(0, tx0 - 4):min(gray.shape[1], tx1 + 4)], 92))
            clean_gray[ty0:ty1, tx0:tx1][foreign_dil] = bg_fill
            tcrop = _prep_crop_for_rapid_recognizer(clean_gray, tx0, ty0, tx1, ty1)
        else:
            m_tok = mask[ty0:ty1, tx0:tx1]
            tcrop = _prep_crop_for_rapid_recognizer(gray, tx0, ty0, tx1, ty1)
        try:
            trec, _ = engine.text_recognizer([tcrop])
            tt_raw, tsc_raw = trec[0] if trec else ("", 0.0)
        except Exception:
            tt_raw, tsc_raw = "", 0.0
        tt = unicodedata.normalize("NFKC", str(tt_raw or "")).strip()
        tsc = float(tsc_raw or 0.0)

        # Sjekk sammenslått KaTeX `dx` der kursiv `x` berørte `d`
        if (
            len(tok_grp) == 1
            and (tx1 - tx0) >= (ty1 - ty0) * 1.15
            and tt in ("d", "da", "dc", "cl", "a", "")
        ):
            tok_w = tx1 - tx0
            col_sum = (m_tok > 0).sum(axis=0)
            v_lo = max(1, int(round(tok_w * 0.42)))
            v_hi = min(tok_w - 4, int(round(tok_w * 0.62)))
            cand_splits = []
            if v_hi > v_lo:
                cand_splits.append(tx0 + v_lo + int(np.argmin(col_sum[v_lo:v_hi])) + 1)
            for frac in (0.50, 0.55, 0.59):
                cand_splits.append(tx0 + int(round(tok_w * frac)))
            for split_x in cand_splits:
                if split_x >= tx1 - 5:
                    continue
                right_half = mask[ty0:ty1, split_x:tx1]
                ys_r, xs_r = np.where(right_half > 0)
                if len(xs_r) >= 10:
                    rh_crop = right_half[int(ys_r.min()):int(ys_r.max()) + 1, int(xs_r.min()):int(xs_r.max()) + 1]
                    if _is_italic_math_x_crop(rh_crop):
                        tt = "dx"
                        tsc = 0.90
                        break

        if len(tok_grp) == 1:
            # Hvis PP-OCRv4 returnerer CJK-tegn (f.eks. `蛋` for gresk `Φ`) eller svært lav tillit på en enkelt glyf i en ligning,
            # sjekk ALLTID greske og matematiske symboler før ASCII-reserve!
            if any(_is_cjk_homoglyph(ch) for ch in tt) or not tt or tsc < 0.35:
                m_cjk = clf.classify(
                    m_tok,
                    allowed_symbols=seg_math_syms - {"×"},
                    min_score=0.58,
                    min_margin=0.015,
                    in_math_context=True,
                )
                if m_cjk is not None:
                    out_tokens.append((_math_sym_to_latex(m_cjk[0]), float(tx0), float(tx1), float(ty1 - ty0)))
                    s_i += 1
                    continue
            # Sjekk KaTeX kursiv `z` FØR `x` slik at `I = \iiint_E z dV` aldri blir `x dV` ved lav skalering!
            if tt in ("x", "X", "2", "z", "Z", "c", "C", "") and _is_italic_math_z_crop(m_tok, max(ref_h_prep, 16.0), clf):
                tt = "z"
                tsc = max(tsc, 0.92)
            elif _is_italic_math_x_crop(m_tok) and tt in ("c", "C", "x", "X", ""):
                xz_chk = clf.classify_ascii_char(m_tok, allowed_chars={"x", "z", "Z"}, min_score=0.61)
                if xz_chk is None or xz_chk[0] == "x":
                    tt = "x"
                    tsc = max(tsc, 0.90)

        if not tt or tsc < 0.25:
            tt = _recognize_small_math_crop_fallback(tt, tsc, m_tok, clf, prefer_digits=False).strip(".,;:'\"`")
        if tt in ("c", "C") and len(tok_grp) == 1 and _is_italic_math_x_crop(m_tok):
            tt = "x"

        # Rydd evt. støy-punktum på slutten av enkeltvariabel eller differensial (`x.` -> `x`, `x.,` -> `x,`, `dy.` -> `dy`)
        tt = tt.replace(".,", ",")
        if len(tt) == 2 and tt[0].isalpha() and tt[1] == ".":
            tt = tt[0]
        elif len(tt) == 3 and tt.endswith(".") and tt[:2] in ("dx", "dy", "dz", "dV", "dS", "dA", "ds", "dr", "dt"):
            tt = tt[:2]

        # Splitt sammenslått enkeltvariabel + differensial ved lav skalering (`zdV` / `zdv` -> `z \, dV`)
        m_var_diff = re.match(r"^([xyzf])(d[xyzVSArstuv])$", tt, flags=re.IGNORECASE)
        if m_var_diff and m_var_diff.group(1).islower() and m_var_diff.group(2).startswith("d"):
            v_ch = m_var_diff.group(1)
            d_part = m_var_diff.group(2)
            if d_part in ("dv", "ds", "da") and m_tok.shape[1] >= 16 and m_tok.shape[0] >= 10:
                right_sub_v = m_tok[:, int(m_tok.shape[1] * 0.65):]
                rys_v, _ = np.where(right_sub_v > 0)
                if len(rys_v) >= 6 and float(rys_v.max() - rys_v.min() + 1) >= float(m_tok.shape[0]) * 0.80:
                    d_part = "d" + d_part[1].upper()
            out_tokens.append((v_ch, float(tx0), float(tx0 + (tx1 - tx0) * 0.35), float(ty1 - ty0)))
            out_tokens.append((f"\\, {d_part}", float(tx0 + (tx1 - tx0) * 0.35), float(tx1), float(ty1 - ty0)))
            s_i += 1
            continue

        # Korrekt versal for `dV`, `dS`, `dA` når 2. bokstav har samme versalhøyde som `d` (>= 82 % av d-høyden),
        # både når `d` og `V` er 2 separate CCs OG når skråstilt KaTeX `dV` berører i toppen (1 CC)!
        if tt in ("dv", "ds", "da"):
            if len(tok_grp) == 2:
                d_h_loc = float(tok_grp[0][1]["h"])
                v_h_loc = float(tok_grp[1][1]["h"])
                if v_h_loc >= d_h_loc * 0.82:
                    tt = "d" + tt[1].upper()
            elif len(tok_grp) == 1 and m_tok.shape[1] >= 12 and m_tok.shape[0] >= 10:
                right_sub = m_tok[:, int(m_tok.shape[1] * 0.52):]
                rys_d, _ = np.where(right_sub > 0)
                if len(rys_d) >= 8:
                    rh_span = float(rys_d.max() - rys_d.min() + 1)
                    if rh_span >= float(m_tok.shape[0]) * 0.82:
                        tt = "d" + tt[1].upper()

        # På venstreside før `=` på et integral (`I = ∫...`) leses kursiv `I` ofte som `l`/`|`/`1`
        if is_lhs_before_first_op and not out_tokens and tt in ("l", "|", "1"):
            tt = "I"

        if tt:
            tok_h = float(ty1 - ty0)
            # Kombiner splittet differensial (`d` + `x`/`y`/`z`/`V`/`S`/`A`/`r`/`s`/`t`)
            if (
                out_tokens
                and out_tokens[-1][0] == "d"
                and tt in ("x", "y", "z", "V", "S", "A", "r", "s", "t", "u", "v", "a")
                and (float(tx0) - out_tokens[-1][2]) <= ref_h_prep * 0.45
            ):
                _, dx0, _, dh = out_tokens[-1]
                if tt in ("v", "s", "a") and tok_h >= dh * 0.84:
                    tt = tt.upper()
                prev_before_d = out_tokens[-2][0] if len(out_tokens) >= 2 else None
                pref_d = "d" if prev_before_d == r"\cdot" else "\\, d"
                out_tokens[-1] = (f"{pref_d}{tt}", dx0, float(tx1), dh)
            elif tt in ("dx", "dy", "dz", "dt", "du", "dv", "dr", "ds", "dV", "dS", "dA", "dθ"):
                pref_d = "" if (out_tokens and out_tokens[-1][0] == r"\cdot") else "\\, "
                out_tokens.append((f"{pref_d}{tt}", float(tx0), float(tx1), tok_h))
            else:
                out_tokens.append((tt, float(tx0), float(tx1), tok_h))
        s_i += 1

    # 5. Sett sammen segmentet med ryddige matematiske mellomrom
    if not out_tokens:
        return "", used_cis
    parts: List[str] = []
    for idx_t, (tok, _, _, _) in enumerate(out_tokens):
        if idx_t == 0:
            parts.append(tok)
            continue
        prev = out_tokens[idx_t - 1][0]
        if tok in (",", ".", ")", "]", "}"):
            parts.append(tok)
        elif prev in ("(", "[", "{"):
            parts.append(tok)
        elif tok == "(" and re.match(r"^[A-Za-z]+$", prev) and prev not in ("d",):
            # Funksjonskall som `f(x,y,z)`, `sin(x)` uten luft før `(`
            parts.append(tok)
        else:
            parts.append(" " + tok)

    seg_out = "".join(parts).strip()
    seg_out = re.sub(r"([A-Za-z])\.,", r"\1,", seg_out)
    return seg_out, used_cis


def _detect_display_big_op_equations(
    engine,
    gray: np.ndarray,
    mask: np.ndarray,
    comps: List[dict],
    labels: np.ndarray,
    boxes: List[dict],
    clf: MathSymbolClassifier,
    scale: float,
    border_px: float,
    ref_h_prep: float,
    consumed: set,
) -> int:
    """
    Oppdager hele frittstående display-ligninger med store operatorer i både én- og flerdimensjonal
    kalkulus (`∫`, `∬`, `∭`, `∮`, `∯`, `∰`, `∑`, `∏` — i både skråstilt KaTeX/LaTeX og oppreist
    Cambria Math / Segoe UI Symbol!), inkludert:
      - Itererte dobbelt- og trippelintegraler (`I = \\int_0^1 \\int_0^{1-x} \\int_0^{1-x-y} f(x,y,z) \\, dz \\, dy \\, dx`)
      - Gauss' divergensteorem (`\\iiint_E (\\nabla \\cdot F) \\, dV = \\oiint_{\\partial E} F \\cdot dS`)
      - Stokes' teorem (`\\iint_S (\\nabla \\times F) \\cdot dS = \\oint_{\\partial S} F \\cdot dr`)
      - Greens teorem (`\\oint_C (P \\, dx + Q \\, dy) = \\iint_D (\\frac{\\partial Q}{\\partial x} - \\frac{\\partial P}{\\partial y}) \\, dA`)
      - Lukkede linjeintegraler med vektorpiler (`\\oint_C \\vec{F} \\cdot d\\vec{r}`)
    """
    if cv2 is None or engine is None or not hasattr(engine, "text_recognizer"):
        return 0

    H, W = mask.shape[:2]
    min_op_h = max(32.0 * scale * 0.72, ref_h_prep * 1.65)
    max_op_h = max(180.0 * scale, ref_h_prep * 7.5)

    big_ops = []
    for ci, c in enumerate(comps):
        if ci in consumed:
            continue
        w, h = float(c["w"]), float(c["h"])
        if h < min_op_h or h > max_op_h or w < 5.0:
            continue
        sub = (labels[c["y0"]:c["y1"], c["x0"]:c["x1"]] == c["label"]).astype(np.uint8) * 255
        int_sym = _classify_tall_integral_crop(sub)
        if int_sym is not None:
            big_ops.append({"cis": [ci], "sym": int_sym, **c})
            continue
        # Sjekk også høye `∑`, `∏`, `∮`, `∯`, `∰`, `∬`, `∭`
        if w >= h * 0.32 and w <= h * 1.65:
            res = clf.classify(
                sub,
                allowed_symbols={"∑", "∏", "∮", "∯", "∰", "∬", "∭"},
                min_score=0.70,
                min_margin=0.04,
                in_math_context=True,
                is_tall_operator=True,
            )
            if res is not None:
                big_ops.append({"cis": [ci], "sym": res[0], **c})

    if not big_ops:
        return 0

    # Grupper FØRST alle store operatorer i horisontale rader etter `cy`, sorter deretter hver rad etter `x0`,
    # og splitt kun ved brede tomme spaltehull (> 6.5 * ref_h_prep)! Slik havner ALLE stammer i `∬`/`∭`
    # samt begge sider av `=` (Stokes, Gauss, Green) garantert i samme radgruppe!
    big_ops.sort(key=lambda o: o["cy"])
    raw_rows: List[List[dict]] = []
    for op in big_ops:
        placed = False
        for row in raw_rows:
            row_cy = _median([r["cy"] for r in row])
            row_h = max(r["h"] for r in row)
            if abs(op["cy"] - row_cy) <= max(op["h"], row_h) * 0.42:
                row.append(op)
                placed = True
                break
        if not placed:
            raw_rows.append([op])

    op_groups: List[List[dict]] = []
    for row in raw_rows:
        row.sort(key=lambda o: o["x0"])
        cur_grp = [row[0]]
        for op in row[1:]:
            ref_op = cur_grp[-1]
            gap_x = float(op["x0"] - ref_op["x1"])
            if gap_x <= max(ref_h_prep * 26.0, op["h"] * 12.0):
                row_y0 = min(op["y0"], ref_op["y0"]) - ref_h_prep * 0.4
                row_y1 = max(op["y1"], ref_op["y1"]) + ref_h_prep * 0.4
                mid_xs = sorted(
                    [ref_op["x1"]]
                    + [c_b["x0"] for c_b in comps if row_y0 <= c_b["cy"] <= row_y1 and ref_op["x1"] <= c_b["cx"] <= op["x0"]]
                    + [op["x0"]]
                )
                max_void = 0.0
                for k_m in range(len(mid_xs) - 1):
                    max_void = max(max_void, float(mid_xs[k_m + 1] - mid_xs[k_m]))
                if max_void <= max(ref_h_prep * 6.5, op["h"] * 3.0):
                    cur_grp.append(op)
                    continue
            op_groups.append(cur_grp)
            cur_grp = [op]
        op_groups.append(cur_grp)

    ALL_INT_SYMS = {"∫", "∬", "∭", "∮", "∯", "∰"}
    OP_TO_LATEX = {
        "∫": r"\int",
        "∬": r"\iint",
        "∭": r"\iiint",
        "∮": r"\oint",
        "∯": r"\oiint",
        "∰": r"\oiiint",
        "∑": r"\sum",
        "∏": r"\prod",
    }

    eqs_found = 0
    for grp in op_groups:
        grp.sort(key=lambda o: o["x0"])
        grp_y0 = min(o["y0"] for o in grp)
        grp_y1 = max(o["y1"] for o in grp)
        grp_h = float(grp_y1 - grp_y0)
        grp_cy = 0.5 * (grp_y0 + grp_y1)
        band_y0 = max(0, int(grp_y0 - ref_h_prep * 1.15))
        band_y1 = min(H, int(grp_y1 + ref_h_prep * 1.25))

        # Utsett til gammel 2D-pipeline KUN dersom linjen har kvadratrot `√` (eller `∑` + brøkstrek),
        # slik at eksisterende `∑_{n=1}^{∞} \frac{1}{n^2} = ∫_{0}^{∞} √(X+1) dx` bevares 100 %,
        # mens Greens teorem (`\oint_C ... = \iint_D (\frac{\partial Q}{\partial x} - ...)`) håndteres her!
        has_root_on_line = any(
            abs(b["center_y"] - (grp_cy - border_px) / scale) <= (grp_h / scale) * 0.85
            and ("√" in b["text"] or "\\sqrt" in b["text"])
            for b in boxes
        )
        has_sum_op = any(o["sym"] in ("∑", "∏") for o in grp)
        has_raw_root = False
        has_raw_frac = False
        for c_chk in comps:
            if c_chk["cy"] < band_y0 or c_chk["cy"] > band_y1:
                continue
            if c_chk["h"] >= ref_h_prep * 0.95 and c_chk["w"] >= c_chk["h"] * 0.85 and c_chk["fill"] <= 0.30:
                # Verifiser at dette faktisk har en horisontal topp-overstrek som et rottegn `√` (ikke et vidt integral)
                sub_r = (labels[c_chk["y0"]:c_chk["y1"], c_chk["x0"]:c_chk["x1"]] == c_chk["label"]).astype(np.uint8) * 255
                top_strip = sub_r[: max(2, int(c_chk["h"] * 0.16)), int(c_chk["w"] * 0.25):]
                if top_strip.size > 0 and float((top_strip > 0).any(axis=0).mean()) >= 0.72:
                    has_raw_root = True
                    break
            if has_sum_op and c_chk["w"] >= ref_h_prep * 1.1 and c_chk["h"] <= max(6, ref_h_prep * 0.25) and c_chk["fill"] >= 0.65:
                if not any(
                    o2 is not c_chk
                    and abs(o2["cx"] - c_chk["cx"]) <= 4
                    and abs(o2["w"] - c_chk["w"]) <= 4
                    and 1 <= abs(o2["cy"] - c_chk["cy"]) <= 12
                    for o2 in comps
                ):
                    has_raw_frac = True

        if has_root_on_line or has_raw_root or (has_sum_op and has_raw_frac):
            for op in grp:
                ox0 = (op["x0"] - border_px) / scale
                oy0 = (op["y0"] - border_px) / scale
                ox1 = (op["x1"] - border_px) / scale
                oy1 = (op["y1"] - border_px) / scale
                if not any(_overlap_ratio_xy(b, _make_box(ox0, oy0, ox1, oy1, op["sym"], 0.94)) > 0.35 for b in boxes):
                    boxes.append(_make_box(ox0, oy0, ox1, oy1, op["sym"], 0.94))
                for ci_o in op["cis"]:
                    consumed.add(ci_o)
            eqs_found += len(grp)
            continue

        # Samle alle komponenter i display-båndet
        op_cis = {ci_o for o in grp for ci_o in o["cis"]}
        band_ccs = [
            (ci, c) for ci, c in enumerate(comps)
            if ci not in consumed
            and ci not in op_cis
            and band_y0 <= c["cy"] <= band_y1
            and (grp[0]["x0"] - ref_h_prep * 6.0) <= c["cx"] <= (grp[-1]["x1"] + ref_h_prep * 18.0)
        ]

        # 1. Slå sammen tette nabostilte `∫` UTEN grenser mellom dem til `∬` / `∭` (f.eks. `∭_E`, `∬_S`),
        #    men BEHOLD separate itererte integraler (`\int_0^1 \int_0^{1-x} \int_0^{1-x-y}`)!
        merged_grp: List[dict] = []
        g_i = 0
        while g_i < len(grp):
            cur = dict(grp[g_i])
            cur["cis"] = list(cur["cis"])
            int_count = {"∫": 1, "∬": 2, "∭": 3}.get(cur["sym"], 0)
            if int_count in (1, 2):
                while g_i + 1 < len(grp) and int_count < 3:
                    nxt = grp[g_i + 1]
                    nxt_cnt = {"∫": 1, "∬": 2}.get(nxt["sym"], 0)
                    if nxt_cnt == 0 or int_count + nxt_cnt > 3:
                        break
                    gap_x = float(nxt["x0"] - cur["x1"])
                    # Sjekk at ingen grense-CC ligger horisontalt mellom cur og nxt (over hele topp-/bunngrensebåndet!)
                    has_between = any(
                        (cur["x1"] - 2.0) <= c_b["cx"] <= (nxt["x0"] + 2.0)
                        and (cur["y0"] - ref_h_prep * 0.90) <= c_b["cy"] <= (cur["y1"] + ref_h_prep * 0.90)
                        for _, c_b in band_ccs
                    )
                    if -cur["w"] * 0.55 <= gap_x <= max(cur["w"] * 0.30, ref_h_prep * 0.28) and not has_between:
                        int_count += nxt_cnt
                        cur["sym"] = "∬" if int_count == 2 else "∭"
                        cur["cis"].extend(nxt["cis"])
                        cur["x0"] = min(cur["x0"], nxt["x0"])
                        cur["y0"] = min(cur["y0"], nxt["y0"])
                        cur["x1"] = max(cur["x1"], nxt["x1"])
                        cur["y1"] = max(cur["y1"], nxt["y1"])
                        cur["w"] = cur["x1"] - cur["x0"]
                        cur["h"] = cur["y1"] - cur["y0"]
                        cur["cx"] = 0.5 * (cur["x0"] + cur["x1"])
                        cur["cy"] = 0.5 * (cur["y0"] + cur["y1"])
                        g_i += 1
                    else:
                        break
            merged_grp.append(cur)
            g_i += 1
        grp = merged_grp

        used_eq_cis = set(op_cis)
        full_x0 = grp[0]["x0"]
        full_x1 = grp[-1]["x1"]
        full_y0 = grp_y0
        full_y1 = grp_y1

        # Estimer hoved-grunnlinje på integrander/uttrykk i båndet
        mid_bots = [
            float(c["y1"]) for _, c in band_ccs
            if abs(c["cy"] - grp_cy) <= grp_h * 0.24
            and ref_h_prep * 0.38 <= c["h"] <= grp_h * 0.68
        ]
        eq_bot = float(_median(mid_bots)) if mid_bots else (grp_cy + ref_h_prep * 0.25)

        # 2. Finn grenser og integrasjonsområder (`_0^1`, `_0^{1-x-y}`, `_E`, `_S`, `_{\partial S}`, `_{\partial E}`, `_C`, `_D`)
        op_strs: List[str] = []
        op_spans: List[Tuple[float, float]] = []  # (x0, x1 inkl. grenser) for ren segmentering
        for oi, op in enumerate(grp):
            next_op_x0 = float(grp[oi + 1]["x0"]) if (oi + 1 < len(grp)) else 1e9
            is_int = op["sym"] in ALL_INT_SYMS

            # Finn X-starten til første hoved-integrandtegn på midtlinjen etter denne operatoren
            # (må ligge i vertikal midtsone av operatoren så verken øvre/nedre grense eller `f(x,y,z)` misforstås!)
            integrand_start_x = next_op_x0
            mid_right = [
                float(c["x0"]) for ci_m, c in band_ccs
                if ci_m not in used_eq_cis
                and c["x0"] >= op["x1"] + 1
                and c["x0"] < next_op_x0
                and abs(c["cy"] - grp_cy) <= grp_h * 0.36
                and (c["y0"] >= op["y0"] + op["h"] * 0.22 or c["h"] >= op["h"] * 0.56)
                and c["y0"] < op["y1"] - op["h"] * 0.16
                and c["y1"] > op["y0"] + op["h"] * 0.22
                and c["h"] >= ref_h_prep * 0.34
            ]
            if mid_right:
                integrand_start_x = min(integrand_start_x, min(mid_right))

            sup_ccs: List[Tuple[int, dict]] = []
            sub_ccs: List[Tuple[int, dict]] = []

            if is_int:
                sub_max_cy = op["y1"] + max(ref_h_prep * 1.15, op["h"] * 0.44)
                # A. Direkte under / direkte over operatoren (`\iiint\limits_E`, `\oiint\limits_{\partial E}`, `\oint_{\partial S}`)
                for ci, c in band_ccs:
                    if ci in used_eq_cis or c["h"] > op["h"] * 0.54:
                        continue
                    # Direkte under operatoren (kan ligge rett under `x0..x1`, også om integranden starter nær `x1`!)
                    if (
                        (op["x0"] - ref_h_prep * 0.55) <= c["cx"] <= min(integrand_start_x - 1.0 if c["y0"] < op["y1"] - 2 else op["x1"] + ref_h_prep * 0.85, next_op_x0 - 1.0)
                        and c["y0"] >= op["y1"] - op["h"] * 0.28
                        and c["cy"] <= sub_max_cy
                    ):
                        # Krev at hvis den starter til høyre for op["x1"] må den være før integranden eller tydelig under eq_bot
                        if c["cx"] <= op["x1"] + ref_h_prep * 0.95 or c["cx"] < integrand_start_x:
                            if c["x0"] < integrand_start_x - 1.0 or c["y0"] >= op["y1"] - 3:
                                sub_ccs.append((ci, c))
                    elif (
                        (op["x0"] + op["w"] * 0.12) <= c["cx"] < min(integrand_start_x - 1.0, op["x1"] + ref_h_prep * 1.15)
                        and (op["y0"] - max(ref_h_prep * 0.75, op["h"] * 0.30)) <= c["cy"] <= (op["y0"] + op["h"] * 0.28)
                    ):
                        sup_ccs.append((ci, c))

                # B. Utvid fler-tegns grenser horisontalt (f.eks. `1-x`, `1-x-y`, `2\pi`, `-\infty`, `\partial S`, `\partial E`)
                #    men ALLTID strengt til venstre for `integrand_start_x` og `next_op_x0`!
                def _grow_limit_ccs(seed_list: List[Tuple[int, dict]], is_upper: bool) -> List[Tuple[int, dict]]:
                    if not seed_list:
                        return seed_list
                    seed_ids = {ci_s for ci_s, _ in seed_list}
                    changed = True
                    while changed:
                        changed = False
                        cur_x1 = max(c_s["x1"] for _, c_s in seed_list)
                        cur_x0 = min(c_s["x0"] for _, c_s in seed_list)
                        for ci_g, cg in band_ccs:
                            if ci_g in used_eq_cis or ci_g in seed_ids or cg["h"] > op["h"] * 0.54:
                                continue
                            if cg["x0"] >= min(integrand_start_x - 1.0, next_op_x0 - 1.0):
                                continue
                            if is_upper:
                                y_ok = (op["y0"] - max(ref_h_prep * 0.75, op["h"] * 0.30)) <= cg["cy"] <= (op["y0"] + op["h"] * 0.38) and cg["y0"] <= (op["y0"] + op["h"] * 0.24)
                            else:
                                y_ok = (op["y1"] - op["h"] * 0.30) <= cg["cy"] <= sub_max_cy
                            if not y_ok:
                                continue
                            # Koble tett høyre eller venstre nabo innen rimelig grensebredde (støtter lange grenser som `1-x-y`!)
                            right_ok = 0.0 <= float(cg["x0"] - cur_x1) <= ref_h_prep * 0.90 and (cg["x1"] - op["x1"]) <= max(ref_h_prep * 6.5, op["h"] * 1.8)
                            left_ok = 0.0 <= float(cur_x0 - cg["x1"]) <= ref_h_prep * 0.65 and cg["x0"] >= op["x0"] - ref_h_prep * 0.65
                            if right_ok or left_ok:
                                seed_list.append((ci_g, cg))
                                seed_ids.add(ci_g)
                                changed = True
                    return seed_list

                sup_ccs = _grow_limit_ccs(sup_ccs, is_upper=True)
                sub_ccs = _grow_limit_ccs(sub_ccs, is_upper=False)
            else:
                for ci, c in band_ccs:
                    if ci in used_eq_cis or c["h"] > op["h"] * 0.54:
                        continue
                    if abs(c["cx"] - op["cx"]) > max(op["w"] * 1.15, ref_h_prep * 1.6):
                        continue
                    if c["y1"] <= op["y0"] + op["h"] * 0.25 and (op["y0"] - c["y1"]) <= ref_h_prep * 1.0:
                        sup_ccs.append((ci, c))
                    elif c["y0"] >= op["y1"] - op["h"] * 0.25 and (c["y0"] - op["y1"]) <= ref_h_prep * 1.0:
                        sub_ccs.append((ci, c))

            def _rec_limit(lim_ccs: List[Tuple[int, dict]], is_domain_only: bool = False) -> Tuple[str, float, float]:
                if not lim_ccs:
                    return "", float(op["x0"]), float(op["x1"])
                nonlocal full_x0, full_x1, full_y0, full_y1
                lim_ccs.sort(key=lambda item: item[1]["x0"])
                lx0 = min(c["x0"] for _, c in lim_ccs)
                ly0 = min(c["y0"] for _, c in lim_ccs)
                lx1 = max(c["x1"] for _, c in lim_ccs)
                ly1 = max(c["y1"] for _, c in lim_ccs)
                full_x0 = min(full_x0, lx0)
                full_x1 = max(full_x1, lx1)
                full_y0 = min(full_y0, ly0)
                full_y1 = max(full_y1, ly1)
                for ci_l, _ in lim_ccs:
                    used_eq_cis.add(ci_l)
                txt_l = _recognize_math_expression_ccs(
                    [c for _, c in lim_ccs],
                    gray,
                    mask,
                    engine,
                    clf,
                    ref_h_prep,
                    prefer_digits=(len(lim_ccs) == 1 and not is_domain_only),
                    is_domain_only=is_domain_only,
                )
                # Enkelt-bokstavs områdenavn under område-/kurveintegral (`\oint_C`, `\iint_S`, `\iint_D`, `\iiint_E`)
                if is_domain_only and len(txt_l) == 1 and txt_l in ("c", "s", "d", "e", "r", "v"):
                    txt_l = txt_l.upper()
                return txt_l, float(lx0), float(lx1)

            is_domain_sub = is_int and not sup_ccs
            sub_t, sub_x0, sub_x1 = _rec_limit(sub_ccs, is_domain_only=is_domain_sub)
            sup_t, sup_x0, sup_x1 = _rec_limit(sup_ccs, is_domain_only=False)
            cmd = OP_TO_LATEX.get(op["sym"], op["sym"])
            if sub_t:
                cmd += f"_{{{sub_t}}}"
            if sup_t:
                cmd += f"^{{{sup_t}}}"
            op_strs.append(cmd)
            op_spans.append((min(float(op["x0"]), sub_x0, sup_x0), max(float(op["x1"]), sub_x1, sup_x1)))

        # 3. Del resterende band_ccs inn i segmenter: før op_0, mellom op_i og op_{i+1}, og etter siste op!
        eq_parts: List[str] = []
        n_ops = len(grp)
        for seg_idx in range(n_ops + 1):
            x_left = -1e9 if seg_idx == 0 else op_spans[seg_idx - 1][1] - 2.0
            x_right = 1e9 if seg_idx == n_ops else float(grp[seg_idx]["x0"]) + 2.0
            seg_ccs = [
                (ci, c) for ci, c in band_ccs
                if ci not in used_eq_cis
                and x_left <= c["cx"] <= x_right
                and abs(c["cy"] - grp_cy) <= max(grp_h * 0.52, ref_h_prep * 1.9)
            ]
            if seg_ccs:
                seg_str, seg_used = _parse_math_segment_ccs(
                    seg_ccs,
                    gray,
                    mask,
                    labels,
                    engine,
                    clf,
                    scale,
                    ref_h_prep,
                    grp_cy,
                    eq_bot,
                    is_lhs_before_first_op=(seg_idx == 0),
                )
                if seg_str:
                    eq_parts.append(seg_str)
                    for ci_s in seg_used:
                        used_eq_cis.add(ci_s)
                    for ci_s, c_s in seg_ccs:
                        if ci_s in seg_used:
                            full_x0 = min(full_x0, c_s["x0"])
                            full_x1 = max(full_x1, c_s["x1"])
                            full_y0 = min(full_y0, c_s["y0"])
                            full_y1 = max(full_y1, c_s["y1"])

            if seg_idx < n_ops:
                eq_parts.append(op_strs[seg_idx])

        eq_body = " ".join(p for p in eq_parts if p).strip()
        eq_body = re.sub(r"\s{2,}", " ", eq_body)
        eq_latex = f"$${eq_body}$$"

        orig_x0 = (full_x0 - border_px) / scale
        orig_y0 = (full_y0 - border_px) / scale
        orig_x1 = (full_x1 - border_px) / scale
        orig_y1 = (full_y1 - border_px) / scale

        # Fjern alle gamle ødelagte delbokser som ble absorbert i display-ligningen
        boxes[:] = [
            eb for eb in boxes
            if not (
                (orig_x0 - 4.0) <= 0.5 * (eb["left"] + eb["right"]) <= (orig_x1 + 4.0)
                and (orig_y0 - 4.0) <= eb["center_y"] <= (orig_y1 + 4.0)
            )
        ]
        boxes.append(_make_box(orig_x0, orig_y0, orig_x1, orig_y1, eq_latex, 0.95))
        for ci_u in used_eq_cis:
            consumed.add(ci_u)
        eqs_found += 1

    return eqs_found


def _fix_italic_x_misread_as_c(
    mask: np.ndarray,
    boxes: List[dict],
    scale: float,
    border_px: float,
) -> None:
    """
    Korrigerer KaTeX / Computer Modern kursiv `𝑥` som feilleses som `c` i mattekontekst
    (f.eks. `cy-planet` -> `xy-planet`, `deretter c.` -> `deretter x.`) kun når eksakte piksler
    bekreftes av `_is_italic_math_x_crop` (åpen `c` påvirkes aldri!).
    """
    if cv2 is None or mask is None or mask.size == 0 or not boxes:
        return
    has_math_doc = any(
        _has_math_symbol(b["text"]) or "\\int" in b["text"] or "\\frac" in b["text"] or "\\begin{" in b["text"] or "$" in b["text"]
        for b in boxes
    )
    if not has_math_doc:
        return

    H, W = mask.shape[:2]
    pat = re.compile(r"(?:\b(c)(y-(?:planet|aksen|koordinat)|(?=[.,;:\s\)]|$))|(?<=[0-9\+\-\=\(\s])(c)(?=[\+\-\=\)\s]|$))")

    for b in boxes:
        txt = b["text"]
        if "c" not in txt or "\\frac" in txt or "\\begin{" in txt:
            continue
        matches = list(pat.finditer(txt))
        if not matches:
            continue

        bx0 = max(0, int(math.floor(b["left"] * scale + border_px)) - 2)
        by0 = max(0, int(math.floor(b["top"] * scale + border_px)) - 2)
        bx1 = min(W, int(math.ceil(b["right"] * scale + border_px)) + 2)
        by1 = min(H, int(math.ceil(b["bottom"] * scale + border_px)) + 2)
        if bx1 - bx0 < 10 or by1 - by0 < 8:
            continue

        bw = float(bx1 - bx0)
        n_chars = max(1, len(txt))
        sub_line = mask[by0:by1, bx0:bx1]
        nl, _, st, _ = cv2.connectedComponentsWithStats(sub_line, connectivity=8)
        line_ccs = [
            (int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3]))
            for i in range(1, nl)
            if int(st[i, 4]) >= 6
        ]
        if not line_ccs:
            continue

        chars = list(txt)
        changed = False
        for m in matches:
            if m.group(1) is not None:
                pos = m.start(1)
                is_cy = bool(m.group(2))
                if not is_cy:
                    prefix = txt[:pos].rstrip().lower()
                    if not any(prefix.endswith(w) for w in ("deretter", "langs", "på", "pa", "for", "av", "i", "mot", "til", "er", "=")):
                        continue
            else:
                pos = m.start(3)
                # Krever tydelig algebrakontekst (`2c+y+z= 4`, `3c-y`, `c+y`, `= c`) — aldri vanlig ord!
                if not any(op in txt for op in ("=", "+", "-", "≤", "≥")):
                    continue

            est_x = bw * ((pos + 0.5) / n_chars)
            tol_x = max(18.0 * scale, bw * 0.12)
            cand_ccs = [cc for cc in line_ccs if abs(0.5 * (cc[0] + cc[2]) - est_x) <= tol_x or (cc[0] <= est_x <= cc[2])]
            hit_x = False
            for cc in cand_ccs:
                crop_cc = sub_line[cc[1]:cc[3], cc[0]:cc[2]]
                if _is_italic_math_x_crop(crop_cc):
                    hit_x = True
                    break
                # Hvis koeffisient + `x` berørte hverandre (f.eks. `2x` i `2c+y+z=4`), splitt høyre halvdel!
                cw_cc, ch_cc = cc[2] - cc[0], cc[3] - cc[1]
                if cw_cc >= ch_cc * 1.15 and pos > 0 and txt[pos - 1].isdigit():
                    col_s = (crop_cc > 0).sum(axis=0)
                    v_lo = max(2, int(round(cw_cc * 0.36)))
                    v_hi = min(cw_cc - 5, int(round(cw_cc * 0.62)))
                    if v_hi > v_lo:
                        sx = v_lo + int(np.argmin(col_s[v_lo:v_hi])) + 1
                        rp = crop_cc[:, sx:]
                        rys, rxs = np.where(rp > 0)
                        if len(rxs) >= 10:
                            r_crop = rp[int(rys.min()):int(rys.max()) + 1, int(rxs.min()):int(rxs.max()) + 1]
                            if _is_italic_math_x_crop(r_crop):
                                hit_x = True
                                break
            if hit_x:
                chars[pos] = "x"
                changed = True

        if changed:
            b["text"] = "".join(chars)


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


def _is_cjk_homoglyph(ch: str) -> bool:
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF)


def _line_needs_inline_math_scan(box: dict, force_math_mode: bool, row_has_math: bool = False) -> bool:
    """Avgjør om en bred DBNet-linjeboks kan inneholde tapte/forvrengte inline mattesymboler."""
    txt = box["text"].strip()
    if len(txt) < (2 if row_has_math else 3):
        return False
    # Ikke re-splitt bokser som allerede er rekonstruert som LaTeX-brøk, matrise eller script
    if "\\frac{" in txt or "\\begin{" in txt or "$" in txt:
        return False
    if force_math_mode or row_has_math:
        return True
    # CJK-homoglyf fra PP-OCRv4 (f.eks. '入' for gresk 'λ'!) må alltid skannes av MathSymbolClassifier
    if any(_is_cjk_homoglyph(ch) for ch in txt):
        return True
    # Lav/middels OCR-tillit kombinert med operatorer/matte-tegn eller tomme hull ("a  b", "6  2")
    if _has_math_symbol(txt):
        return True
    if box["score"] < 0.90 and any(c in txt for c in "=<>+-/|^_~±≤≥≠≈←→⇒△"):
        return True
    # Vektor-/gradient-uttrykk der ∇ ofte leses som 'V'/'A' eller · faller ut (`Vf =`, `V x F`, `div F = VF`)
    if any(c in txt for c in "=<>±≤≥≠≈←→⇒△") and len(re.findall(r"[A-Za-zÆØÅæøå]{4,}", txt)) <= 2:
        return True
    if "  " in txt and any(c in txt for c in "=<>+-/"):
        return True
    if any(ch in txt for ch in ("＋", "－", "＝", "～", "△", "←", "→")):
        return True
    return False


def _detect_inline_scripts_in_boxes(
    engine,
    gray: np.ndarray,
    mask: np.ndarray,
    boxes: List[dict],
    clf: MathSymbolClassifier,
    scale: float,
    border_px: float,
    ref_h_prep: float,
) -> int:
    """
    Oppdager hevet og senket skrift INNI vanlige tekstlinjer (f.eks. `A^{-1}`, `PDP^{-1}`, `A^4`,
    `λ_1`, `λ_2`, `x^2`) direkte fra pikselkoordinatene til tegnklyngene inni hver linjeboks.
    Utleder kun ved tydelig geometrisk vertikal forskyvning slik at vanlig norsk/engelsk prosa
    (inkl. `å`, `ø`, `æ`, `g`, `p`, `q`, `y`, anførselstegn) aldri påvirkes!
    """
    if cv2 is None or engine is None or not hasattr(engine, "text_recognizer"):
        return 0

    H, W = mask.shape[:2]
    replacements = []
    # pending_rec: (rep_idx, seg_idx, field, crop_bgr, mask_crop, prefer_digits)
    pending_rec = []
    script_hits = 0

    for bi, b in enumerate(boxes):
        btxt = b["text"].strip()
        if len(btxt) < 2 or "\\frac{" in btxt or "\\begin{" in btxt or "$" in btxt:
            continue
        bx0 = max(0, int(math.floor(b["left"] * scale + border_px)) - 1)
        by0 = max(0, int(math.floor(b["top"] * scale + border_px)) - 2)
        bx1 = min(W, int(math.ceil(b["right"] * scale + border_px)) + 1)
        by1 = min(H, int(math.ceil(b["bottom"] * scale + border_px)) + 2)
        bw = bx1 - bx0
        bh = by1 - by0
        if bw < 14 or bh < max(14, int(round(ref_h_prep * 0.65))) or bh > 180:
            continue

        line_mask = mask[by0:by1, bx0:bx1]
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
        if num_l <= 2 or num_l > 360:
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

        # Grupper vertikalt overlappende deler av samme tegn (å, i, j, :, ;, =, ≤, ≥)
        raw_ccs.sort(key=lambda c: c[0])
        clusters: List[List[int]] = []
        for c in raw_ccs:
            lx0, ly0, lx1, ly1, area = c
            cw = lx1 - lx0
            attached = False
            for cl in reversed(clusters):
                cl_w = cl[2] - cl[0]
                ov_x = min(lx1, cl[2]) - max(lx0, cl[0])
                if ov_x >= max(1, min(cw, cl_w)) * 0.42 and max(lx1, cl[2]) - min(lx0, cl[0]) <= bh * 1.40:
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

        # Finn estimert hoved-grunnlinje (line_baseline) fra faktisk tegnhøyde, og utelukk høye smale
        # parenteser/vinkelklammer (`(`, `)`, `⟨`, `⟩`) fra `cap_cl_h` slik at ekte versal-/sifferhøyde
        # ikke blåses opp fra ~18px til ~25px på vektorfeltlinjer som `F(x,y,z) = ⟨x³ + ..., e^{xz}⟩`!
        all_cl_hs = [float(c[3] - c[1]) for c in clusters if (c[3] - c[1]) >= 6]
        if not all_cl_hs:
            continue
        med_all_h = _median(all_cl_hs)
        non_delim_hs = [
            float(c[3] - c[1])
            for c in clusters
            if (c[3] - c[1]) >= 6
            and not ((c[3] - c[1]) >= med_all_h * 1.20 and (c[2] - c[0]) <= (c[3] - c[1]) * 0.42)
        ]
        cap_cl_h = max(10.0, float(np.percentile(non_delim_hs if non_delim_hs else all_cl_hs, 90)))
        norm_bots = [
            float(c[3])
            for c in clusters
            if (c[3] - c[1]) >= cap_cl_h * 0.50
            and not ((c[3] - c[1]) >= cap_cl_h * 1.18 and (c[2] - c[0]) <= (c[3] - c[1]) * 0.42)
        ]
        tall_hs = [
            float(c[3] - c[1])
            for c in clusters
            if cap_cl_h * 0.65 <= (c[3] - c[1]) <= cap_cl_h * 1.25
        ]
        if not norm_bots:
            norm_bots = [float(c[3]) for c in clusters if (c[3] - c[1]) >= cap_cl_h * 0.50]
        if not tall_hs:
            tall_hs = [float(c[3] - c[1]) for c in clusters if (c[3] - c[1]) >= cap_cl_h * 0.65]
        if not norm_bots or not tall_hs:
            continue
        line_baseline = _median(norm_bots)
        med_base_h = max(12.0, _median(tall_hs))

        def _is_opening_delim_cluster(cl_d: List[int]) -> bool:
            dw = float(cl_d[2] - cl_d[0])
            dh = float(cl_d[3] - cl_d[1])
            if dh < med_base_h * 0.85 or dw > dh * 0.48:
                return False
            sub_d = line_mask[cl_d[1]:cl_d[3], cl_d[0]:cl_d[2]]
            return _classify_delimiter_crop(sub_d) in ("(", "[", "{", "|") or _classify_angle_bracket_crop(sub_d) == "⟨"

        # Skann etter ekte hevet (`A^{-1}`, `PDP^{-1}`, `A^4`, `x^2`, `y^2`, `z^2`, `e^{xz}`) og senket (`λ_1`, `λ_2`) skrift
        events = []  # list of (kind, start_ci, end_ci, base_start_ci, base_end_ci, script_start_ci, script_end_ci, trail_ci_or_None, preset_expr)
        ci = 0
        n_cl = len(clusters)
        while ci < n_cl:
            base = clusters[ci]
            bx_0, by_0, bx_1, by_1, b_area = base
            b_w = float(bx_1 - bx_0)
            b_h = float(by_1 - by_0)
            b_cy = 0.5 * (by_0 + by_1)
            eff_bot = min(float(by_1), line_baseline)
            base_is_descender = float(by_1) > line_baseline + med_base_h * 0.14
            prev_event_end = events[-1][2] if events else -1
            left_isolated = (
                ci == 0
                or (ci - 1) <= prev_event_end
                or float(bx_0 - clusters[ci - 1][2]) >= max(3.0, med_base_h * 0.16)
                or _is_opening_delim_cluster(clusters[ci - 1])
                or (
                    clusters[ci - 1][3] - clusters[ci - 1][1] <= med_base_h * 0.26
                    and (clusters[ci - 1][2] - clusters[ci - 1][0]) >= (clusters[ci - 1][3] - clusters[ci - 1][1]) * 2.0
                )
            )
            right_isolated = (
                ci == n_cl - 1
                or float(clusters[ci + 1][0] - bx_1) >= max(3.0, med_base_h * 0.14)
                or (
                    float(clusters[ci + 1][3] - clusters[ci + 1][1]) <= med_base_h * 0.55
                    and float(clusters[ci + 1][2] - clusters[ci + 1][0]) <= med_base_h * 0.45
                    and float(clusters[ci + 1][3]) >= line_baseline - med_base_h * 0.15
                )
            )

            # A0. Enkelt-CC berørende diagonal eksponent (f.eks. KaTeX `y^2` i `⟨-y^2, x, z^2⟩` og `x^2 + y^2 = 1`
            #     der `y` nede til venstre berører løftet `2` oppe til høyre med 1 piksel!)
            if (
                left_isolated
                and right_isolated
                and b_h >= med_base_h * 1.12
                and b_w >= med_base_h * 0.78
                and float(by_0) <= line_baseline - med_base_h * 0.92
            ):
                m_diag = line_mask[by_0:by_1, bx_0:bx_1]
                g_diag = gray[by0 + by_0:by0 + by_1, bx0 + bx_0:bx0 + bx_1]
                diag_expr = _try_split_nested_exponent(g_diag, m_diag, engine, clf)
                if diag_expr:
                    trail_ci_d = None
                    if ci + 1 < n_cl:
                        nxt_d = clusters[ci + 1]
                        nw_d, nh_d = float(nxt_d[2] - nxt_d[0]), float(nxt_d[3] - nxt_d[1])
                        ng_d = float(nxt_d[0] - bx_1)
                        if (
                            nh_d <= max(med_base_h * 0.65, cap_cl_h * 0.58)
                            and nw_d <= max(med_base_h * 0.42, 7.0)
                            and float(nxt_d[3]) >= line_baseline - med_base_h * 0.15
                            and ng_d <= max(med_base_h * 0.65, cap_cl_h * 0.55)
                        ):
                            trail_ci_d = ci + 1
                    end_d = trail_ci_d if trail_ci_d is not None else ci
                    events.append(("inline_split", ci, end_d, ci, ci + 1, ci, ci + 1, trail_ci_d, diag_expr))
                    ci = end_d + 1
                    continue

            if ci >= n_cl - 1:
                break

            # Base må være en ekte bokstav/symbol (tillat også isolert x-høyde variabel som `x`, `z`, `r` i `x^2`, `z^2`!)
            # Bruk `cap_cl_h` (90-persentil = ekte versal-/sifferhøyde) slik at lange småbokstav-setninger ikke drar terskelen ned!
            ref_cap = max(med_base_h, cap_cl_h)
            is_lower_math_base = left_isolated and b_h >= max(9.0, ref_cap * 0.46) and b_w >= max(7.0, ref_cap * 0.40)
            if (b_h < max(11.0, med_base_h * 0.65) and not is_lower_math_base) or b_w < 3.0:
                ci += 1
                continue

            # A. Sjekk HEVET SKRIFT (superscript): f.eks. `A^{-1}`, `PDP^{-1}`, `A^4`, `x^2`, `y^2`, `z^2`
            #    Mål ALLTID høyde over linjens faktiske grunnlinje (`eff_bot = min(by_1, line_baseline)`).
            #    Tillat isolert 1-tegns underheng-variabel (`y^2`) når eksponenten svever høyt OVER `line_baseline` og `by_0`!
            allow_sup_scan = (not base_is_descender) or left_isolated
            s_idx = ci + 1
            sup_indices = []
            has_real_sup_glyph = False
            prev_r = bx_1
            while allow_sup_scan and s_idx < n_cl and len(sup_indices) < 4:
                sc = clusters[s_idx]
                sx0, sy0, sx1, sy1, s_area = sc
                sw = float(sx1 - sx0)
                sh = float(sy1 - sy0)
                scy = 0.5 * (sy0 + sy1)
                gap = float(sx0 - prev_r)
                if gap > max(b_h * 0.48, ref_cap * 0.45):
                    break

                # Løftet minustegn (`-`) foran et løftet siffer (f.eks. `-1` i `A^{-1}`)
                is_raised_minus = (
                    sh <= max(b_h * 0.28, ref_cap * 0.26)
                    and sw >= max(5.0, sh * 2.0)
                    and scy <= b_cy - b_h * 0.08
                    and float(sy1) <= eff_bot - ref_cap * 0.30
                )
                # Løftet siffer/bokstav (avvis tynn apostrof `'` med `sw < ref_cap * 0.28` som i `Stokes'`!)
                # Støtter både siffer-eksponenter (`x^3`, `y^2`, `A^{-1}`) OG små x-høyde eksponenter (`e^{xz}`, `e^{xy}`, `x^n`)!
                is_raised_glyph = (
                    max(6.0, ref_cap * 0.32) <= sh <= max(b_h * 0.85, ref_cap * 0.82)
                    and sw >= max(5.0, ref_cap * 0.28)
                    and float(sy1) <= eff_bot - ref_cap * 0.26
                    and (
                        (float(sy0) <= float(by_0) + b_h * 0.22 and b_h >= ref_cap * 0.65 and not base_is_descender)
                        or (float(sy0) <= float(by_0) - ref_cap * 0.14 and float(sy1) <= line_baseline - ref_cap * 0.28)
                    )
                )

                if is_raised_minus and not has_real_sup_glyph and len(sup_indices) == 0:
                    sup_indices.append(s_idx)
                    prev_r = sx1
                    s_idx += 1
                elif is_raised_glyph:
                    sup_indices.append(s_idx)
                    has_real_sup_glyph = True
                    prev_r = sx1
                    s_idx += 1
                else:
                    break

            if has_real_sup_glyph and sup_indices:
                # Krev at det som følger etter eksponenten enten er slutt på boks, mellomrom, tegnsetting (.,;:)
                # eller en høy avsluttende parentes/vinkelklamme (`)`, `⟩`, `]`)!
                after_ok = True
                trail_ci = None
                after_i = sup_indices[-1] + 1
                if after_i < n_cl:
                    nxt = clusters[after_i]
                    nw, nh = float(nxt[2] - nxt[0]), float(nxt[3] - nxt[1])
                    ngap = float(nxt[0] - clusters[sup_indices[-1]][2])
                    is_trail_p = (
                        nh <= max(med_base_h * 0.65, ref_cap * 0.58)
                        and nw <= max(med_base_h * 0.42, 7.0)
                        and float(nxt[3]) >= eff_bot - med_base_h * 0.15
                        and ngap <= max(med_base_h * 0.65, ref_cap * 0.55)
                    )
                    is_close_delim = (
                        nh >= med_base_h * 0.90
                        and nw <= nh * 0.46
                        and (_classify_delimiter_crop(line_mask[nxt[1]:nxt[3], nxt[0]:nxt[2]]) in (")", "]", "}") or _classify_angle_bracket_crop(line_mask[nxt[1]:nxt[3], nxt[0]:nxt[2]]) == "⟩")
                    )
                    if is_trail_p:
                        trail_ci = after_i
                    elif not is_close_delim and ngap < max(b_h * 0.22, med_base_h * 0.18):
                        after_ok = False

                if after_ok:
                    # Utvid basen bakover kun for tett sammenskrevet versal-token (f.eks. `PDP` i `PDP^{-1}`, aldri for x-høyde variabel eller prosaord!)
                    b_start = ci
                    if b_h >= med_base_h * 0.65 and not base_is_descender:
                        while b_start > 0:
                            prev_b = clusters[b_start - 1]
                            pb_h = float(prev_b[3] - prev_b[1])
                            pb_gap = float(clusters[b_start][0] - prev_b[2])
                            if (b_start - 1) <= prev_event_end:
                                break
                            if pb_gap <= b_h * 0.18 and pb_h >= b_h * 0.85 and abs(prev_b[3] - by_1) <= b_h * 0.14:
                                b_start -= 1
                            else:
                                break
                    starts_clean = (
                        b_start == 0
                        or (events and b_start == events[-1][2] + 1)
                        or float(clusters[b_start][0] - clusters[b_start - 1][2]) >= max(3.0, med_base_h * 0.16)
                        or _is_opening_delim_cluster(clusters[b_start - 1])
                        or (
                            clusters[b_start - 1][3] - clusters[b_start - 1][1] <= med_base_h * 0.26
                            and (clusters[b_start - 1][2] - clusters[b_start - 1][0]) >= (clusters[b_start - 1][3] - clusters[b_start - 1][1]) * 2.0
                        )
                    )
                    if starts_clean and (ci - b_start) <= 5:
                        end_ci = trail_ci if trail_ci is not None else sup_indices[-1]
                        events.append(("sup", b_start, end_ci, b_start, ci + 1, sup_indices[0], sup_indices[-1] + 1, trail_ci, ""))
                        ci = end_ci + 1
                        continue

            # B. Sjekk SENKET SKRIFT (subscript) på frittstående 1-tegns variabel/gresk bokstav (f.eks. `λ_1`, `λ_2`, `x_1`)
            #    Avvis komma `,` og semikolon `;` (smal bredde + komma-mal) slik at `y sin z,` ALDRI blir `$z_5$`!
            if left_isolated and not base_is_descender and b_h >= max(11.0, med_base_h * 0.65) and b_w <= b_h * 1.15:
                sc = clusters[ci + 1]
                sx0, sy0, sx1, sy1, _ = sc
                sw = float(sx1 - sx0)
                sh = float(sy1 - sy0)
                gap = float(sx0 - bx_1)
                is_sub = (
                    gap <= b_h * 0.35
                    and max(b_h * 0.48, ref_cap * 0.42) <= sh <= (b_h * 0.80)
                    and sw >= max(5.0, ref_cap * 0.28)
                    and sy0 >= by_0 + b_h * 0.34
                    and sy1 >= by_1 + b_h * 0.12
                )
                if is_sub and sw <= ref_cap * 0.42:
                    sub_crop_chk = line_mask[sy0:sy1, sx0:sx1]
                    p_chk = clf.classify_ascii_char(
                        sub_crop_chk,
                        allowed_chars={",", ".", ";", "'", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "i", "j", "k", "n", "m", "x", "y", "z"},
                        min_score=0.55,
                    )
                    if p_chk is not None and p_chk[0] in (",", ".", ";", "'"):
                        is_sub = False
                if is_sub:
                    sub_end = ci + 2
                    if sub_end < n_cl:
                        sc2 = clusters[sub_end]
                        sw2, sh2 = float(sc2[2] - sc2[0]), float(sc2[3] - sc2[1])
                        g2 = float(sc2[0] - sx1)
                        if (
                            g2 <= b_h * 0.24
                            and (b_h * 0.48) <= sh2 <= (b_h * 0.78)
                            and sc2[1] >= by_0 + b_h * 0.34
                            and sc2[3] >= by_1 + b_h * 0.12
                        ):
                            sub_end += 1
                    after_ok = True
                    trail_ci = None
                    if sub_end < n_cl:
                        nxt = clusters[sub_end]
                        nw, nh = float(nxt[2] - nxt[0]), float(nxt[3] - nxt[1])
                        ngap = float(nxt[0] - clusters[sub_end - 1][2])
                        is_trail_p = (
                            nh <= b_h * 0.42
                            and nw <= b_h * 0.38
                            and float(nxt[3]) >= eff_bot - b_h * 0.15
                            and ngap <= b_h * 0.45
                        )
                        if is_trail_p:
                            trail_ci = sub_end
                        elif ngap < b_h * 0.24:
                            after_ok = False
                    if after_ok:
                        end_ci = trail_ci if trail_ci is not None else (sub_end - 1)
                        events.append(("sub", ci, end_ci, ci, ci + 1, ci + 1, sub_end, trail_ci, ""))
                        ci = end_ci + 1
                        continue

            ci += 1

        if not events:
            continue

        # Bygg segmenter for hele linjen: [tekst-spenn, script-uttrykk, tekst-spenn, ...]
        segs = []
        cursor = 0
        for ev in events:
            ev_kind, ev_s, ev_e, b_s, b_e, sc_s, sc_e, tr_ci, preset_expr = ev
            if cursor < ev_s:
                sp = clusters[cursor:ev_s]
                sp_x0 = min(c[0] for c in sp)
                sp_y0 = min(c[1] for c in sp)
                sp_x1 = max(c[2] for c in sp)
                sp_y1 = max(c[3] for c in sp)
                preset_t = ""
                if len(sp) == 1:
                    sp_m = line_mask[sp_y0:sp_y1, sp_x0:sp_x1]
                    ab_ch = _classify_angle_bracket_crop(sp_m)
                    if ab_ch is not None:
                        preset_t = ab_ch
                    elif _is_plus_sign_crop(sp_m):
                        preset_t = "+"
                    elif _is_italic_math_z_crop(sp_m, med_base_h, clf):
                        preset_t = "z"
                    elif _is_italic_math_x_crop(sp_m):
                        preset_t = "x"
                elif len(sp) == 2:
                    sp0_m = line_mask[sp[0][1]:sp[0][3], sp[0][0]:sp[0][2]]
                    sp1_h = float(sp[1][3] - sp[1][1])
                    sp1_w = float(sp[1][2] - sp[1][0])
                    if (
                        sp1_h <= max(med_base_h * 0.65, cap_cl_h * 0.58)
                        and sp1_w <= max(med_base_h * 0.42, 7.0)
                        and float(sp[1][3]) >= line_baseline - med_base_h * 0.15
                    ):
                        p_ch = "," if sp1_h >= sp1_w * 1.15 else "."
                        if _is_italic_math_z_crop(sp0_m, med_base_h, clf):
                            preset_t = f"z{p_ch}"
                        elif _is_italic_math_x_crop(sp0_m):
                            preset_t = f"x{p_ch}"
                segs.append(
                    {
                        "kind": "text",
                        "x0": sp_x0,
                        "y0": sp_y0,
                        "x1": sp_x1,
                        "y1": sp_y1,
                        "text": preset_t,
                        "score": 0.94 if preset_t else b["score"],
                    }
                )
            b_cl = clusters[b_s:b_e]
            sc_cl = clusters[sc_s:sc_e]
            ev_cl = clusters[ev_s : ev_e + 1]
            trail_ch = ""
            if tr_ci is not None:
                tc = clusters[tr_ci]
                tw, th = float(tc[2] - tc[0]), float(tc[3] - tc[1])
                trail_ch = "," if th >= tw * 1.15 else "."

            if ev_kind == "inline_split" and preset_expr:
                segs.append(
                    {
                        "kind": "inline_split",
                        "x0": min(c[0] for c in ev_cl),
                        "y0": min(c[1] for c in ev_cl),
                        "x1": max(c[2] for c in ev_cl),
                        "y1": max(c[3] for c in ev_cl),
                        "expr": preset_expr,
                        "trail": trail_ch,
                    }
                )
                cursor = ev_e + 1
                continue

            # Sjekk om 1-tegns base er et gresk/mattesymbol eller KaTeX kursiv `x`/`z`!
            base_sym = ""
            if len(b_cl) == 1:
                bc = b_cl[0]
                b_crop = line_mask[bc[1]:bc[3], bc[0]:bc[2]]
                ref_cap_b = max(med_base_h, cap_cl_h)
                if _is_italic_math_z_crop(b_crop, ref_cap_b, clf):
                    base_sym = "z"
                elif float(bc[3] - bc[1]) <= ref_cap_b * 0.80 and _is_italic_math_x_crop(b_crop):
                    base_sym = "x"
                else:
                    m_res = clf.classify(b_crop, min_score=0.72, min_margin=0.04, in_math_context=True)
                    if m_res is not None:
                        base_sym = m_res[0]

            # Sjekk om første element i eksponent er et løftet minustegn `-` (f.eks. `-1` i `A^{-1}`)
            script_minus = False
            sc_rec_cl = sc_cl
            if ev_kind == "sup" and len(sc_cl) >= 2:
                f0 = sc_cl[0]
                fw, fh = float(f0[2] - f0[0]), float(f0[3] - f0[1])
                if fh <= max(float(b_cl[-1][3] - b_cl[-1][1]) * 0.28, med_base_h * 0.26) and fw >= max(5.0, fh * 2.0):
                    script_minus = True
                    sc_rec_cl = sc_cl[1:]

            segs.append(
                {
                    "kind": ev_kind,
                    "x0": min(c[0] for c in ev_cl),
                    "y0": min(c[1] for c in ev_cl),
                    "x1": max(c[2] for c in ev_cl),
                    "y1": max(c[3] for c in ev_cl),
                    "base_rect": (min(c[0] for c in b_cl), min(c[1] for c in b_cl), max(c[2] for c in b_cl), max(c[3] for c in b_cl)),
                    "script_rect": (min(c[0] for c in sc_rec_cl), min(c[1] for c in sc_rec_cl), max(c[2] for c in sc_rec_cl), max(c[3] for c in sc_rec_cl)),
                    "script_clusters": [line_mask[c[1]:c[3], c[0]:c[2]] for c in sc_rec_cl],
                    "base_txt": base_sym,
                    "script_minus": script_minus,
                    "script_txt": "",
                    "trail": trail_ch,
                }
            )
            cursor = ev_e + 1

        if cursor < n_cl:
            sp = clusters[cursor:]
            sp_x0 = min(c[0] for c in sp)
            sp_y0 = min(c[1] for c in sp)
            sp_x1 = max(c[2] for c in sp)
            sp_y1 = max(c[3] for c in sp)
            preset_t = ""
            if len(sp) == 1:
                ab_ch = _classify_angle_bracket_crop(line_mask[sp_y0:sp_y1, sp_x0:sp_x1])
                if ab_ch is not None:
                    preset_t = ab_ch
            segs.append(
                {
                    "kind": "text",
                    "x0": sp_x0,
                    "y0": sp_y0,
                    "x1": sp_x1,
                    "y1": sp_y1,
                    "text": preset_t,
                    "score": 0.94 if preset_t else b["score"],
                }
            )

        rep_idx = len(replacements)
        replacements.append((bi, bx0, by0, segs))
        for si, seg in enumerate(segs):
            if seg["kind"] == "text":
                if not seg["text"]:
                    crop = _prep_crop_for_rapid_recognizer(
                        gray, bx0 + seg["x0"], by0 + seg["y0"], bx0 + seg["x1"], by0 + seg["y1"]
                    )
                    pending_rec.append((rep_idx, si, "text", crop, line_mask[seg["y0"]:seg["y1"], seg["x0"]:seg["x1"]], False))
            elif seg["kind"] == "inline_split":
                continue
            else:
                if not seg["base_txt"]:
                    x0, y0, x1, y1 = seg["base_rect"]
                    crop = _prep_crop_for_rapid_recognizer(gray, bx0 + x0, by0 + y0, bx0 + x1, by0 + y1)
                    pending_rec.append((rep_idx, si, "base", crop, line_mask[y0:y1, x0:x1], False))
                sx0, sy0, sx1, sy1 = seg["script_rect"]
                scrop = _prep_crop_for_rapid_recognizer(gray, bx0 + sx0, by0 + sy0, bx0 + sx1, by0 + sy1)
                pending_rec.append((rep_idx, si, "script", scrop, line_mask[sy0:sy1, sx0:sx1], True))

    if not replacements:
        return 0

    if pending_rec:
        try:
            rec_out, _ = engine.text_recognizer([p[3] for p in pending_rec])
        except Exception:
            rec_out = [("", 0.0)] * len(pending_rec)
        for (rep_idx, si, field, _, m_crop, pref_dig), (raw_t, raw_sc) in zip(pending_rec, rec_out):
            try:
                sc_f = float(raw_sc)
            except Exception:
                sc_f = 0.0
            seg = replacements[rep_idx][3][si]
            if field == "text":
                t = unicodedata.normalize("NFKC", str(raw_t or "")).strip()
                t = t.replace("＋", "+").replace("－", "-").replace("＝", "=").replace("，", ",")
                seg["text"] = t
                seg["score"] = sc_f
            elif field == "base":
                val = _recognize_small_math_crop_fallback(raw_t, sc_f, m_crop, clf, prefer_digits=False)
                val = val.strip(".,;:'\"`")
                # Kursiv KaTeX `y` har 0 lukkede hull (åpen topp), mens `g` alltid har minst 1 lukket hull!
                if val == "g" and m_crop is not None and m_crop.size > 0:
                    bh_c, _ = _count_holes_and_ccs((m_crop > 0).astype(np.uint8) * 255)
                    if bh_c == 0:
                        y_chk = clf.classify_ascii_char(m_crop, allowed_chars={"y"}, min_score=0.42)
                        if y_chk is not None:
                            val = "y"
                seg["base_txt"] = val
            elif field == "script":
                sc_crops = seg.get("script_clusters") or []
                max_sc_h = max((c.shape[0] for c in sc_crops), default=14)
                val = _recognize_small_math_crop_fallback(raw_t, sc_f, m_crop, clf, prefer_digits=(len(sc_crops) <= 1 or max_sc_h >= 12))
                val = val.strip(".,;:'\"`")
                # For bittesmå flertegns-eksponenter (f.eks. `e^{xz}`, `e^{xy}`, `e^{iθ}`, `e^{-x}`) der PP-OCRv4 feiler
                # eller dropper tegn: les hver enkelt eksponent-klynge med gresk + kursiv x/z + multi-font malbank!
                if len(sc_crops) >= 2 and (sc_f < 0.72 or len(val) < len(sc_crops) or max_sc_h <= 11):
                    per_chars = []
                    tiny_alnum = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-")
                    for cm_sc in sc_crops:
                        if cm_sc is None or cm_sc.size == 0:
                            continue
                        sh_c, sw_c = cm_sc.shape[:2]
                        if sh_c <= 4 and sw_c >= max(5, sh_c * 2):
                            per_chars.append("-")
                            continue
                        if _is_plus_sign_crop(cm_sc):
                            per_chars.append("+")
                            continue
                        if _is_italic_math_z_crop(cm_sc, float(max_sc_h) * 1.45, clf, allow_tiny=True):
                            per_chars.append("z")
                            continue
                        if _is_italic_math_x_crop(cm_sc, allow_tiny=True):
                            per_chars.append("x")
                            continue
                        gm_sc = clf.classify(cm_sc, allowed_symbols=ALL_GREEK_SYMBOLS | {"∞"}, min_score=0.72, min_margin=0.04, in_math_context=True)
                        if gm_sc is not None:
                            per_chars.append(_math_sym_to_latex(gm_sc[0]))
                            continue
                        ac_sc = clf.classify_ascii_char(cm_sc, allowed_chars=tiny_alnum, min_score=0.50)
                        if ac_sc is not None:
                            per_chars.append(ac_sc[0])
                    if len(per_chars) == len(sc_crops):
                        val = "".join(per_chars)
                elif len(sc_crops) == 1 and (not val or (not val.isdigit() and sc_f < 0.45)):
                    cm0 = sc_crops[0]
                    if _is_italic_math_z_crop(cm0, float(max_sc_h) * 1.45, clf, allow_tiny=True):
                        val = "z"
                    elif _is_italic_math_x_crop(cm0, allow_tiny=True):
                        val = "x"
                    else:
                        gm0 = clf.classify(cm0, allowed_symbols=ALL_GREEK_SYMBOLS | {"∞"}, min_score=0.76, min_margin=0.06, in_math_context=True)
                        if gm0 is not None:
                            val = _math_sym_to_latex(gm0[0])
                seg["script_txt"] = val

    for bi, bx0, by0, segs in reversed(replacements):
        # Valider at minst ett script ble gjenkjent som ekte alfanumerisk matte
        valid_any = False
        new_boxes = []
        for seg in segs:
            ox0 = (bx0 + seg["x0"] - border_px) / scale
            oy0 = (by0 + seg["y0"] - border_px) / scale
            ox1 = (bx0 + seg["x1"] - border_px) / scale
            oy1 = (by0 + seg["y1"] - border_px) / scale
            if seg["kind"] == "text":
                if seg["text"]:
                    new_boxes.append(_make_box(ox0, oy0, ox1, oy1, seg["text"], max(0.55, seg["score"])))
            elif seg["kind"] == "inline_split":
                expr = f"${seg['expr']}${seg['trail']}"
                new_boxes.append(_make_box(ox0, oy0, ox1, oy1, expr, 0.94))
                valid_any = True
                script_hits += 1
            else:
                bt = seg["base_txt"].strip()
                st = ("-" if seg["script_minus"] else "") + seg["script_txt"].strip()
                # Avvis senket skrift på rene sifre (`3, 4, 5,`) og avvis navn/prosaord som slutter på liten bokstav (`Stokes'`!)
                valid_base = bool(bt) and not (seg["kind"] == "sub" and bt.isdigit()) and not (len(bt) >= 2 and bt[-1].islower())
                if valid_base and st and re.match(r"^[+\-−]?[A-Za-z0-9\\+\-−\*]+$", st):
                    op = "^" if seg["kind"] == "sup" else "_"
                    st_fmt = st if len(st) == 1 else f"{{{st}}}"
                    expr = f"${bt}{op}{st_fmt}${seg['trail']}"
                    new_boxes.append(_make_box(ox0, oy0, ox1, oy1, expr, 0.94))
                    valid_any = True
                    script_hits += 1
                else:
                    fallback_t = (bt + st + seg["trail"]).strip()
                    if fallback_t:
                        new_boxes.append(_make_box(ox0, oy0, ox1, oy1, fallback_t, 0.70))

        if valid_any and new_boxes:
            boxes[bi : bi + 1] = new_boxes

    return script_hits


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
        row_has_math = any(
            oi != bi
            and abs(ob["center_y"] - b["center_y"]) <= max(b["height"], ob["height"]) * 0.90
            and ("\\frac" in ob["text"] or "$" in ob["text"] or _has_math_symbol(ob["text"]))
            for oi, ob in enumerate(boxes)
        )
        if not _line_needs_inline_math_scan(b, force_math_mode, row_has_math=row_has_math):
            continue
        # Ikke splitt rene heltall med tusenskilletegn (f.eks. `1 000 000` der to sammensmeltede nuller `00` ellers kan feilmatche `∞`!)
        if re.match(r"^\d[\d\s]*$", b["text"].strip()):
            continue
        bx0 = max(0, int(math.floor(b["left"] * scale + border_px)) - 2)
        by0 = max(0, int(math.floor(b["top"] * scale + border_px)) - 3)
        bx1 = min(W, int(math.ceil(b["right"] * scale + border_px)) + 2)
        by1 = min(H, int(math.ceil(b["bottom"] * scale + border_px)) + 3)
        # Klem padding mot nabobokser på samme rad slik at `±2px` ALDRI klipper en flik av nabotegnet (f.eks. `⟨` + `$x^3$` -> `⟨-`!)
        for oi, ob in enumerate(boxes):
            if oi == bi or abs(ob["center_y"] - b["center_y"]) > max(b["height"], ob["height"]) * 0.70:
                continue
            if ob["left"] >= b["right"] - 0.5:
                ob_l = int(math.floor(ob["left"] * scale + border_px))
                if ob_l < bx1:
                    bx1 = max(int(math.ceil(b["right"] * scale + border_px)), ob_l)
            elif ob["right"] <= b["left"] + 0.5:
                ob_r = int(math.ceil(ob["right"] * scale + border_px))
                if ob_r > bx0:
                    bx0 = min(int(math.floor(b["left"] * scale + border_px)), ob_r)
        bw = bx1 - bx0
        bh = by1 - by0
        if bw < (16 if row_has_math else 24) or bh < 10 or bh > 220:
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

        # Grupper vertikalt overlappende CCs til tegn-klynger (÷, ≡, ≈, ±, ≤, ≥, ⊆, ⇒, =, i, j, :, ;, \vec{F}, \hat{n})
        raw_ccs.sort(key=lambda c: c[0])
        clusters: List[List[int]] = []
        cluster_members: List[List[List[int]]] = []
        for c in raw_ccs:
            lx0, ly0, lx1, ly1, area = c
            cw = lx1 - lx0
            attached = False
            for idx_cl in range(len(clusters) - 1, -1, -1):
                cl = clusters[idx_cl]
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
                    cluster_members[idx_cl].append(c)
                    attached = True
                    break
                if lx0 - cl[2] > bh * 0.5:
                    break
            if not attached:
                clusters.append([lx0, ly0, lx1, ly1, area])
                cluster_members.append([c])

        if len(clusters) < 2:
            continue

        # Klassifiser hver klynge som enten sikkert mattesymbol eller vanlig tekst-klynge
        math_hits_in_line: Dict[int, Tuple[str, float]] = {}
        b_txt_raw = b["text"].strip()
        alpha_words = re.findall(r"[A-Za-zÆØÅæøå]{3,}", b_txt_raw)
        all_alpha_toks = re.findall(r"[A-Za-zÆØÅæøå]+", b_txt_raw)
        is_clean_prose_line = (
            (
                (b["score"] >= 0.84 and len(alpha_words) >= 2)
                or (
                    b["score"] >= 0.78
                    and len(alpha_words) >= 1
                    and len(all_alpha_toks) >= 2
                    and all(len(w) >= 2 and w.islower() for w in all_alpha_toks)
                )
            )
            and not _has_math_symbol(b_txt_raw)
            and not any(op in b_txt_raw for op in "=<>+-/|^_~")
            and "  " not in b_txt_raw
        )
        line_has_strong_math = row_has_math and not is_clean_prose_line

        # Sjekk overliggende vektor-aksenter (`\vec{F}`, `\vec{r}`, `\hat{i}`, `\hat{j}`, `\hat{k}`, `\hat{n}`) i vertikale 2-CC-klynger!
        if not is_clean_prose_line:
            for ci, mems in enumerate(cluster_members):
                if len(mems) != 2:
                    continue
                top_m, bot_m = sorted(mems, key=lambda m: m[1])
                tw, th = top_m[2] - top_m[0], top_m[3] - top_m[1]
                bw_m, bh_m = bot_m[2] - bot_m[0], bot_m[3] - bot_m[1]
                if top_m[3] <= bot_m[1] + 3 and bh_m >= max(8, int(bh * 0.36)) and th <= bh_m * 0.52:
                    acc_crop = line_mask[top_m[1]:top_m[3], top_m[0]:top_m[2]]
                    acc = _classify_overhead_accent(acc_crop, bw_m, bh_m)
                    if acc in ("vec", "hat"):
                        base_crop = _prep_crop_for_rapid_recognizer(
                            gray, bx0 + bot_m[0], by0 + bot_m[1], bx0 + bot_m[2], by0 + bot_m[3]
                        )
                        try:
                            brec, _ = engine.text_recognizer([base_crop])
                            bt_raw, bsc_raw = brec[0] if brec else ("", 0.0)
                        except Exception:
                            bt_raw, bsc_raw = "", 0.0
                        bt = _recognize_small_math_crop_fallback(
                            bt_raw, float(bsc_raw or 0.0), line_mask[bot_m[1]:bot_m[3], bot_m[0]:bot_m[2]], clf, prefer_digits=False
                        ).strip(".,;:'\"`")
                        if acc == "hat" and bt in ("l", "1", "|", "I"):
                            bt = "i"
                        if bt and len(bt) == 1 and bt.isalpha():
                            math_hits_in_line[ci] = (f"$\\{acc}{{{bt}}}$", 0.94)
                            line_has_strong_math = True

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

        # Marker indre klynger av tette flertegns prosaord (>= 4 tett-kjernede klynger på rad, som `koordinatplanene`)
        # samt HELE 3+-bokstavs prosaord (`in_prose_word_all`, f.eks. `med`, `kulen`, `radius`) slik at `m` i `med`
        # ALDRI erstattes av mattevariabelen `x`, mens `F(x, y, z)` fremdeles bryter ved parenteser/komma!
        in_prose_word_interior = set()
        in_prose_word_all = set()
        if len(alpha_words) >= 1:
            run_s = 0
            tight_word_gap = max(3, int(bh * 0.16))
            while run_s < len(clusters):
                # Ikke ta med små skilletegn/komma eller høye parenteser i prosaord-kjeder
                cs_h = clusters[run_s][3] - clusters[run_s][1]
                cs_w = clusters[run_s][2] - clusters[run_s][0]
                if cs_h <= bh * 0.35 or (cs_h >= bh * 0.72 and cs_w <= cs_h * 0.36):
                    run_s += 1
                    continue
                run_e = run_s + 1
                while run_e < len(clusters) and (clusters[run_e][0] - clusters[run_e - 1][2]) <= tight_word_gap:
                    ce_h = clusters[run_e][3] - clusters[run_e][1]
                    ce_w = clusters[run_e][2] - clusters[run_e][0]
                    if ce_h <= bh * 0.35 or (ce_h >= bh * 0.72 and ce_w <= ce_h * 0.36):
                        break
                    run_e += 1
                if (run_e - run_s) >= 3:
                    for rk in range(run_s, run_e):
                        in_prose_word_all.add(rk)
                if (run_e - run_s) >= 4:
                    for rk in range(run_s + 1, run_e - 1):
                        in_prose_word_interior.add(rk)
                run_s = run_e

        for ci, (cx0, cy0, cx1, cy1, c_area) in enumerate(clusters):
            if ci in math_hits_in_line:
                continue
            cw = cx1 - cx0
            ch = cy1 - cy0
            if cw < 4 or ch < max(5, int(bh * 0.24)):
                continue
            prev_touch = ci > 0 and (cx0 - clusters[ci - 1][2]) <= max(2, int(bh * 0.14))
            next_touch = (ci + 1 < len(clusters)) and (clusters[ci + 1][0] - cx1) <= max(2, int(bh * 0.14))
            # I en ren prosasetning med høy OCR-tillit eller midt inni et 4+-bokstavers prosaord (`koordinatplanene`)
            # skal vi ALDRI bryte opp bokstaver som sitter helt inntil nabobokstaver!
            if (is_clean_prose_line and (prev_touch or next_touch)) or (ci in in_prose_word_interior and prev_touch and next_touch):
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
                if ci in in_prose_word_interior and sym in ("∞", "∝", "ω", "α", "β", "γ", "δ", "ε", "η", "μ", "ν", "ρ", "σ", "τ"):
                    continue
                math_hits_in_line[ci] = (sym, sc)
                if margin >= 0.07 or sym in ("∀", "∃", "∈", "∉", "ℝ", "ℤ", "ℕ", "ℚ", "ℂ", "⇒", "⇔", "→", "≠", "≈", "≡", "±", "÷", "∂", "∇", "∞", "∑", "∏", "∫", "√", "≤", "≥", "⊆", "⊇", "∅"):
                    line_has_strong_math = True

        # Sjekk rene algebra-/KaTeX-ligninger med `=` (f.eks. `x = 0, y = 0, z = 0` eller `2x + y + z = 4`)
        # der RapidOCR ellers dropper kursiv KaTeX `x`, feilleser `2x` som `2c`, eller feilleser kursiv `z` som `2`!
        tall_cl_hs = [float(c[3] - c[1]) for c in clusters if (c[3] - c[1]) >= bh * 0.42]
        line_cap_h = float(np.percentile(tall_cl_hs, 85)) if tall_cl_hs else float(bh * 0.78)
        if not line_has_strong_math and not is_clean_prose_line and ("=" in b_txt_raw or any(op in b_txt_raw for op in ("≤", "≥", "<", ">"))):
            eq_hits_pre = []
            plus_hits_pre = []
            katex_x_pre = []
            for ci, (cx0, cy0, cx1, cy1, _) in enumerate(clusters):
                if ci in math_hits_in_line:
                    continue
                crop_p = line_mask[cy0:cy1, cx0:cx1]
                if _is_equals_sign_crop(crop_p):
                    eq_hits_pre.append(ci)
                elif len(cluster_members[ci]) == 1 and _is_plus_sign_crop(crop_p):
                    plus_hits_pre.append(ci)
                elif len(cluster_members[ci]) == 1 and float(cy1 - cy0) <= line_cap_h * 0.80 and _is_italic_math_x_crop(crop_p):
                    pt = ci > 0 and (cx0 - clusters[ci - 1][2]) <= max(2, int(bh * 0.14))
                    nt = (ci + 1 < len(clusters)) and (clusters[ci + 1][0] - cx1) <= max(2, int(bh * 0.14))
                    if not (pt and nt):
                        katex_x_pre.append(ci)
            if eq_hits_pre and (katex_x_pre or (len(alpha_words) == 0 and plus_hits_pre)):
                for ci_e in eq_hits_pre:
                    math_hits_in_line[ci_e] = ("=", 0.96)
                for ci_p in plus_hits_pre:
                    if len(alpha_words) <= 1:
                        math_hits_in_line[ci_p] = ("+", 0.95)
                for ci_x in katex_x_pre:
                    math_hits_in_line[ci_x] = ("x", 0.94)
                line_has_strong_math = True

        if not force_math_mode and not line_has_strong_math:
            continue
        if not math_hits_in_line and not (row_has_math and not is_clean_prose_line):
            continue

        # Andre runde (nå som linjen er BEKREFTET som mattelinje): fang opp eventuelle greske bokstaver,
        # midtstilt prikkprodukt (`·` i f.eks. `∇ · F`), frittstående `=` / `+`, samt KaTeX kursiv `x` / `z`!
        line_bots = [float(c[3]) for c in clusters if (c[3] - c[1]) >= bh * 0.45]
        line_bot_est = float(_median(line_bots)) if line_bots else float(bh * 0.85)
        line_cy_est = 0.5 * float(bh)
        is_algebra_eq_line = len(alpha_words) <= 1 and ("=" in b_txt_raw or any(v[0] in ("=", "≤", "≥") for v in math_hits_in_line.values()))

        # Først lås `=` og `+` slik at vi kjenner alle operatørnaboer før vi sjekker kursiv `x`/`z`
        for ci, (cx0, cy0, cx1, cy1, c_area) in enumerate(clusters):
            if ci in math_hits_in_line:
                continue
            cw = cx1 - cx0
            ch = cy1 - cy0
            if cw < 3 or ch < 3:
                continue
            # Ikke kjør symbolgjenkjenning inni et tett flertegns prosaord (f.eks. `ne` inni `koordinatplanene` -> `∞`!)
            if ci in in_prose_word_interior:
                continue
            # Midtstilt prikkprodukt `·` (tydelig over grunnlinjen og aldri helt til venstre som et listepunkt)
            if ci > 0 and len(cluster_members[ci]) == 1:
                c_dict = {
                    "w": cw,
                    "h": ch,
                    "cy": 0.5 * (cy0 + cy1),
                    "y1": cy1,
                    "fill": float(c_area) / max(1.0, float(cw * ch)),
                }
                if _is_centered_cdot_cc(c_dict, line_cy_est, line_bot_est, float(bh)):
                    math_hits_in_line[ci] = ("·", 0.94)
                    continue
            # Tynt horisontalt minustegn `-` (kan være bare 2–3 px høyt!) i matteligninger — sjekk FØR `ch < 4`-filteret!
            if (
                len(cluster_members[ci]) == 1
                and 2 <= ch <= max(5, int(line_cap_h * 0.26))
                and cw >= max(7, int(ch * 2.4))
                and (float(c_area) / max(1.0, float(cw * ch))) >= 0.65
                and (is_algebra_eq_line or (row_has_math and len(alpha_words) <= 1))
            ):
                math_hits_in_line[ci] = ("-", 0.95)
                continue
            if cw < 4 or ch < max(4, int(bh * 0.16)):
                continue
            crop = line_mask[cy0:cy1, cx0:cx1]
            if _is_equals_sign_crop(crop):
                math_hits_in_line[ci] = ("=", 0.96)
                continue
            if len(cluster_members[ci]) == 1 and ch >= max(16, int(line_cap_h * 0.90)):
                ab_ch = _classify_angle_bracket_crop(crop)
                if ab_ch is not None:
                    math_hits_in_line[ci] = (ab_ch, 0.95)
                    continue
                # Lås høy avsluttende parentes `)` på rene matteuttrykkslinjer (f.eks. `cos(xy)⟩`) så `y)` ikke slås sammen og mister `y`!
                if (is_algebra_eq_line or (row_has_math and len(alpha_words) <= 1)) and _classify_delimiter_crop(crop) == ")":
                    math_hits_in_line[ci] = (")", 0.95)
                    continue
            if is_algebra_eq_line and len(cluster_members[ci]) == 1 and _is_plus_sign_crop(crop):
                math_hits_in_line[ci] = ("+", 0.95)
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

        # Tredje pass på bekreftet mattelinje: redde KaTeX kursiv `z` og `x` i ekte mattekontekst
        # (f.eks. `(x ≥ 0, y ≥ 0, z ≥ 0)`, `x = 0, y = 0, z = 0`, `2x + y + z = 4`)
        # slik at PP-OCRv4 verken dropper `x` eller forveksler kort kursiv `z` med høyt siffer `2`!
        op_indices = {k for k, (sv, _) in math_hits_in_line.items() if sv in ("=", "≤", "≥", "⩽", "⩾", "+", "-", "·", "×", "≠", "≈", "∈", "⟨", "⟩", ")")}
        for ci, (cx0, cy0, cx1, cy1, _) in enumerate(clusters):
            if ci in math_hits_in_line or ci in in_prose_word_interior or len(cluster_members[ci]) != 1:
                continue
            if ci in in_prose_word_all and (ci - 1) not in op_indices and (ci + 1) not in op_indices:
                continue
            prev_touch = ci > 0 and (cx0 - clusters[ci - 1][2]) <= max(2, int(bh * 0.14))
            next_touch = (ci + 1 < len(clusters)) and (clusters[ci + 1][0] - cx1) <= max(2, int(bh * 0.14))
            # Ikke la `(` / `)` / `,` telle som prosa-naboer som sperrer for `(x, y, z)` i rene matteuttrykk!
            if prev_touch and ci > 0:
                p_h, p_w = clusters[ci - 1][3] - clusters[ci - 1][1], clusters[ci - 1][2] - clusters[ci - 1][0]
                if p_h <= bh * 0.35 or (p_h >= bh * 0.72 and p_w <= p_h * 0.36):
                    prev_touch = False
            if next_touch and (ci + 1 < len(clusters)):
                n_h, n_w = clusters[ci + 1][3] - clusters[ci + 1][1], clusters[ci + 1][2] - clusters[ci + 1][0]
                if n_h <= bh * 0.35 or (n_h >= bh * 0.72 and n_w <= n_h * 0.36):
                    next_touch = False
            if prev_touch and next_touch:
                continue
            near_op = (
                is_algebra_eq_line
                or (row_has_math and len(alpha_words) <= 1)
                or (ci - 1) in op_indices
                or (ci + 1) in op_indices
                or ((ci + 2) in op_indices and (clusters[ci + 1][2] - clusters[ci + 1][0]) <= bh * 0.35)
                or ((ci - 2) in op_indices and (clusters[ci - 1][2] - clusters[ci - 1][0]) <= bh * 0.35)
            )
            if not near_op:
                continue
            crop = line_mask[cy0:cy1, cx0:cx1]
            # Sjekk kursiv `z` FØR `x` + streng x-høyde-sjekk (<= 80 % av versalhøyde hindrer forveksling med versal `N` og siffer `2`!)
            if _is_italic_math_z_crop(crop, line_cap_h, clf):
                math_hits_in_line[ci] = ("z", 0.94)
            elif float(cy1 - cy0) <= line_cap_h * 0.80 and _is_italic_math_x_crop(crop):
                math_hits_in_line[ci] = ("x", 0.94)

        if not math_hits_in_line:
            continue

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
            span_mask = mask[sy0:sy1, sx0:sx1]
            first_c = sub_cl[0]
            first_mask = line_mask[first_c[1]:first_c[3], first_c[0]:first_c[2]]
            is_single_cl = len(sub_cl) == 1
            prev_is_op = (s_idx - 1) in op_indices
            next_is_op = e_idx in op_indices
            adj_op = prev_is_op or next_is_op
            # Send også (span_h, span_w, span_y1_rel, line_cap_h, line_bot_est, bh) for sikker `2` -> `z` og berørende `2x`-redning
            span_geom = (
                float(sub_cl[0][3] - sub_cl[0][1]),
                float(sub_cl[0][2] - sub_cl[0][0]),
                float(sub_cl[0][3]),
                float(line_cap_h),
                float(line_bot_est),
                float(bh),
            )
            pending_rec_tasks.append((rep_idx, slot_idx, crop_bgr, (ox0, oy0, ox1, oy1), span_mask, first_mask, is_single_cl, prev_is_op, next_is_op, adj_op, span_geom))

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
            rec_out = [("", 0.0)] * len(pending_rec_tasks)

        for (rep_idx, slot_idx, _, coords, span_mask, first_mask, is_single_cl, prev_is_op, next_is_op, adj_op, span_geom), (raw_txt, raw_sc) in zip(pending_rec_tasks, rec_out):
            txt = unicodedata.normalize("NFKC", str(raw_txt or "")).strip()
            # Rydd evt. fullwidth-tegn samt CJK-strek `一` (U+4E00) som PP-OCRv4 av og til leser på frittstående `-`
            txt = txt.replace("＋", "+").replace("－", "-").replace("＝", "=").replace("＜", "<").replace("＞", ">")
            if txt == "一":
                txt = "-"
            try:
                sc_f = float(raw_sc)
            except Exception:
                sc_f = 0.0
            # Redde greske/mattesymboler når PP-OCRv4 feilaktig outputter CJK på en 1-klynge mattespan
            if is_single_cl and any(_is_cjk_homoglyph(ch) for ch in txt) and span_mask is not None and span_mask.size > 0:
                gm_sp = clf.classify(span_mask, allowed_symbols=ALL_GREEK_SYMBOLS | {"∞", "∂", "∇", "∅", "∀", "∃", "∈", "∉"}, min_score=0.58, min_margin=0.015, in_math_context=True)
                if gm_sp is not None:
                    txt = gm_sp[0]
                    sc_f = max(sc_f, 0.90)
            # Fjern støy-punktum etter enslig mattevariabel (f.eks. `y.` før `)` i `cos(xy)`)
            if is_single_cl and adj_op and len(txt) == 2 and txt[0].isalpha() and txt[1] == ".":
                txt = txt[0]
            sh_g, sw_g, sy1_g, cap_h_g, bot_g, bh_g = span_geom
            # Rett innledende `O` -> `0` rett etter matteoperator (f.eks. `= O og planet:` -> `= 0 og planet:`, `≥ O)` -> `≥ 0)`)
            if prev_is_op and first_mask is not None and first_mask.size > 0 and re.match(r"^[Oo](?:$|[\s,\)\]\.;:])", txt):
                z_chk = clf.classify_ascii_char(first_mask, allowed_chars={"0", "O"}, min_score=0.72)
                if z_chk is not None and z_chk[0] == "0":
                    txt = "0" + txt[1:]
                    sc_f = max(sc_f, 0.90)
            # En kort, kvadratisk grunnlinje-glyf (x-høyde <= 78 % av tallhøyde, ar >= 0.80) foran `≥`/`≤`/`=`
            # som PP-OCRv4 leste som `'2'` (f.eks. `z ≥ 0` eller `z = 0` ved lav/høy zoom) er ALLTID liten kursiv `z`,
            # aldri et ekte fullhøyde-siffer `2`!
            if (
                is_single_cl
                and adj_op
                and txt in ("2", "Z")
                and sh_g <= cap_h_g * 0.78
                and (sw_g / max(1.0, sh_g)) >= 0.80
                and sy1_g >= bot_g - bh_g * 0.16
            ):
                txt = "z"
                sc_f = max(sc_f, 0.90)
            # Sjekk berørende koeffisient + KaTeX `x` (f.eks. `2x` i `2x + y + z = 4` lest som `'2'`, `'2c'` eller CJK `'2起'` ved lav skalering!)
            if (
                is_single_cl
                and next_is_op
                and span_mask is not None
                and span_mask.size > 0
                and (sw_g / max(1.0, sh_g)) >= 1.15
                and (re.match(r"^[0-9][caer]?$", txt) or any(_is_cjk_homoglyph(ch) for ch in txt))
            ):
                col_s2 = (span_mask > 0).sum(axis=0)
                w_sm = span_mask.shape[1]
                v_lo2 = max(2, int(round(w_sm * 0.36)))
                v_hi2 = min(w_sm - 5, int(round(w_sm * 0.62)))
                if v_hi2 > v_lo2:
                    sx2 = v_lo2 + int(np.argmin(col_s2[v_lo2:v_hi2])) + 1
                    lp2 = span_mask[:, :sx2]
                    rp2 = span_mask[:, sx2:]
                    lys2, lxs2 = np.where(lp2 > 0)
                    rys2, rxs2 = np.where(rp2 > 0)
                    if len(lxs2) >= 8 and len(rxs2) >= 10:
                        l_c2 = lp2[int(lys2.min()):int(lys2.max()) + 1, int(lxs2.min()):int(lxs2.max()) + 1]
                        r_c2 = rp2[int(rys2.min()):int(rys2.max()) + 1, int(rxs2.min()):int(rxs2.max()) + 1]
                        d_c2 = clf.classify_ascii_char(l_c2, allowed_chars=set("0123456789"), min_score=0.58)
                        r_ar2 = float(r_c2.shape[1]) / max(1.0, float(r_c2.shape[0]))
                        if d_c2 is not None and (_is_italic_math_x_crop(r_c2) or ((txt.endswith("c") or any(_is_cjk_homoglyph(ch) for ch in txt)) and 0.80 <= r_ar2 <= 1.35)):
                            txt = f"{d_c2[0]}x"
                            sc_f = max(sc_f, 0.90)
            # Redde enslige sifre/variabler rett ved matteoperator (f.eks. `2` i `2x`, `4` i `= 4`)
            if is_single_cl and adj_op and (not txt or sc_f < 0.25) and span_mask is not None and span_mask.size > 0:
                fb_t = _recognize_small_math_crop_fallback(txt, sc_f, span_mask, clf, prefer_digits=True).strip(".,;:'\"`")
                if fb_t:
                    txt = fb_t
                    sc_f = max(sc_f, 0.80)
            # Legg inn manglende mellomrom etter komma i matte-spenn (`0,y` -> `0, y`) og fjern støy-punktum `0.,` -> `0,`
            if adj_op:
                txt = txt.replace(".,", ",")
                txt = re.sub(r"([0-9]),([A-Za-z])", r"\1, \2", txt)
            if txt and sc_f >= 0.15:
                ox0, oy0, ox1, oy1 = coords
                replacements[rep_idx][1][slot_idx] = _make_box(ox0, oy0, ox1, oy1, txt, sc_f)

    # Erstatt de gamle linjeboksene i omvendt indeksrekkefølge (slå sammen tett koeffisient+variabel som `2` + `x` -> `2x`)
    for bi, new_list in reversed(replacements):
        valid = [nb for nb in new_list if nb is not None and nb["text"].strip()]
        merged_valid = []
        for nb in valid:
            if merged_valid:
                prev_b = merged_valid[-1]
                gap_orig = nb["left"] - prev_b["right"]
                if (
                    nb["text"] in ("x", "y", "z")
                    and gap_orig <= max(3.5, prev_b["height"] * 0.28)
                    and (re.match(r"^\d+$", prev_b["text"]) or prev_b["text"].endswith(("(", "x", "y", "z")))
                ):
                    prev_b["text"] = prev_b["text"] + nb["text"]
                    prev_b["right"] = max(prev_b["right"], nb["right"])
                    prev_b["width"] = max(1.0, prev_b["right"] - prev_b["left"])
                    continue
                if (
                    gap_orig <= max(4.0, prev_b["height"] * 0.30)
                    and (
                        (prev_b["text"] == "⟨" and nb["text"] == "-")
                        or (nb["text"] in (")", ",", ".") and prev_b["text"].endswith(("x", "y", "z")))
                        or (nb["text"].startswith(",") and prev_b["text"].endswith(("x", "y", "z")))
                    )
                ):
                    prev_b["text"] = prev_b["text"] + nb["text"]
                    prev_b["right"] = max(prev_b["right"], nb["right"])
                    prev_b["width"] = max(1.0, prev_b["right"] - prev_b["left"])
                    continue
            merged_valid.append(nb)
        if merged_valid:
            boxes[bi : bi + 1] = merged_valid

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

        is_integral = op_txt in ("∫", "∬", "∭", "∮", "∯", "∰")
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


def _attach_math_scripts(
    boxes: List[dict],
    ref_h: float,
    mask: Optional[np.ndarray] = None,
    scale: float = 1.0,
    border_px: float = 0.0,
) -> None:
    if len(boxes) < 2:
        return
    has_any_math = any(
        _has_math_symbol(b["text"])
        or "\\frac" in b["text"]
        or "\\sqrt" in b["text"]
        or "\\begin{" in b["text"]
        or "$" in b["text"]
        for b in boxes
    )
    if not has_any_math:
        return

    boxes.sort(key=lambda b: (b["center_y"], b["left"]))

    # 1. Splitt senket indeks som DBNet limte på starten av neste ord-boks (f.eks. `[λ]` + `['1 og']` -> `[$λ_1$]` + `['og']`!)
    if cv2 is not None and mask is not None and mask.size > 0:
        H, W = mask.shape[:2]
        for i, base in enumerate(boxes):
            bt = base["text"].strip()
            if not bt or len(bt) > 2 or bt in BIG_OPERATORS or "$" in bt:
                continue
            if not (_has_math_symbol(bt) or (len(bt) == 1 and bt.isalpha())):
                continue
            for j, nxt in enumerate(boxes):
                if j == i:
                    continue
                nt = nxt["text"].strip()
                m = re.match(r"^([0-9]{1,2}|[ijkmn])\s+(.+)$", nt)
                if not m:
                    continue
                gap_x = nxt["left"] - base["right"]
                if not (-ref_h * 0.20 <= gap_x <= ref_h * 0.48):
                    continue
                if abs(nxt["center_y"] - base["center_y"]) > max(base["height"], nxt["height"]) * 0.70:
                    continue
                # Verifiser i piksler at første tegn i `nxt` ligger lavere enn basen `base`
                nx0 = max(0, int(math.floor(nxt["left"] * scale + border_px)) - 1)
                ny0 = max(0, int(math.floor(nxt["top"] * scale + border_px)) - 2)
                nx1 = min(W, int(math.ceil((nxt["left"] + max(8.0, ref_h * 1.1)) * scale + border_px)) + 2)
                ny1 = min(H, int(math.ceil(nxt["bottom"] * scale + border_px)) + 2)
                if nx1 <= nx0 + 2 or ny1 <= ny0 + 2:
                    continue
                sub_m = mask[ny0:ny1, nx0:nx1]
                nl, _, st_cc, _ = cv2.connectedComponentsWithStats(sub_m, connectivity=8)
                first_cc = None
                for k in range(1, nl):
                    if int(st_cc[k, cv2.CC_STAT_AREA]) < 4:
                        continue
                    cx0 = nx0 + int(st_cc[k, cv2.CC_STAT_LEFT])
                    cy0 = ny0 + int(st_cc[k, cv2.CC_STAT_TOP])
                    cx1 = cx0 + int(st_cc[k, cv2.CC_STAT_WIDTH])
                    cy1 = cy0 + int(st_cc[k, cv2.CC_STAT_HEIGHT])
                    if first_cc is None or cx0 < first_cc[0]:
                        first_cc = (cx0, cy0, cx1, cy1)
                if first_cc is None:
                    continue
                sub_top_o = (first_cc[1] - border_px) / scale
                sub_bot_o = (first_cc[3] - border_px) / scale
                sub_right_o = (first_cc[2] - border_px) / scale
                sub_h_o = sub_bot_o - sub_top_o
                if (
                    sub_h_o <= base["height"] * 0.85
                    and sub_top_o >= base["top"] + base["height"] * 0.22
                    and sub_bot_o >= base["bottom"] + base["height"] * 0.05
                ):
                    sub_tok = m.group(1)
                    rest_txt = m.group(2).strip()
                    st_fmt = sub_tok if len(sub_tok) == 1 else f"{{{sub_tok}}}"
                    base["text"] = f"${bt}_{st_fmt}$"
                    base["right"] = max(base["right"], sub_right_o)
                    base["bottom"] = max(base["bottom"], sub_bot_o)
                    base["width"] = max(1.0, base["right"] - base["left"])
                    base["height"] = max(1.0, base["bottom"] - base["top"])
                    nxt["text"] = rest_txt
                    nxt["left"] = max(nxt["left"], sub_right_o + 2.0)
                    nxt["width"] = max(1.0, nxt["right"] - nxt["left"])
                    break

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

    ref_h = _median([b["height"] for b in boxes if b["height"] >= 6.0]) if boxes else 16.0
    ref_h = max(8.0, min(64.0, ref_h))
    ref_h_prep = ref_h * scale

    # -1. Inline stablede brøker (f.eks. `(1/3, 1/5, 1/5, 2/15, 2/15)`) INNI brede linjebokser!
    math_hits += _detect_inline_fractions_in_boxes(
        engine, gray, mask, boxes, clf, scale, border_px, ref_h_prep
    )

    # -0.5. Inline hevet/senket skrift (`A^{-1}`, `PDP^{-1}`, `A^4`, `λ_1`, `λ_2`) INNI brede linjebokser!
    math_hits += _detect_inline_scripts_in_boxes(
        engine, gray, mask, boxes, clf, scale, border_px, ref_h_prep
    )

    # 0. Splitt og gjenkjenn mattesymboler INNI brede linjebokser (løser ∀, ∈, ℝ, ∃, ⇒, ≠, ÷, ∂, ∇, ∞, ⊆, ≈, ± i setninger!)
    math_hits += _refine_math_lines_by_glyph_split(
        engine, gray, mask, boxes, clf, scale, border_px, force_math_mode
    )

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_l <= 1 or num_l > 4500:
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
        if h > max(260.0 * scale, ref_h_prep * 14.0) or w > W * 0.72:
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

    # 0b. Høye matriser og vektorer med parenteser/klammer (`( ... )`, `[ ... ]`, `{ ... }`, `| ... |`)
    math_hits += _detect_matrices_and_tall_delimiters(
        engine, gray, mask, comps, labels, boxes, clf, scale, border_px, ref_h_prep, consumed
    )

    # 0c. Display-ligninger med store operatorer (`∫`, `∫∫`, `∮`, `∑`, `∏` i både KaTeX og Cambria Math)
    math_hits += _detect_display_big_op_equations(
        engine, gray, mask, comps, labels, boxes, clf, scale, border_px, ref_h_prep, consumed
    )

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
        "e": {"∈", "ε"}, "a": {"α", "∂"}, "d": {"∂", "δ"}, "6": {"∂"}, "o": {"∂", "σ"}, "b": {"β"}, "y": {"γ", "ψ"},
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
        _attach_math_scripts(boxes, ref_h, mask=mask, scale=scale, border_px=border_px)

    # E. Horisontale brøkstreker (\frac{teller}{nevner}) — hopp over streker som allerede er dekket av eksisterende symbolbokser (f.eks. understreken i ≤/≥)!
    frac_hits = _detect_horizontal_fractions(comps, boxes, scale, border_px, ref_h_prep, W, consumed)
    math_hits += frac_hits

    # F. Knytt øvre/nedre grenser til ∑, ∏, ∫, ∬, ∮, ⋃, ⋂, lim
    _attach_big_operator_limits(boxes, ref_h)

    # G. Andre runde scripts (f.eks. eksponent på parentes eller brøk)
    if math_hits > 0 or force_math_mode:
        _attach_math_scripts(boxes, ref_h, mask=mask, scale=scale, border_px=border_px)

    # H. Pikselverifisert retting av KaTeX kursiv `𝑥` feillest som `c` (`cy-planet` -> `xy-planet`, `deretter c.` -> `deretter x.`)
    _fix_italic_x_misread_as_c(mask, boxes, scale, border_px)

    return boxes, math_hits
