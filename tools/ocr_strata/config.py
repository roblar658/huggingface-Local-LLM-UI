"""Central configuration for fonts, styles, strata, model, and training."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FontFamilySpec:
    """Specification of a free-license font family with 4 static style files."""

    name: str
    slug: str
    license_name: str
    license_url: str
    category: str  # sans-serif, serif, scientific-sans
    regular: str
    bold: str
    italic: str
    bold_italic: str

    def style_filename(self, bold: bool, italic: bool) -> str:
        if bold and italic:
            return self.bold_italic
        if bold:
            return self.bold
        if italic:
            return self.italic
        return self.regular


# 10 widely used free-license font families covering modern UI/web sans-serif,
# classic serif, humanist sans, scientific Unicode, and publication/LaTeX serif.
# Every family provides all 4 static weight/slant TTF files (Regular, Bold, Italic, BoldItalic).
FREE_FONT_FAMILIES: Tuple[FontFamilySpec, ...] = (
    FontFamilySpec(
        name="Roboto",
        slug="Roboto",
        license_name="SIL Open Font License 1.1",
        license_url="https://scripts.sil.org/OFL",
        category="sans-serif",
        regular="Roboto-Regular.ttf",
        bold="Roboto-Bold.ttf",
        italic="Roboto-Italic.ttf",
        bold_italic="Roboto-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="Open Sans",
        slug="OpenSans",
        license_name="SIL Open Font License 1.1",
        license_url="https://scripts.sil.org/OFL",
        category="sans-serif",
        regular="OpenSans-Regular.ttf",
        bold="OpenSans-Bold.ttf",
        italic="OpenSans-Italic.ttf",
        bold_italic="OpenSans-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="Noto Sans",
        slug="NotoSans",
        license_name="SIL Open Font License 1.1",
        license_url="https://scripts.sil.org/OFL",
        category="sans-serif",
        regular="NotoSans-Regular.ttf",
        bold="NotoSans-Bold.ttf",
        italic="NotoSans-Italic.ttf",
        bold_italic="NotoSans-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="Noto Serif",
        slug="NotoSerif",
        license_name="SIL Open Font License 1.1",
        license_url="https://scripts.sil.org/OFL",
        category="serif",
        regular="NotoSerif-Regular.ttf",
        bold="NotoSerif-Bold.ttf",
        italic="NotoSerif-Italic.ttf",
        bold_italic="NotoSerif-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="DejaVu Sans",
        slug="DejaVuSans",
        license_name="Bitstream Vera / DejaVu Free License",
        license_url="https://dejavu-fonts.github.io/License.html",
        category="scientific-sans",
        regular="DejaVuSans.ttf",
        bold="DejaVuSans-Bold.ttf",
        italic="DejaVuSans-Oblique.ttf",
        bold_italic="DejaVuSans-BoldOblique.ttf",
    ),
    FontFamilySpec(
        name="Inter",
        slug="Inter",
        license_name="SIL Open Font License 1.1",
        license_url="https://scripts.sil.org/OFL",
        category="ui-sans",
        regular="Inter-Regular.ttf",
        bold="Inter-Bold.ttf",
        italic="Inter-Italic.ttf",
        bold_italic="Inter-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="Lato",
        slug="Lato",
        license_name="SIL Open Font License 1.1",
        license_url="https://scripts.sil.org/OFL",
        category="humanist-sans",
        regular="Lato-Regular.ttf",
        bold="Lato-Bold.ttf",
        italic="Lato-Italic.ttf",
        bold_italic="Lato-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="Ubuntu",
        slug="Ubuntu",
        license_name="Ubuntu Font Licence 1.0",
        license_url="https://ubuntu.com/legal/font-licence",
        category="humanist-sans",
        regular="Ubuntu-Regular.ttf",
        bold="Ubuntu-Bold.ttf",
        italic="Ubuntu-Italic.ttf",
        bold_italic="Ubuntu-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="DejaVu Serif",
        slug="DejaVuSerif",
        license_name="Bitstream Vera / DejaVu Free License",
        license_url="https://dejavu-fonts.github.io/License.html",
        category="classic-serif",
        regular="DejaVuSerif.ttf",
        bold="DejaVuSerif-Bold.ttf",
        italic="DejaVuSerif-Italic.ttf",
        bold_italic="DejaVuSerif-BoldItalic.ttf",
    ),
    FontFamilySpec(
        name="STIX General",
        slug="STIXGeneral",
        license_name="SIL Open Font License 1.1",
        license_url="https://scripts.sil.org/OFL",
        category="math-serif",
        regular="STIXGeneral.ttf",
        bold="STIXGeneralBol.ttf",
        italic="STIXGeneralItalic.ttf",
        bold_italic="STIXGeneralBolIta.ttf",
    ),
)

MATH_FALLBACK_FONT = FontFamilySpec(
    name="STIX General",
    slug="STIXGeneral",
    license_name="SIL Open Font License 1.1",
    license_url="https://scripts.sil.org/OFL",
    category="math",
    regular="STIXGeneral.ttf",
    bold="STIXGeneralBol.ttf",
    italic="STIXGeneralItalic.ttf",
    bold_italic="STIXGeneralBolIta.ttf",
)

KATEX_MAIN_FONT = FontFamilySpec(
    name="KaTeX Main (Computer Modern)",
    slug="KaTeX",
    license_name="SIL Open Font License 1.1",
    license_url="https://scripts.sil.org/OFL",
    category="tex-math",
    regular="KaTeX_Main-Regular.ttf",
    bold="KaTeX_Main-Bold.ttf",
    italic="KaTeX_Math-Italic.ttf",
    bold_italic="KaTeX_Math-BoldItalic.ttf",
)


@dataclass(frozen=True)
class StyleSpec:
    """One of the 2^3 = 8 combinations of bold, italic, and underline."""

    bold: bool
    italic: bool
    underline: bool

    @property
    def code(self) -> str:
        return f"b{int(self.bold)}_i{int(self.italic)}_u{int(self.underline)}"

    @property
    def label(self) -> str:
        parts = []
        if self.bold:
            parts.append("bold")
        if self.italic:
            parts.append("italic")
        if self.underline:
            parts.append("underline")
        return "+".join(parts) if parts else "regular"


ALL_STYLES: Tuple[StyleSpec, ...] = tuple(
    StyleSpec(bold=b, italic=i, underline=u)
    for b, i, u in product((False, True), (False, True), (False, True))
)

DEFAULT_FONT_SIZES: Tuple[int, ...] = (14, 18, 24, 30, 38)

MATH_SUBCATEGORIES: Tuple[str, ...] = (
    "integral",
    "double_integral",
    "vector_calculus",
    "matrix",
    "vector",
    "fraction",
    "operators_relations",
)


@dataclass
class StrataConfig:
    """Configuration for stratified dataset construction and splitting."""

    fonts: Tuple[str, ...] = tuple(f.slug for f in FREE_FONT_FAMILIES)
    sizes: Tuple[int, ...] = DEFAULT_FONT_SIZES
    styles: Tuple[StyleSpec, ...] = ALL_STYLES
    math_subcategories: Tuple[str, ...] = MATH_SUBCATEGORIES

    # Samples per fine-grained stratum (total strata = 200 text + 200 greek + 240 math = 640)
    samples_per_text_stratum: int = 16
    samples_per_greek_stratum: int = 16
    samples_per_math_stratum: int = 16

    # Stratified split fractions: Train / Validation (verifisering) / Test
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Canvas geometry (grayscale H x W preserving multi-size readability + 2D math)
    image_height: int = 96
    image_width: int = 384

    seed: int = 42

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")
        for name, n in (
            ("text", self.samples_per_text_stratum),
            ("greek", self.samples_per_greek_stratum),
            ("math", self.samples_per_math_stratum),
        ):
            if n < 3:
                raise ValueError(
                    f"samples_per_{name}_stratum must be >= 3 to guarantee "
                    f"train, validation, and test samples in every stratum (got {n})."
                )

    @property
    def num_text_strata(self) -> int:
        return len(self.fonts) * len(self.sizes) * len(self.styles)

    @property
    def num_greek_strata(self) -> int:
        return len(self.fonts) * len(self.sizes) * len(self.styles)

    @property
    def num_math_strata(self) -> int:
        return len(self.math_subcategories) * len(self.sizes) * len(self.styles)

    @property
    def total_strata(self) -> int:
        return self.num_text_strata + self.num_greek_strata + self.num_math_strata


@dataclass
class ModelConfig:
    """2D CNN + Transformer Encoder-Decoder OCR architecture parameters."""

    image_height: int = 96
    image_width: int = 384
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 3
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 80
    use_aux_heads: bool = True  # Auxiliary heads for domain & style (bold/italic/underline)
    num_fonts: int = len(FREE_FONT_FAMILIES)
    horizontal_stride: int = 4  # 4 -> 96 horizontal cols (sharp ll/nn/mm/i separation); 8 -> legacy 48 cols
    vertical_grid: int = 6      # 6 -> 6x96 (576 tokens, 16px/row for 3x3 matrices & nested fractions); 4 -> legacy 4x96


@dataclass
class TrainConfig:
    """Hyperparameters for stratified OCR training."""

    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 1e-3
    min_lr: float = 2e-5
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    aux_loss_weight: float = 0.15
    early_stopping_patience: int = 8
    num_workers: int = 0  # Windows-safe default; RAM preloading removes disk I/O bottleneck
    preload_to_ram: bool = True
    use_amp: bool = True
    use_ema: bool = True
    ema_decay: float = 0.996
    adaptive_strata_reweighting: bool = True
    adaptive_reweight_alpha: float = 0.4
    seed: int = 42
    checkpoint_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "checkpoints")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    fonts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "fonts")
