"""Complete symbol inventories: Latin + Norwegian, ALL 55 Greek symbols, and Math symbols."""

from __future__ import annotations

from typing import Dict, Tuple


# Standard Latin + Norwegian characters + digits + common punctuation
LATIN_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZÆØÅ"
LATIN_LOWER = "abcdefghijklmnopqrstuvwxyzæøå"
DIGITS = "0123456789"
PUNCTUATION = ".,:;!?+-–=()[]/%'\"•*_"

# All 24 uppercase Greek letters (U+0391..U+03A9 excluding unused U+03A2)
GREEK_UPPER: Tuple[str, ...] = (
    "Α", "Β", "Γ", "Δ", "Ε", "Ζ", "Η", "Θ",
    "Ι", "Κ", "Λ", "Μ", "Ν", "Ξ", "Ο", "Π",
    "Ρ", "Σ", "Τ", "Υ", "Φ", "Χ", "Ψ", "Ω",
)

# All 25 lowercase Greek letters including final sigma ς (U+03B1..U+03C9)
GREEK_LOWER: Tuple[str, ...] = (
    "α", "β", "γ", "δ", "ε", "ζ", "η", "θ",
    "ι", "κ", "λ", "μ", "ν", "ξ", "ο", "π",
    "ρ", "ς", "σ", "τ", "υ", "φ", "χ", "ψ", "ω",
)

# 6 standard mathematical Greek glyph variants
GREEK_MATH_VARIANTS: Tuple[str, ...] = (
    "ϵ",  # U+03F5 lunate epsilon (\varepsilon)
    "ϑ",  # U+03D1 theta symbol (\vartheta)
    "ϕ",  # U+03D5 straight phi (\varphi)
    "ϖ",  # U+03D6 pi symbol (\varpi)
    "ϱ",  # U+03F1 rho symbol (\varrho)
    "ϰ",  # U+03F0 kappa symbol (\varkappa)
)

ALL_GREEK_SYMBOLS: Tuple[str, ...] = GREEK_UPPER + GREEK_LOWER + GREEK_MATH_VARIANTS

# Uppercase Greek letters that are visually distinct from Latin uppercase letters
GREEK_UPPER_DISTINCT: Tuple[str, ...] = (
    "Γ", "Δ", "Θ", "Λ", "Ξ", "Π", "Σ", "Φ", "Ψ", "Ω",
)

# Uppercase Greek letters that are homoglyphs with Latin capitals (paired with lowercase in OCR samples)
GREEK_UPPER_HOMOGLYPHS: Tuple[Tuple[str, str], ...] = (
    ("Α", "α"),
    ("Β", "β"),
    ("Ε", "ε"),
    ("Ζ", "ζ"),
    ("Η", "η"),
    ("Ι", "ι"),
    ("Κ", "κ"),
    ("Μ", "μ"),
    ("Ν", "ν"),
    ("Ο", "ο"),
    ("Ρ", "ρ"),
    ("Τ", "τ"),
    ("Υ", "υ"),
    ("Χ", "χ"),
)

GREEK_NAMES: Dict[str, str] = {
    "Α": "Alpha", "α": "alpha",
    "Β": "Beta", "β": "beta",
    "Γ": "Gamma", "γ": "gamma",
    "Δ": "Delta", "δ": "delta",
    "Ε": "Epsilon", "ε": "epsilon", "ϵ": "varepsilon",
    "Ζ": "Zeta", "ζ": "zeta",
    "Η": "Eta", "η": "eta",
    "Θ": "Theta", "θ": "theta", "ϑ": "vartheta",
    "Ι": "Iota", "ι": "iota",
    "Κ": "Kappa", "κ": "kappa", "ϰ": "varkappa",
    "Λ": "Lambda", "λ": "lambda",
    "Μ": "Mu", "μ": "mu",
    "Ν": "Nu", "ν": "nu",
    "Ξ": "Xi", "ξ": "xi",
    "Ο": "Omicron", "ο": "omicron",
    "Π": "Pi", "π": "pi", "ϖ": "varpi",
    "Ρ": "Rho", "ρ": "rho", "ϱ": "varrho",
    "Σ": "Sigma", "σ": "sigma", "ς": "final_sigma",
    "Τ": "Tau", "τ": "tau",
    "Υ": "Upsilon", "υ": "upsilon",
    "Φ": "Phi", "φ": "phi", "ϕ": "varphi",
    "Χ": "Chi", "χ": "chi",
    "Ψ": "Psi", "ψ": "psi",
    "Ω": "Omega", "ω": "omega",
}

# Comprehensive mathematical Unicode symbols (relations, operators, logic, sets, calculus, geometry)
MATH_UNICODE_SYMBOLS: Tuple[str, ...] = (
    # Integrals (single, double, triple, quadruple, closed contour/surface/volume) & big operators
    "∫", "∬", "∭", "⨌", "∮", "∯", "∰", "⋯", "∑", "∏", "√",
    # Calculus & analysis
    "∂", "∇", "∞", "∝",
    # Arithmetic & binary operators
    "±", "∓", "×", "÷", "·", "⊗", "⊕",
    # Relations & equality
    "≤", "≥", "≠", "≈", "≡", "∼",
    # Set theory & logic
    "∀", "∃", "¬", "∧", "∨", "∈", "∉", "⊂", "⊃", "⊆", "⊇", "∪", "∩", "∅",
    # Arrows
    "→", "←", "↔", "⇒", "⇐", "⇔",
    # Geometry & brackets
    "⊥", "∥", "∠", "°", "⟨", "⟩", "⌊", "⌋", "⌈", "⌉",
)

# Canonical atomic LaTeX tokens used for structured 2D math expressions
LATEX_ATOMIC_TOKENS: Tuple[str, ...] = (
    r"\begin{pmatrix}",
    r"\end{pmatrix}",
    r"\begin{bmatrix}",
    r"\end{bmatrix}",
    r"\begin{vmatrix}",
    r"\end{vmatrix}",
    r"\overrightarrow",
    r"\idotsint",
    r"\partial",
    r"\mathbf",
    r"\iiiint",
    r"\oiiint",
    r"\iiint",
    r"\oiint",
    r"\infty",
    r"\nabla",
    r"\iint",
    r"\oint",
    r"\frac",
    r"\sqrt",
    r"\prod",
    r"\cdot",
    r"\int",
    r"\sum",
    r"\lim",
    r"\vec",
    r"\hat",
    r"\bar",
    r"\sin",
    r"\cos",
    r"\tan",
    r"\exp",
    r"\log",
    r"\det",
    r"\ln",
    r"\to",
    r"\\",
    r"\|",
    "[COPY]",
)
