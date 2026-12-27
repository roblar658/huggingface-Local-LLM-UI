"""Unified atomic tokenizer for Latin/Norwegian text, Greek symbols, and 2D LaTeX math.

Follows strict ML featurization hygiene: vocabulary is fit ONLY on the training split.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .symbols import LATEX_ATOMIC_TOKENS


PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)


# Compile longest-match-first regex for atomic LaTeX commands before single characters
_SORTED_LATEX = sorted(LATEX_ATOMIC_TOKENS, key=len, reverse=True)
_TOKEN_PATTERN = re.compile(
    "|".join(re.escape(tok) for tok in _SORTED_LATEX) + r"|.",
    flags=re.DOTALL,
)


def tokenize_expression(text: str) -> List[str]:
    """Split a target string into atomic OCR tokens (LaTeX commands + characters)."""
    return _TOKEN_PATTERN.findall(text)


def detokenize_expression(tokens: Sequence[str]) -> str:
    """Reconstruct string from atomic tokens, skipping special tokens."""
    special = set(SPECIAL_TOKENS)
    return "".join(t for t in tokens if t not in special)


class OCRTokenizer:
    """Reversible token-to-ID mapping fit strictly on training labels."""

    def __init__(self, token_to_id: Dict[str, int] | None = None) -> None:
        if token_to_id is None:
            self.token_to_id: Dict[str, int] = {
                tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)
            }
        else:
            self.token_to_id = dict(token_to_id)
        self.id_to_token: Dict[int, str] = {v: k for k, v in self.token_to_id.items()}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def fit(cls, train_texts: Iterable[str]) -> "OCRTokenizer":
        """Fit vocabulary strictly on training texts (deterministic sorted order)."""
        seen = set()
        for text in train_texts:
            seen.update(tokenize_expression(text))
        token_to_id = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        for tok in sorted(seen):
            if tok not in token_to_id:
                token_to_id[tok] = len(token_to_id)
        return cls(token_to_id)

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokenize_expression(text)]
        if add_special:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode_tokens(self, ids: Sequence[int], stop_at_eos: bool = True) -> List[str]:
        tokens: List[str] = []
        for idx in ids:
            idx_int = int(idx)
            if idx_int == self.pad_id or idx_int == self.bos_id:
                continue
            if stop_at_eos and idx_int == self.eos_id:
                break
            tokens.append(self.id_to_token.get(idx_int, UNK_TOKEN))
        return tokens

    def decode(self, ids: Sequence[int], stop_at_eos: bool = True) -> str:
        return detokenize_expression(self.decode_tokens(ids, stop_at_eos=stop_at_eos))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump({"token_to_id": self.token_to_id}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "OCRTokenizer":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["token_to_id"])
