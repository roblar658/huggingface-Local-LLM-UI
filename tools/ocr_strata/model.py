"""2D ResNet-CNN + Transformer Encoder-Decoder OCR architecture.

Designed for multi-scale typography (5 fonts x 5 sizes x 8 bold/italic/underline styles),
all 55 Greek symbols, and 2D mathematical expressions (integrals, double integrals,
matrices, vectors, fractions, roots, sums, limits).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class ResidualBlock2D(nn.Module):
    """Standard 2D ResNet block with optional downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class PositionalEncoding2D(nn.Module):
    """Fixed 2D sinusoidal positional encoding for (H', W') visual feature maps."""

    def __init__(self, d_model: int, max_h: int = 32, max_w: int = 96) -> None:
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model must be divisible by 4 for 2D sinusoidal PE, got {d_model}")
        half_d = d_model // 2
        div = torch.exp(torch.arange(0, half_d, 2, dtype=torch.float32) * (-math.log(10000.0) / half_d))

        pos_y = torch.arange(max_h, dtype=torch.float32).unsqueeze(1)
        pe_y = torch.zeros(max_h, half_d)
        pe_y[:, 0::2] = torch.sin(pos_y * div)
        pe_y[:, 1::2] = torch.cos(pos_y * div)

        pos_x = torch.arange(max_w, dtype=torch.float32).unsqueeze(1)
        pe_x = torch.zeros(max_w, half_d)
        pe_x[:, 0::2] = torch.sin(pos_x * div)
        pe_x[:, 1::2] = torch.cos(pos_x * div)

        # Combine into (1, max_h, max_w, d_model)
        pe = torch.zeros(1, max_h, max_w, d_model)
        pe[0, :, :, :half_d] = pe_y.unsqueeze(1).expand(max_h, max_w, half_d)
        pe[0, :, :, half_d:] = pe_x.unsqueeze(0).expand(max_h, max_w, half_d)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H', W') -> returns (B, H'*W', C)
        b, c, h, w = feat.shape
        x = feat.permute(0, 2, 3, 1)  # (B, H', W', C)
        x = x + self.pe[:, :h, :w, :c]
        return x.reshape(b, h * w, c)


class PositionalEncoding1D(nn.Module):
    """Standard 1D sinusoidal positional encoding for decoder token sequences."""

    def __init__(self, d_model: int, max_len: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(1, max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class StratifiedOCRModel(nn.Module):
    """2D CNN + Transformer Encoder-Decoder with optional auxiliary domain/font/style heads."""

    def __init__(self, vocab_size: int, pad_id: int, config: ModelConfig) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.config = config
        d = config.d_model

        # 2D Visual CNN backbone:
        #   - horizontal_stride=4, vertical_grid=6 (default): stride (16, 4) -> 96x384 becomes 6x96 = 576 tokens.
        #     Gives 2x horizontal resolution (4px/col for ll/nn/mm/i) AND 6 vertical bands (16px/row for 3x3
        #     matrices, nested matrix fractions, 14px superscripts/subscripts, Greek diacritics & underlines).
        #   - horizontal_stride=4, vertical_grid=4 (legacy v2-v5): stride (24, 4) -> 4x96 = 384 tokens.
        #   - horizontal_stride=8 (legacy v1): stride (16, 8) -> 6x48 = 288 tokens.
        if getattr(config, "horizontal_stride", 8) == 4:
            v_pool = 2 if getattr(config, "vertical_grid", 4) == 6 else 3
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),  # 48 x 192
                nn.BatchNorm2d(32),
                nn.GELU(),
                ResidualBlock2D(32, 64, stride=(2, 2)),                                 # 24 x 96
                ResidualBlock2D(64, 128, stride=(2, 1)),                                # 12 x 96
                nn.MaxPool2d(kernel_size=(v_pool, 1), stride=(v_pool, 1)),              # 6x96 or 4x96
                ResidualBlock2D(128, d, stride=(1, 1)),                                 # 6x96 or 4x96
            )
            self.pos_2d = PositionalEncoding2D(d, max_h=32, max_w=128)
        else:
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                ResidualBlock2D(32, 64, stride=(2, 2)),
                ResidualBlock2D(64, 128, stride=(2, 2)),
                ResidualBlock2D(128, 192, stride=(2, 1)),
                ResidualBlock2D(192, d, stride=(1, 1)),
            )
            self.pos_2d = PositionalEncoding2D(d, max_h=32, max_w=96)
        self.enc_drop = nn.Dropout(config.dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=config.num_encoder_layers,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False,
        )

        # Autoregressive Transformer Decoder
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.pos_1d = PositionalEncoding1D(d, max_len=max(256, config.max_seq_len + 8), dropout=config.dropout)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=config.num_decoder_layers, norm=nn.LayerNorm(d))
        self.lm_head = nn.Linear(d, vocab_size)

        # Auxiliary multi-task heads (domain: 3, style [bold, italic, underline]: 3, font: num_fonts)
        self.use_aux_heads = config.use_aux_heads
        if self.use_aux_heads:
            self.domain_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 3))
            self.style_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 3))
            self.font_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, config.num_fonts))

        self._init_parameters()

    def _init_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode_images(self, images: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        feat = self.cnn(images)  # (B, D, H', W')
        tokens = self.enc_drop(self.pos_2d(feat))  # (B, S, D)
        memory = self.encoder(tokens)  # (B, S, D)

        aux: Dict[str, torch.Tensor] = {}
        if self.use_aux_heads:
            pooled = memory.mean(dim=1)
            aux["domain_logits"] = self.domain_head(pooled)
            aux["style_logits"] = self.style_head(pooled)
            aux["font_logits"] = self.font_head(pooled)
        return memory, aux

    def decode_step(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = tgt_tokens.size(1)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=tgt_tokens.device),
            diagonal=1,
        )
        tgt_pad_mask = tgt_tokens.eq(self.pad_id)
        emb = self.pos_1d(self.tok_emb(tgt_tokens) * math.sqrt(self.config.d_model))
        dec_out = self.decoder(
            tgt=emb,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
        )
        return self.lm_head(dec_out)

    def forward(
        self,
        images: torch.Tensor,
        tgt_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        memory, aux = self.encode_images(images)
        logits = self.decode_step(tgt_input, memory)
        return logits, aux

    @torch.no_grad()
    def greedy_decode(
        self,
        images: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: Optional[int] = None,
        end_to_begin_ids: Optional[Dict[int, int]] = None,
        no_repeat_ids: Optional[set] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Fast batched greedy decoding with early stop once all items emit <EOS>."""
        self.eval()
        max_steps = max_len or self.config.max_seq_len
        memory, aux = self.encode_images(images)
        bsz = images.size(0)
        ys = torch.full((bsz, 1), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=images.device)

        for _ in range(max_steps - 1):
            step_logits = self.decode_step(ys, memory)[:, -1, :]
            if end_to_begin_ids or no_repeat_ids:
                step_logits = step_logits.clone()
                ys_cpu = ys.cpu().tolist()
                for b_idx in range(bsz):
                    if bool(finished[b_idx]):
                        continue
                    seq = ys_cpu[b_idx]
                    if end_to_begin_ids:
                        for eid, bid in end_to_begin_ids.items():
                            if seq.count(eid) >= seq.count(bid):
                                step_logits[b_idx, eid] = -1e9
                    if no_repeat_ids and len(seq) >= 3 and seq[-1] == seq[-2] and seq[-1] in no_repeat_ids:
                        step_logits[b_idx, seq[-1]] = -1e9
            next_tok = step_logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | next_tok.eq(eos_id)
            if bool(finished.all()):
                break
        return ys, aux

    @torch.no_grad()
    def beam_search_decode(
        self,
        image: torch.Tensor,
        bos_id: int,
        eos_id: int,
        beam_size: int = 4,
        max_len: Optional[int] = None,
        length_penalty: float = 0.6,
        end_to_begin_ids: Optional[Dict[int, int]] = None,
        no_repeat_ids: Optional[set] = None,
    ) -> Tuple[List[int], Dict[str, torch.Tensor]]:
        """Beam search decoding for single-image inference (`image` shape: (1, 1, H, W))."""
        self.eval()
        max_steps = max_len or self.config.max_seq_len
        memory, aux = self.encode_images(image)  # (1, S, D)
        beams: List[Tuple[float, List[int], bool]] = [(0.0, [bos_id], False)]

        for _ in range(max_steps - 1):
            candidates: List[Tuple[float, List[int], bool]] = []
            active = [b for b in beams if not b[2]]
            completed = [b for b in beams if b[2]]
            candidates.extend(completed)
            if not active:
                break

            tgt = torch.tensor([b[1] for b in active], dtype=torch.long, device=image.device)
            mem_exp = memory.expand(len(active), -1, -1)
            log_probs = F.log_softmax(self.decode_step(tgt, mem_exp)[:, -1, :], dim=-1)

            for row_idx, (score, seq, _) in enumerate(active):
                lp = log_probs[row_idx]
                if end_to_begin_ids or no_repeat_ids:
                    lp = lp.clone()
                    if end_to_begin_ids:
                        for eid, bid in end_to_begin_ids.items():
                            if seq.count(eid) >= seq.count(bid):
                                lp[eid] = -1e9
                    if no_repeat_ids and len(seq) >= 3 and seq[-1] == seq[-2] and seq[-1] in no_repeat_ids:
                        lp[seq[-1]] = -1e9
                top_vals, top_ids = lp.topk(beam_size)
                for k in range(beam_size):
                    tok_id = int(top_ids[k].item())
                    new_score = score + float(top_vals[k].item())
                    candidates.append((new_score, seq + [tok_id], tok_id == eos_id))

            def _norm_score(item: Tuple[float, List[int], bool]) -> float:
                sc, sq, _ = item
                return sc / (max(1, len(sq) - 1) ** length_penalty)

            candidates.sort(key=_norm_score, reverse=True)
            beams = candidates[:beam_size]
            if all(b[2] for b in beams):
                break

        best_seq = beams[0][1]
        return best_seq, aux

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ModelEMA:
    """Exponential Moving Average of model weights for smoother Transformer OCR generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            src = v.detach()
            if k not in self.shadow or self.shadow[k].shape != src.shape:
                self.shadow[k] = src.clone()
            elif src.is_floating_point():
                self.shadow[k].mul_(d).add_(src, alpha=1.0 - d)
            else:
                self.shadow[k].copy_(src)

    def copy_to(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Swap EMA weights into `model` and return a backup of the raw weights."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup
