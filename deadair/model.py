from __future__ import annotations

import torch
from torch import nn


class DeadAirTemporal(nn.Module):
    """Small transformer over Whisper encoder frames, then attention pool."""

    def __init__(
        self,
        enc_dim: int = 384,
        hidden: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.enc_dim = enc_dim
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.proj = nn.Linear(enc_dim, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, frames: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # frames: B x T x D, mask True where padded
        x = self.proj(frames)
        x = self.temporal(x, src_key_padding_mask=mask)
        scores = self.attn(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (x * w).sum(dim=1)
        return self.head(pooled).squeeze(-1)


def pad_batch(seqs: list, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    t = max(s.shape[0] for s in seqs)
    d = seqs[0].shape[1]
    b = len(seqs)
    frames = torch.zeros(b, t, d, dtype=torch.float32, device=device)
    mask = torch.ones(b, t, dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = s.shape[0]
        frames[i, :n] = s if torch.is_tensor(s) else torch.from_numpy(s)
        mask[i, :n] = False
    return frames, mask
