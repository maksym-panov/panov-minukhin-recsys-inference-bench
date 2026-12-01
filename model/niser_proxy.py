"""
NISER-style proxy model.

We don't need to reach SOTA recommendation quality; we need a model that
matches NISER's inference cost profile so deployment-strategy comparison
is realistic.

Layers:
    item_emb    : (N_items, D)   normalised item embeddings (the "NI" in NISER)
    session_pos : (L_max, D)     learned positional bias for session steps
    attn        : multi-head self-attention over the session
    ffn         : two-layer FFN (GELU)
    out_proj    : tied with item_emb to produce logits over the full catalogue

Forward returns (logits, top_k) so the production endpoint can either
re-rank externally or use the built-in top-k.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NISERProxy(nn.Module):
    def __init__(
        self,
        num_items: int = 10_000,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        max_len: int = 32,
        sigma: float = 16.0,
        top_k: int = 20,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.d_model = d_model
        self.max_len = max_len
        self.sigma = sigma
        self.top_k = top_k

        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

        self.attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, dropout=0.0
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def _normed(self, x: torch.Tensor) -> torch.Tensor:
        # Normalised item embeddings (NISER trick) → scale by sigma.
        return self.sigma * F.normalize(x, p=2, dim=-1)

    def forward(self, session: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        session : LongTensor (B, L) — item ids, 0 means padding
        returns : (logits (B, num_items+1), top_k_ids (B, top_k))
        """
        b, l = session.shape
        pos = torch.arange(l, device=session.device).unsqueeze(0).expand(b, l)
        mask = session == 0  # True where pad

        h = self._normed(self.item_emb(session)) + self.pos_emb(pos)
        h_attn, _ = self.attn(h, h, h, key_padding_mask=mask, need_weights=False)
        h = self.ln1(h + h_attn)
        h = self.ln2(h + self.ffn(h))

        # Mean pool over non-pad positions.
        weights = (~mask).float().unsqueeze(-1)
        sess_repr = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        sess_repr = self._normed(sess_repr)

        item_table = self._normed(self.item_emb.weight)
        logits = sess_repr @ item_table.T  # (B, N+1)

        top_k_ids = logits.topk(self.top_k, dim=-1).indices
        return logits, top_k_ids


def build_default() -> NISERProxy:
    return NISERProxy()
