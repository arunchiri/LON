# model.py
import torch
from torch import nn
from dataclasses import dataclass, field
from typing import Dict, List
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim, expansion, dropout):
        super().__init__()
        hidden = int(dim * expansion)
        self.w1 = nn.Linear(dim, hidden)
        self.w2 = nn.Linear(dim, hidden)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.w3(self.drop(F.silu(self.w1(x)) * self.w2(x)))


class ResBlock(nn.Module):
    def __init__(self, dim, expansion, dropout):
        super().__init__()
        self.mlp = SwiGLU(dim, expansion, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.mlp(x))


@dataclass
class TabularHRMConfig:
    numeric_dim: int
    binary_dim: int
    cat_vocab_sizes: List[int]
    cat_emb_dims: List[int]
    hidden_size: int = 128
    expansion: float = 2.0
    dropout: float = 0.05
    layers: int = 4
    output_heads: Dict[str, int] = field(default_factory=lambda: {"y": 1})


class TabularHRM(nn.Module):
    def __init__(self, cfg: TabularHRMConfig):
        super().__init__()
        self.cfg = cfg

        self.cat_embs = nn.ModuleList(
            [nn.Embedding(v, d) for v, d in zip(cfg.cat_vocab_sizes, cfg.cat_emb_dims)]
        )

        in_dim = cfg.numeric_dim + cfg.binary_dim + sum(cfg.cat_emb_dims)
        self.input_proj = nn.Linear(in_dim, cfg.hidden_size)

        self.blocks = nn.Sequential(
            *[ResBlock(cfg.hidden_size, cfg.expansion, cfg.dropout) for _ in range(cfg.layers)]
        )

        self.heads = nn.ModuleDict(
            {k: nn.Linear(cfg.hidden_size, v) for k, v in cfg.output_heads.items()}
        )

    def forward(self, batch):
        if self.cat_embs:
            cats = torch.cat(
                [emb(batch["cat"][i]) for i, emb in enumerate(self.cat_embs)], dim=1
            )
        else:
            cats = torch.zeros(batch["num"].size(0), 0, device=batch["num"].device)

        x = torch.cat([batch["num"], batch["bin"], cats], dim=1)
        x = self.input_proj(x)
        x = self.blocks(x)

        return {k: head(x) for k, head in self.heads.items()}
