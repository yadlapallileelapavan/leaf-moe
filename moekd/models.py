"""Patch transformer whose feed-forward layer is a Mixture of Experts."""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_TOKENS, PATCH_DIM, N_CLASSES = 16, 4, 10


@dataclass
class ModelConfig:
    dim: int = 32
    depth: int = 2
    heads: int = 4
    hidden: int = 64      # hidden units inside ONE expert
    experts: int = 4      # 1 means an ordinary dense feed-forward layer
    top_k: int = 1        # experts switched on per token
    dropout: float = 0.0  # only active while training

    def to_dict(self):
        return asdict(self)


TEACHER = ModelConfig(dim=96, depth=2, heads=4, hidden=192, experts=4, top_k=4)
STUDENT = ModelConfig(dim=32, depth=2, heads=4, hidden=64, experts=4, top_k=1)
DENSE_SMALL = ModelConfig(dim=32, depth=2, heads=4, hidden=64, experts=1, top_k=1)   # same compute as top-1
DENSE_LARGE = ModelConfig(dim=32, depth=2, heads=4, hidden=256, experts=1, top_k=1)  # same size as the MoE


def patchify(x):
    """(B, 8, 8) -> (B, 16, 4): sixteen 2x2 patches in reading order."""
    b = x.shape[0]
    return x.view(b, 4, 2, 4, 2).permute(0, 1, 3, 2, 4).reshape(b, N_TOKENS, PATCH_DIM)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Expert(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class MoELayer(nn.Module):
    """Router + experts. Only the tokens sent to an expert are run through it."""

    def __init__(self, cfg):
        super().__init__()
        self.n, self.k = cfg.experts, cfg.top_k
        self.experts = nn.ModuleList(Expert(cfg.dim, cfg.hidden) for _ in range(self.n))
        self.router = nn.Linear(cfg.dim, self.n, bias=False) if self.n > 1 else None

    def forward(self, x):
        if self.router is None:
            return self.experts[0](x), None
        b, t, d = x.shape
        flat = x.reshape(b * t, d)
        logits = self.router(flat)
        probs = logits.softmax(-1)
        weight, chosen = probs.topk(self.k, dim=-1)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(chosen == e)
            if token.numel():
                out = out.index_add(0, token, expert(flat[token]) * weight[token, slot, None])
        return out.view(b, t, d), {
            "logits": logits.view(b, t, self.n),
            "probs": probs.view(b, t, self.n),
            "chosen": chosen.view(b, t, self.k),
        }


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(cfg.dim), nn.LayerNorm(cfg.dim)
        self.attn, self.moe = Attention(cfg.dim, cfg.heads), MoELayer(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.n1(x)))
        y, route = self.moe(self.n2(x))
        return x + self.drop(y), route


class PatchMoE(nn.Module):
    """Returns class logits and one routing record per MoE layer."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(PATCH_DIM, cfg.dim)
        self.pos = nn.Parameter(torch.randn(1, N_TOKENS, cfg.dim) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, N_CLASSES)

    def forward(self, images):
        x = self.embed(patchify(images)) + self.pos
        routes = []
        for block in self.blocks:
            x, r = block(x)
            if r is not None:
                routes.append(r)
        return self.head(self.norm(x).mean(1)), routes


def cost(cfg):
    """Stored parameters, parameters used per token, and multiply-adds per image."""
    total = sum(p.numel() for p in PatchMoE(cfg).parameters())
    expert = 2 * cfg.dim * cfg.hidden + cfg.hidden + cfg.dim
    active = total - cfg.depth * (cfg.experts - cfg.top_k) * expert
    t, d = N_TOKENS, cfg.dim
    attn = 4 * t * d * d + 2 * t * t * d
    ffn = cfg.top_k * 2 * t * d * cfg.hidden
    router = t * d * cfg.experts if cfg.experts > 1 else 0
    macs = t * PATCH_DIM * d + cfg.depth * (attn + ffn + router) + d * N_CLASSES
    return {"params": total, "active_params": active, "macs": macs}
