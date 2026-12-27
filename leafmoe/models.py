"""Leaf classifier: a small convolution stage cuts the photo into 12 x 12 patches, then
transformer layers whose feed-forward part is a Mixture of Experts.

`forward` is used for training. `explain` also returns what the app draws: which
patches support each class (Grad-CAM), where attention flowed, and each patch's expert.
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE, GRID, N_TOKENS, N_CLASSES = 96, 12, 144, 10


@dataclass
class LeafConfig:
    dim: int = 64
    depth: int = 3
    heads: int = 4
    hidden: int = 128     # hidden units inside ONE expert
    experts: int = 4      # 1 means an ordinary dense layer
    top_k: int = 1        # experts switched on per patch
    refine: int = 1       # light convolution blocks after each of the three size reductions

    def to_dict(self):
        return asdict(self)


TEACHER = LeafConfig(dim=128, hidden=256, top_k=4, refine=2)
STUDENT = LeafConfig()
DENSE_SMALL = LeafConfig(experts=1)               # same work per patch as the sparse student
DENSE_LARGE = LeafConfig(experts=1, hidden=512)   # same stored size as the sparse student


class Refine(nn.Module):
    """Looks again at the same resolution and adds what it found."""

    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), nn.BatchNorm2d(c), nn.GELU(),
                                 nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, x, keep=False):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if keep:
            a = (q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5).softmax(-1)
            y = a @ v
        else:
            a, y = None, F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(b, t, d)), a


class Expert(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.up, self.down = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class MoELayer(nn.Module):
    """An expert only ever receives the patches that were routed to it."""

    def __init__(self, cfg):
        super().__init__()
        self.n, self.k = cfg.experts, cfg.top_k
        self.experts = nn.ModuleList(Expert(cfg.dim, cfg.hidden) for _ in range(self.n))
        self.router = nn.Linear(cfg.dim, self.n, bias=False) if self.n > 1 else None

    def forward(self, x):
        if self.router is None:
            return self.experts[0](x), None
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        logits = self.router(flat)
        probs = logits.softmax(-1)
        weight, chosen = probs.topk(self.k, dim=-1)
        if self.k == self.n:
            out = sum(probs[:, e, None] * expert(flat) for e, expert in enumerate(self.experts))
        else:
            out = torch.zeros_like(flat)
            for e, expert in enumerate(self.experts):
                hit = (chosen == e).nonzero()
                token, slot = hit[:, 0], hit[:, 1]
                out = out.index_add(0, token, expert(flat[token]) * weight[token, slot].unsqueeze(-1))
        return out.view(-1, t, d), {
            "logits": logits.view(-1, t, self.n), "probs": probs.view(-1, t, self.n), "chosen": chosen.view(-1, t, self.k)}


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(cfg.dim), nn.LayerNorm(cfg.dim)
        self.attn, self.moe = Attention(cfg.dim, cfg.heads), MoELayer(cfg)

    def forward(self, x, keep=False):
        y, a = self.attn(self.n1(x), keep)
        x = x + y
        y, route = self.moe(self.n2(x))
        return x + y, route, a


class LeafMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.dim // 4
        layers = []
        for i, o in ((3, c), (c, 2 * c), (2 * c, 4 * c)):
            layers += [nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.GELU()]
            layers += [Refine(o) for _ in range(cfg.refine)]
        self.stem = nn.Sequential(*layers)
        self.pos = nn.Parameter(torch.randn(1, N_TOKENS, cfg.dim) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, N_CLASSES)

    def tokens(self, x, keep=False):
        """x: (B, 3, 96, 96) with values 0 to 1."""
        h = self.stem((x - 0.45) / 0.22).flatten(2).transpose(1, 2) + self.pos
        routes, attns = [], []
        for block in self.blocks:
            h, r, a = block(h, keep)
            routes.append(r)
            attns.append(a)
        return self.norm(h), [r for r in routes if r is not None], attns

    def forward(self, x):
        h, routes, _ = self.tokens(x)
        return self.head(h.mean(1)), routes

    def explain(self, x):
        """Everything the app shows, in one pass and without a backward pass.

        The class score is a linear function of the averaged patch features, so the
        gradient that Grad-CAM needs is simply the class weight divided by the number
        of patches. `cam` is therefore exactly Grad-CAM before its final ReLU, for all
        classes at once. tests/test_leafmoe.py checks this against autograd.
        """
        h, routes, attns = self.tokens(x, keep=True)
        cam = F.linear(h, self.head.weight).transpose(1, 2) / N_TOKENS      # (B, classes, patches)
        eye = torch.eye(N_TOKENS, dtype=h.dtype)
        roll = eye.expand(h.shape[0], -1, -1)
        for a in attns:                                                     # attention rollout
            roll = (0.5 * a.mean(1) + 0.5 * eye) @ roll
        out = {"logits": self.head(h.mean(1)), "cam": cam, "attention": roll.mean(1)}
        if routes:
            out["gates"] = torch.stack([r["probs"] for r in routes], 1)     # (B, layers, patches, experts)
        return out


def cost(cfg):
    """Stored weights, weights used per patch, and multiply-adds per photo."""
    m = LeafMoE(cfg)
    total = sum(p.numel() for p in m.parameters())
    expert = 2 * cfg.dim * cfg.hidden + cfg.hidden + cfg.dim
    t, d, c = N_TOKENS, cfg.dim, cfg.dim // 4
    stem = 9 * (48 * 48 * 3 * c + 24 * 24 * c * 2 * c + 12 * 12 * 2 * c * 4 * c)
    for side, w in ((48, c), (24, 2 * c), (12, 4 * c)):
        stem += cfg.refine * side * side * (9 * w + w * w)
    attn = 4 * t * d * d + 2 * t * t * d
    ffn = cfg.top_k * 2 * t * d * cfg.hidden
    router = t * d * cfg.experts if cfg.experts > 1 else 0
    return {"params": total, "active_params": total - cfg.depth * (cfg.experts - cfg.top_k) * expert,
            "macs": stem + cfg.depth * (attn + ffn + router) + d * N_CLASSES}
