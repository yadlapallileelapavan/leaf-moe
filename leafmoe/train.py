"""Training for the teacher and the students. The losses are shared with the digit study in moekd."""
import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from moekd import losses

from .data import ROOT, as_input, augment, large_train
from .models import N_CLASSES, SIZE, LeafConfig, LeafMoE

POOL = ROOT / "data/cache"


@dataclass
class TrainConfig:
    epochs: int = 40
    batch: int = 64
    lr: float = 2e-3
    weight_decay: float = 0.05
    alpha: float = 0.7        # weight of the teacher's answers against the true labels
    temperature: float = 4.0
    route: float = 0.5        # weight of routing distillation
    balance: float = 0.05     # weight of the load-balance loss
    info: float = 0.1         # weight of the teacher's router information loss
    label_frac: float = 1.0
    ema: float = 0.995
    seed: int = 0

    def to_dict(self):
        return asdict(self)


@torch.no_grad()
def predict(model, x, batch=256):
    model.eval()
    return torch.cat([model(as_input(c))[0] for c in x.split(batch)])


def accuracy(model, x, y):
    return (predict(model, x).argmax(-1) == y).float().mean().item()


def labelled_mask(y, frac, seed):
    mask = torch.ones(len(y), dtype=torch.bool)
    if frac < 1:
        rng = np.random.default_rng(seed)
        mask[:] = False
        for c in range(N_CLASSES):
            idx = np.where(y.numpy() == c)[0]
            mask[torch.from_numpy(rng.choice(idx, max(1, round(frac * len(idx))), replace=False))] = True
    return mask


@torch.no_grad()
def refresh_norms(model, batches):
    """Measure the batch-norm statistics again for the averaged weights.

    The running statistics belong to the fast-moving weights and do not fit their average.
    """
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None            # plain average over the batches
    model.train()
    for x in batches:
        model(x)
    model.eval()


# ---------------------------------------------------------------- shared pool
@torch.no_grad()
def make_pool(x, mask, teacher, copies=10, seed=0):
    """Augmented photos with the frozen teacher's answers and routing, kept on disk.

    Every student reads the same photos, so the comparison is fair and the teacher runs once.
    """
    POOL.mkdir(parents=True, exist_ok=True)
    c, n = teacher.cfg, len(x)
    image = np.lib.format.open_memmap(POOL / "image.npy", "w+", np.uint8, (copies, n, 3, SIZE, SIZE))
    logit = np.zeros((copies, n, N_CLASSES), np.float32)
    gate = np.lib.format.open_memmap(POOL / "gate.npy", "w+", np.float16, (copies, n, c.depth, 144, c.experts))
    teacher.eval()
    for k in range(copies):
        gen = torch.Generator().manual_seed(1000 * seed + k)
        for i in range(0, n, 256):
            a = (augment(as_input(x[i:i + 256]), mask[i:i + 256], gen) * 255).round().byte()
            out, routes = teacher(as_input(a))
            image[k, i:i + 256] = a.numpy()
            logit[k, i:i + 256] = out.numpy()
            gate[k, i:i + 256] = torch.stack([r["probs"] for r in routes], 1).numpy()
        print(f"pool copy {k + 1}/{copies}", flush=True)
    image.flush(), gate.flush()
    np.save(POOL / "logit.npy", logit)


def open_pool():
    return {k: np.load(POOL / f"{k}.npy", mmap_mode="r") for k in ("image", "logit", "gate")}


# -------------------------------------------------------------------- training
def fit(model_cfg, data, cfg, pool=None, distil=False, log=None):
    """The teacher (no pool) augments freshly. Test photos are never used here."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = LeafMoE(model_cfg)
    model.stem.to(memory_format=torch.channels_last)          # same result, faster on a processor
    average = copy.deepcopy(model).requires_grad_(False)
    x, y = data["train"]
    large = large_train() if pool is None else None
    labelled = labelled_mask(y, cfg.label_frac, cfg.seed)
    row = torch.arange(len(x)) if distil else torch.where(labelled)[0]
    steps = len(x) // cfg.batch
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay}, {"params": plain, "weight_decay": 0.0}], lr=cfg.lr)
    total, warm = cfg.epochs * steps, 2 * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))) + 0.01))
    sparse = model_cfg.experts > 1 and model_cfg.top_k < model_cfg.experts
    soft_teacher = pool is None and model_cfg.experts > 1 and not sparse
    best, best_state, history, start = -1.0, None, [], time.time()
    recent = []
    for epoch in range(cfg.epochs):
        model.train()
        sums = {"loss": 0.0, "label": 0.0, "answer": 0.0, "route": 0.0, "balance": 0.0}
        order = torch.cat([row[torch.randperm(len(row), generator=gen)] for _ in range(math.ceil(len(x) / len(row)))])[: len(x)]
        for step in range(steps):
            i = order[step * cfg.batch:(step + 1) * cfg.batch]
            yb, has = y[i], labelled[i]
            if pool is None:
                xb = augment(as_input(large[i]), data["train_mask"][i], gen)
            else:
                k = torch.randint(len(pool["image"]), (1,), generator=gen).item()
                j = i.numpy()
                xb = as_input(torch.from_numpy(pool["image"][k][j]))
            xb = xb.to(memory_format=torch.channels_last)
            recent = [*recent[-15:], xb]
            logits, routes = model(xb)
            label = F.cross_entropy(logits[has], yb[has]) if has.any() else logits.sum() * 0
            parts, loss = {"label": label}, label
            if distil:
                parts["answer"] = losses.answer_distillation(logits, torch.from_numpy(pool["logit"][k][j]), cfg.temperature)
                loss = (1 - cfg.alpha) * label + cfg.alpha * parts["answer"]
                if cfg.route and routes:
                    g = torch.from_numpy(pool["gate"][k][j]).float()
                    parts["route"] = losses.routing_distillation(routes, [{"probs": p} for p in g.unbind(1)])
                    loss = loss + cfg.route * parts["route"]
            if sparse:
                parts["balance"] = losses.load_balance(routes)
                loss = loss + cfg.balance * parts["balance"]
            if soft_teacher:
                loss = loss + cfg.info * losses.router_information(routes)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            done = epoch * steps + step
            d = min(cfg.ema, (1 + done) / (10 + done))
            with torch.no_grad():
                for a, p in zip(average.parameters(), model.parameters()):
                    a.lerp_(p, 1 - d)
            parts["loss"] = loss
            for name, v in parts.items():
                sums[name] += v.item() / steps
        refresh_norms(average, recent)
        val, new = accuracy(average, *data["val"]), accuracy(average, *data["val_new"])
        if (val + new) / 2 >= best:                       # good on lab photos and on new backgrounds
            best, best_state = (val + new) / 2, copy.deepcopy(average.state_dict())
        history.append({"epoch": epoch + 1, "val_acc": val, "val_new": new, **{a: round(v, 5) for a, v in sums.items()}})
        if log:
            log(f"epoch {epoch + 1}/{cfg.epochs} val {100 * val:.2f}% new background {100 * new:.2f}% loss {sums['loss']:.3f} {time.time() - start:.0f}s")
    model.load_state_dict(best_state)
    return model.eval(), {"best_val": best, "history": history}


def save(model, path, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.cfg.to_dict(), "state": model.state_dict(), **extra}, path)


def load(path):
    blob = torch.load(path, weights_only=True)
    model = LeafMoE(LeafConfig(**blob["config"]))
    model.load_state_dict(blob["state"])
    return model.eval()
