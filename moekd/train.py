"""Training loops for the teacher and the students."""
import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import losses
from .data import augment
from .models import PatchMoE


@dataclass
class TrainConfig:
    epochs: int = 80
    batch: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.01
    alpha: float = 0.7        # weight of the teacher's answers against the true labels
    temperature: float = 4.0
    route: float = 0.5        # weight of routing distillation
    balance: float = 0.05     # weight of the load-balance loss
    info: float = 0.1         # weight of the teacher's router information loss
    label_frac: float = 1.0   # share of training images whose true label may be used
    ema: float = 0.99         # decay of the running average of the weights
    seed: int = 0

    def to_dict(self):
        return asdict(self)


# chosen on validation folds, see docs/Project_Report.docx
TEACHER_TRAIN = TrainConfig(epochs=150, batch=32, lr=1e-3)


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    return (model(x)[0].argmax(-1) == y).float().mean().item()


def _labelled_mask(y, frac, seed):
    """Pick the same number of labelled images from every class."""
    mask = torch.ones(len(y), dtype=torch.bool)
    if frac < 1:
        mask[:] = False
        rng = np.random.default_rng(seed)
        per_class = max(1, round(frac * len(y) / 10))
        for c in range(10):
            mask[torch.from_numpy(rng.choice(np.where(y.numpy() == c)[0], per_class, replace=False))] = True
    return mask


@torch.no_grad()
def make_pool(x, teacher, copies=24, seed=0):
    """Augmented copies of the training images plus the teacher's output for each.

    The teacher is frozen, so its answers and routing are computed once here and
    reused by every student instead of being recomputed at every step.
    """
    teacher.eval()
    gen = torch.Generator().manual_seed(1000 + seed)
    images = torch.stack([augment(x, gen) for _ in range(copies)])
    logits, probs = [], []
    for chunk in images.flatten(0, 1).split(256):
        out, routes = teacher(chunk)
        logits.append(out)
        probs.append(torch.stack([r["probs"] for r in routes], 1))
    shape = images.shape[:2]
    return {"images": images, "logits": torch.cat(logits).unflatten(0, shape), "probs": torch.cat(probs).unflatten(0, shape)}


def fit(model_cfg, data, cfg, pool=None, distil=False, on_epoch=None, should_stop=None):
    """Train one model on labels, or with `distil` also on the teacher's outputs.

    Students draw their images from `pool`; the teacher (no pool) augments freshly.

    Validation uses a running average (EMA) of the weights, which is steadier than
    the raw weights. The average with the best validation accuracy is returned.
    Test data is never touched here.
    """
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = PatchMoE(model_cfg)
    average = copy.deepcopy(model).requires_grad_(False)
    x, y = data["train"]
    labelled = _labelled_mask(y, cfg.label_frac, cfg.seed)
    steps_per_epoch = math.ceil(len(x) / cfg.batch)   # the same for every label share
    row = torch.arange(len(x)) if distil else torch.where(labelled)[0]   # images this model may see

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total, warm = cfg.epochs * steps_per_epoch, 2 * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))) + 0.01)
    )
    is_sparse = model_cfg.experts > 1 and model_cfg.top_k < model_cfg.experts
    is_soft_moe_teacher = pool is None and model_cfg.experts > 1 and not is_sparse
    best, best_state, history = -1.0, None, []

    for epoch in range(cfg.epochs):
        model.train()
        sums = {"loss": 0.0, "label": 0.0, "answer": 0.0, "route": 0.0, "balance": 0.0}
        order = torch.cat([row[torch.randperm(len(row), generator=gen)]
                           for _ in range(math.ceil(len(x) / len(row)))])[: len(x)]
        for step in range(steps_per_epoch):
            i = order[step * cfg.batch : (step + 1) * cfg.batch]
            yb, has_label = y[i], labelled[i]
            if pool is None:
                xb = augment(x[i], gen)
            else:
                copy_no = torch.randint(len(pool["images"]), (len(i),), generator=gen)
                xb = pool["images"][copy_no, i]
            logits, routes = model(xb)
            label = F.cross_entropy(logits[has_label], yb[has_label]) if has_label.any() else logits.sum() * 0
            parts = {"label": label}
            if distil:
                parts["answer"] = losses.answer_distillation(logits, pool["logits"][copy_no, i], cfg.temperature)
                loss = (1 - cfg.alpha) * label + cfg.alpha * parts["answer"]
                if cfg.route and routes:
                    t_routes = [{"probs": p} for p in pool["probs"][copy_no, i].unbind(1)]
                    parts["route"] = losses.routing_distillation(routes, t_routes)
                    loss = loss + cfg.route * parts["route"]
            else:
                loss = label
            if is_sparse:
                parts["balance"] = losses.load_balance(routes)
                loss = loss + cfg.balance * parts["balance"]
            if is_soft_moe_teacher:
                loss = loss + cfg.info * losses.router_information(routes)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            done = epoch * steps_per_epoch + step
            decay = min(cfg.ema, (1 + done) / (10 + done))
            with torch.no_grad():
                for avg, p in zip(average.parameters(), model.parameters()):
                    avg.lerp_(p, 1 - decay)
            parts["loss"] = loss
            for k, v in parts.items():
                sums[k] += v.item() / steps_per_epoch
        val = accuracy(average, *data["val"])
        if val >= best:
            best, best_state = val, copy.deepcopy(average.state_dict())
        record = {"epoch": epoch + 1, "val_acc": val, **{k: round(v, 5) for k, v in sums.items()}}
        history.append(record)
        if on_epoch:
            on_epoch(record)
        if should_stop and should_stop():
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val": best, "history": history}


def save(model, path, **extra):
    torch.save({"config": model.cfg.to_dict(), "state": model.state_dict(), **extra}, path)


def load(path):
    from .models import ModelConfig
    blob = torch.load(path, weights_only=True)
    model = PatchMoE(ModelConfig(**blob["config"]))
    model.load_state_dict(blob["state"])
    return model.eval()
