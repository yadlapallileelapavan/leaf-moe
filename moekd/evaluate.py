"""Test-set metrics: quality, routing health and speed."""
import time

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .losses import layer_map


@torch.no_grad()
def evaluate(model, x, y, teacher=None):
    model.eval()
    logits, routes = model(x)
    pred = logits.argmax(-1)
    out = {
        "acc": (pred == y).float().mean().item(),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "nll": F.cross_entropy(logits, y).item(),
        "pred": pred.tolist(),
    }
    if teacher is not None:
        out["agree_teacher"] = (teacher(x)[0].argmax(-1) == pred).float().mean().item()
    if routes:
        n = model.cfg.experts
        shares = [F.one_hot(r["chosen"], n).float().sum(2).mean((0, 1)) / model.cfg.top_k for r in routes]
        out["expert_share"] = [s.tolist() for s in shares]
        out["load_cv"] = float(torch.stack([s.std(unbiased=False) / s.mean() for s in shares]).mean())
        # share of tokens each expert receives from each digit class, per layer
        out["class_share"] = [
            [(F.one_hot(r["chosen"][y == c], n).float().sum(2).mean((0, 1)) / model.cfg.top_k).tolist()
             for c in range(10)] for r in routes
        ]
        # most common first-choice expert at each of the 16 patch positions
        out["position_share"] = [
            F.one_hot(r["chosen"][..., 0], n).float().mean(0).tolist() for r in routes
        ]
        if teacher is not None:
            t_routes = teacher(x)[1]
            if t_routes:
                pairs = zip(routes, layer_map(len(routes), len(t_routes)))
                out["route_agree"] = float(torch.stack([
                    (r["probs"].argmax(-1) == t_routes[t]["probs"].argmax(-1)).float().mean() for r, t in pairs
                ]).mean())
    return out


@torch.no_grad()
def latency_ms(model, batch=1, repeats=400):
    """Median forward time on one CPU thread."""
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    x, times = torch.rand(batch, 8, 8), []
    for i in range(repeats + 30):
        t0 = time.perf_counter()
        model(x)
        if i >= 30:
            times.append(time.perf_counter() - t0)
    torch.set_num_threads(old)
    return 1000 * sorted(times)[len(times) // 2]
