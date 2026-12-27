"""Train and measure every leaf model.

    python experiments/train_leaves.py teacher     # first
    python experiments/train_leaves.py students    # 3 seeds each, resumable
    python experiments/train_leaves.py report      # writes results/leaves.json

Each finished student is kept in results/leaf_jobs, so an interrupted run carries on.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leafmoe.data import CLASSES, as_input, large_train, load as load_data  # noqa: E402
from leafmoe.models import DENSE_LARGE, DENSE_SMALL, STUDENT, TEACHER, cost  # noqa: E402
from leafmoe.train import TrainConfig, fit, load, make_pool, open_pool, save  # noqa: E402

CKPT, JOBS = ROOT / "checkpoints/leaf", ROOT / "results/leaf_jobs"
S = TrainConfig()
T = TrainConfig(epochs=45)
# name: (model, settings, learns from the teacher?)
RUNS = {
    "dense_small": (DENSE_SMALL, S, False),
    "dense_large": (DENSE_LARGE, S, False),
    "moe": (STUDENT, S, False),
    "moe_kd": (STUDENT, replace(S, route=0.0), True),
    "moe_full": (STUDENT, S, True),
    "few_moe": (STUDENT, replace(S, label_frac=0.1), False),
    "few_moe_full": (STUDENT, replace(S, label_frac=0.1), True),
}
SEEDS, WORKERS, THREADS = (0, 1, 2), 3, 4


@torch.no_grad()
def run(model, x):
    out, chosen = [], []
    for c in x.split(256):
        logits, routes = model(as_input(c) if c.dtype == torch.uint8 else c)
        out.append(logits)
        chosen.append(torch.stack([r["probs"].argmax(-1) for r in routes], 1) if routes else torch.zeros(len(c), 0))
    return torch.cat(out), torch.cat(chosen)


def measure(model, data, teacher=None):
    x, y = data["test"]
    logits, chosen = run(model, x)
    pred = logits.argmax(-1)
    out = {"acc": (pred == y).float().mean().item(), "macro_f1": float(f1_score(y, pred, average="macro")),
           "acc_new_background": (run(model, data["test_new"][0])[0].argmax(-1) == y).float().mean().item(), "pred": pred.tolist()}
    if chosen.shape[1]:
        share = torch.stack([F.one_hot(chosen[:, l], model.cfg.experts).float().mean((0, 1)) for l in range(chosen.shape[1])])
        out["expert_share"], out["load_cv"] = share.tolist(), float((share.std(1, unbiased=False) / share.mean(1)).mean())
        if teacher is not None:
            out["route_agree"] = (chosen == run(teacher, x)[1]).float().mean().item()
    return out


def job(name, seed):
    torch.set_num_threads(THREADS)
    cfg, settings, distil = RUNS[name]
    data, log = load_data(), JOBS / f"{name}_{seed}.log"
    start = time.time()

    def write(line):
        with open(log, "a") as f:
            f.write(line + "\n")
    model, info = fit(cfg, data, replace(settings, seed=seed), open_pool(), distil, write)
    save(model, CKPT / f"{name}_{seed}.pt")
    out = {**measure(model, data, load(CKPT / "teacher.pt")), **info, "minutes": (time.time() - start) / 60}
    (JOBS / f"{name}_{seed}.json").write_text(json.dumps(out))
    return name, seed, out["acc"]


def teacher():
    torch.set_num_threads(10)
    data = load_data()
    JOBS.mkdir(parents=True, exist_ok=True)
    model, info = fit(TEACHER, data, T, log=lambda s: print(s, flush=True))
    save(model, CKPT / "teacher.pt")
    out = {**measure(model, data), **info}
    (JOBS / "teacher_0.json").write_text(json.dumps(out))
    print(f"teacher test {100 * out['acc']:.2f}%, new backgrounds {100 * out['acc_new_background']:.2f}%, load {out['expert_share']}")
    make_pool(large_train(), data["train_mask"], model)


def students():
    todo = [(n, s) for s in SEEDS for n in RUNS if not (JOBS / f"{n}_{s}.json").exists()]
    for n, s in todo:
        (JOBS / f"{n}_{s}.log").unlink(missing_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for f in as_completed([ex.submit(job, *t) for t in todo]):
            name, seed, acc = f.result()
            print(f"{name} seed {seed}: test {100 * acc:.2f}%", flush=True)


def report():
    data = load_data()
    y = data["test"][1].numpy()
    models = {}
    for name in ["teacher", *RUNS]:
        js = [json.loads(p.read_text()) for p in sorted(JOBS.glob(f"{name}_[0-9].json"))]
        if not js:
            continue
        entry = {"seeds": len(js), **cost(TEACHER if name == "teacher" else RUNS[name][0])}
        for k in ("acc", "macro_f1", "acc_new_background", "load_cv", "route_agree"):
            v = [j[k] for j in js if k in j]
            if v:
                entry[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "values": v}
        entry["confusion"] = sum(confusion_matrix(y, j["pred"], labels=range(10)) for j in js).tolist()
        entry["val_curve"] = np.mean([[h["val_acc"] for h in j["history"]] for j in js], 0).round(4).tolist()
        models[name] = entry
    out = {"classes": CLASSES, "sizes": {s: len(data[s][1]) for s in ("train", "val", "test")}, "models": models}
    (ROOT / "results/leaves.json").write_text(json.dumps(out, indent=1))
    for k, m in models.items():
        print(f"{k:13s} {100 * m['acc']['mean']:.2f} ± {100 * m['acc']['sd']:.2f}  new bg {100 * m['acc_new_background']['mean']:.1f}"
              f"  F1 {100 * m['macro_f1']['mean']:.2f}  weights {m['params']:,}  macs {m['macs']:,}"
              + (f"  agree {100 * m['route_agree']['mean']:.0f}%" if "route_agree" in m else "") + (f"  cv {m['load_cv']['mean']:.2f}" if "load_cv" in m else ""))


if __name__ == "__main__":
    {"teacher": teacher, "students": students, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
