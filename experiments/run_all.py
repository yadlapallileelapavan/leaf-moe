"""Run every experiment in the report with 5-fold cross-validation.

    python experiments/run_all.py            # everything
    python experiments/run_all.py --workers 3
    python experiments/run_all.py --fresh    # forget finished jobs and start again

Finished jobs are kept in results/jobs, so an interrupted run carries on.

Outputs: results/results.json, results/histories.json and checkpoints/*.pt
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moekd.data import N_FOLDS, load_fold  # noqa: E402
from moekd.evaluate import evaluate, latency_ms  # noqa: E402
from moekd.models import DENSE_LARGE, DENSE_SMALL, STUDENT, TEACHER, cost  # noqa: E402
from moekd.train import TEACHER_TRAIN, TrainConfig, fit, load, make_pool, save  # noqa: E402

JOBS = ROOT / "results/jobs"
S = TrainConfig()
# name: (model, training settings, learns from the teacher?)
RUNS = {
    "dense_small": (DENSE_SMALL, S, False),
    "dense_small_kd": (DENSE_SMALL, S, True),
    "dense_large": (DENSE_LARGE, S, False),
    "moe": (STUDENT, S, False),
    "moe_kd": (STUDENT, replace(S, route=0.0), True),
    "moe_full": (STUDENT, S, True),
    "moe_full_nobal": (STUDENT, replace(S, balance=0.0), True),
    "moe_nokd_nobal": (STUDENT, replace(S, balance=0.0), False),
    "k2": (replace(STUDENT, top_k=2), S, True),
    "k3": (replace(STUDENT, top_k=3), S, True),
    "k4": (replace(STUDENT, top_k=4), S, True),
    "T1": (STUDENT, replace(S, temperature=1.0), True),
    "T2": (STUDENT, replace(S, temperature=2.0), True),
    "T8": (STUDENT, replace(S, temperature=8.0), True),
    "few_moe": (STUDENT, replace(S, label_frac=0.1), False),
    "few_moe_kd": (STUDENT, replace(S, label_frac=0.1, route=0.0), True),
    "few_moe_full": (STUDENT, replace(S, label_frac=0.1), True),
    # added after the runs above were seen, to test whether distillation only needed more time
    "long_moe": (STUDENT, replace(S, epochs=240), False),
    "long_moe_kd": (STUDENT, replace(S, epochs=240, route=0.0), True),
    "long_moe_full": (STUDENT, replace(S, epochs=240), True),
}


def ckpt(name, fold):
    return ROOT / "checkpoints" / f"{name}_fold{fold}.pt"


@lru_cache(maxsize=1)   # each worker keeps the pool of the fold it is working on
def pool(fold):
    return make_pool(load_fold(fold)["train"][0], load(ckpt("teacher", fold)), seed=fold)


def job(name, fold):
    torch.set_num_threads(1)
    done = JOBS / f"{name}_fold{fold}.json"
    if done.exists() and ckpt(name, fold).exists():
        old = json.loads(done.read_text())
        return name, fold, old["result"], old["history"]
    data, t0 = load_fold(fold), time.time()
    if name == "teacher":
        model, info = fit(TEACHER, data, replace(TEACHER_TRAIN, seed=fold))
        teacher = None
    else:
        model_cfg, cfg, distil = RUNS[name]
        teacher = load(ckpt("teacher", fold))
        model, info = fit(model_cfg, data, replace(cfg, seed=fold), pool(fold), distil)
    save(model, ckpt(name, fold))
    res = evaluate(model, *data["test"], teacher=teacher)
    res["val_acc"], res["seconds"] = info["best_val"], time.time() - t0
    done.write_text(json.dumps({"result": res, "history": info["history"]}))
    return name, fold, res, info["history"]


def mcnemar(a, b, y):
    """Exact two-sided McNemar test on paired predictions."""
    a_only = int(((a == y) & (b != y)).sum())
    b_only = int(((a != y) & (b == y)).sum())
    n, k = a_only + b_only, min(a_only, b_only)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"first_only_right": a_only, "second_only_right": b_only, "p": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    JOBS.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        for f in JOBS.glob("*.json"):
            f.unlink()
    raw, hist, t0 = {}, {}, time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for stage in (["teacher"], list(RUNS)):
            futures = [ex.submit(job, n, f) for f in range(N_FOLDS) for n in stage]
            for done, fut in enumerate(as_completed(futures), 1):
                n, f, res, h = fut.result()
                raw.setdefault(n, {})[f], hist.setdefault(n, {})[f] = res, h
                print(f"[{time.time()-t0:5.0f}s] {done}/{len(futures)} {n} fold {f}: test {res['acc']:.4f}", flush=True)

    truth = np.concatenate([load_fold(f)["test"][1].numpy() for f in range(N_FOLDS)])
    pooled = {n: np.concatenate([np.array(raw[n][f]["pred"]) for f in range(N_FOLDS)]) for n in raw}
    out = {"models": {}, "tests": {}}
    for n in ["teacher", *RUNS]:
        folds = [raw[n][f] for f in range(N_FOLDS)]
        cfg = TEACHER if n == "teacher" else RUNS[n][0]
        m = {"config": cfg.to_dict(), **cost(cfg)}
        for k in ("acc", "macro_f1", "nll", "val_acc", "agree_teacher", "route_agree", "load_cv"):
            if k in folds[0]:
                v = [r[k] for r in folds]
                m[k] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "folds": v}
        for k in ("expert_share", "class_share", "position_share"):
            if k in folds[0]:
                m[k] = folds[0][k]   # expert letters only have a meaning inside one fold
        m["errors"] = int((pooled[n] != truth).sum())
        out["models"][n] = m
    torch.manual_seed(0)
    # Models take turns, and the fastest round counts, so that a processor that slows
    # down for a while does not penalise whichever model was being timed.
    timed = {n: load(ckpt(n, 0)) for n in ("teacher", "dense_small", "dense_large", "moe_full", "k2", "k3", "k4")}
    for key, batch, repeats in (("batch1", 1, 100), ("batch256", 256, 10)):
        rounds = [{n: latency_ms(model, batch, repeats) for n, model in timed.items()} for _ in range(12)]
        for n in timed:
            out["models"][n].setdefault("latency_ms", {})[key] = min(r[n] for r in rounds)
    for a, b in [("moe_full", "moe"), ("moe_kd", "moe"), ("moe_full", "moe_kd"), ("moe_full", "dense_small"),
                 ("moe_full", "teacher"), ("few_moe_full", "few_moe"), ("few_moe_full", "few_moe_kd"),
                 ("few_moe_kd", "few_moe"), ("moe", "moe_nokd_nobal"), ("moe", "dense_small"), ("moe", "teacher"),
                 ("long_moe_full", "long_moe"), ("long_moe_kd", "long_moe"), ("long_moe_full", "moe_full")]:
        out["tests"][f"{a} vs {b}"] = mcnemar(pooled[a], pooled[b], truth)
    conf = np.zeros((10, 10), int)
    np.add.at(conf, (truth, pooled["moe_full"]), 1)
    out["confusion_moe_full"] = conf.tolist()
    out["train_config"], out["teacher_train_config"] = S.to_dict(), TEACHER_TRAIN.to_dict()
    out["n_images"], out["minutes"] = len(truth), round((time.time() - t0) / 60, 1)
    (ROOT / "results/results.json").write_text(json.dumps(out, indent=1))
    (ROOT / "results/histories.json").write_text(json.dumps(hist))
    print("done in", out["minutes"], "min")


if __name__ == "__main__":
    main()
