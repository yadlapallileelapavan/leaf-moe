"""Turn a trained student into the ONNX file that phones and boards run.

    python -m leafmoe.export

The sparse layer stays sparse in the file: each expert is run on a gathered list of its
own patches, so skipped experts cost nothing on the device either.
"""
import json
import random
import shutil
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image

from .data import CLASSES, RAW, ROOT, as_input, load as load_data
from .models import GRID, SIZE, cost
from .train import load, predict

LEAF_COLOUR = 0.12   # a pixel counts as leaf when it is this much greener or yellower than blue
NAMES = ["logits", "cam", "attention", "gates"]


class Phone(nn.Module):
    """One photo in, everything the screen needs out."""

    def __init__(self, model, explain):
        super().__init__()
        self.model, self.full = model, explain

    def forward(self, photo):
        if self.full:
            return tuple(self.model.explain(photo).values())
        return self.model(photo)[0]


def export(model, path, explain):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = (NAMES if model.cfg.experts > 1 else NAMES[:3]) if explain else NAMES[:1]
    torch.onnx.export(Phone(model, explain).eval(), (torch.rand(1, 3, SIZE, SIZE),), str(path), input_names=["photo"],
                      output_names=names, opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path))
    return path


def session(path, threads=1):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


@torch.no_grad()
def check(model, path, x):
    """Largest difference between PyTorch and the exported file."""
    s, worst = session(path), 0.0
    for i in range(len(x)):
        a = model.explain(x[i:i + 1])
        for name, v in zip([o.name for o in s.get_outputs()], s.run(None, {"photo": x[i:i + 1].numpy()})):
            worst = max(worst, float(np.abs(a[name].numpy() - v).max()))
    return worst


def thresholds(model, data):
    """Limits the app uses to say "no leaf found" or "not sure", chosen on validation photos only."""
    x, y = as_input(data["val"][0]), data["val"][1]
    p, top = predict(model, data["val"][0]).softmax(-1).max(-1)
    sure = next((t for t in np.arange(0.3, 0.96, 0.05) if (top == y)[p >= t].float().mean() >= 0.98), 0.95)
    kept = p >= sure
    share = ((x[:, :2].amax(1) - x[:, 2]) > LEAF_COLOUR).float().mean((1, 2))
    print(f"not sure below {sure:.2f}: answers {100 * kept.float().mean():.1f}% of validation photos, right on {100 * (top == y)[kept].float().mean():.1f}%")
    return {"sure_min": round(float(sure), 2), "leaf_colour": LEAF_COLOUR, "leaf_min": round(float(share.quantile(0.005)) * 0.8, 3)}


def samples(data):
    """One unseen test photo per class. Picked at random, not because the model gets them right."""
    folder = ROOT / "web/samples"
    folder.mkdir(parents=True, exist_ok=True)
    y, rng, out = data["test"][1].numpy(), random.Random(58), []
    for c in [2, 7, 0, 9, 5, 3, 1, 4, 6, 8]:
        name = data["test_names"][rng.choice(np.where(y == c)[0].tolist())]
        Image.open(RAW / "color" / name).convert("RGB").save(folder / f"{c}.jpg", quality=90)
        out.append({"file": f"{c}.jpg", "label": c, "source": name})
    (folder / "list.json").write_text(json.dumps(out, indent=1))


def main(name="moe_full_0"):
    data, web, edge = load_data(), ROOT / "web/model", ROOT / "edge"
    model = load(ROOT / f"checkpoints/leaf/{name}.pt")
    path = export(model, web / "leaf.onnx", True)
    diff = check(model, path, as_input(data["test"][0][:50]))
    print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB, largest difference from PyTorch {diff:.1e}")
    assert diff < 1e-3
    for out, ckpt in (("student", name), ("dense", "dense_small_0"), ("teacher", "teacher")):
        shutil.copy(export(load(ROOT / f"checkpoints/leaf/{ckpt}.pt"), web / f"{out}.onnx", False), edge / f"{out}.onnx")
    pick = np.random.default_rng(58).permutation(len(data["test"][1]))[:300]
    np.savez_compressed(edge / "photos.npz", photos=data["test"][0][pick].numpy(), labels=data["test"][1][pick].numpy())
    (web / "info.json").write_text(json.dumps({"classes": CLASSES, "size": SIZE, "grid": GRID, "model": name, **model.cfg.to_dict(),
                                               **cost(model.cfg), **thresholds(model, data)}, indent=1))
    for f in ("leaf.onnx", "info.json"):
        shutil.copy(web / f, edge / f)
    samples(data)
    full = json.loads((ROOT / "results/leaves.json").read_text())
    keep = ("params", "active_params", "macs", "acc", "acc_new_background", "route_agree", "load_cv", "seeds")
    explain = json.loads((ROOT / "results/explain.json").read_text())
    (web / "results.json").write_text(json.dumps({"sizes": full["sizes"], "explain": {k: v for k, v in explain["models"][name].items()},
        "models": {k: {a: (v[a] if not isinstance(v[a], dict) else {b: v[a][b] for b in ("mean", "sd")}) for a in keep if a in v} for k, v in full["models"].items()}}))


if __name__ == "__main__":
    main(*sys.argv[1:])
