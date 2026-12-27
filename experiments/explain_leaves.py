"""Do the explanations point at the disease or at the background?

    python experiments/explain_leaves.py        writes results/explain.json

1. Inside the leaf: share of each map's weight that falls on the leaf, using the dataset's
   own background-free photos as the truth. A map that ignored the leaf would score the
   share of the photo that the leaf covers.
2. Hiding test: blur the 20% of patches ranked highest and see how far the confidence falls,
   compared with blurring 20% picked at random. Bigger fall = the map found what matters.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leafmoe.data import RAW, as_input, load as load_data  # noqa: E402
from leafmoe.models import GRID, N_TOKENS, SIZE  # noqa: E402
from leafmoe.train import load  # noqa: E402

HIDE = N_TOKENS // 5


def true_mask(name):
    im = Image.open(RAW / "segmented" / (name.rsplit(".", 1)[0] + "_final_masked.jpg")).convert("L")
    return torch.from_numpy((np.asarray(im.resize((SIZE, SIZE), Image.Resampling.BOX)) > 12).astype(np.float32))


def blur_out(x, rank):
    """Replace the chosen patches with a strongly blurred copy of the photo."""
    pick = torch.zeros(len(x), N_TOKENS).scatter_(1, rank[:, :HIDE], 1.0).view(-1, 1, GRID, GRID)
    pick = F.interpolate(pick, scale_factor=SIZE // GRID, mode="nearest")
    soft = F.interpolate(F.avg_pool2d(x, 32), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    return pick * soft + (1 - pick) * x


@torch.no_grad()
def study(model, x, mask):
    small = F.avg_pool2d(mask[:, None], SIZE // GRID).flatten(1)
    gen, rows = torch.Generator().manual_seed(0), []
    for i in range(0, len(x), 128):
        xb, m = x[i:i + 128], small[i:i + 128]
        o = model.explain(xb)
        p, top = o["logits"].softmax(-1).max(-1)
        cam = o["cam"][torch.arange(len(xb)), top].clamp_min(0)
        att = o["attention"]
        fall = lambda rank: p - model(blur_out(xb, rank))[0].softmax(-1)[torch.arange(len(xb)), top]
        rows.append(torch.stack([
            (cam * m).sum(1) / cam.sum(1).clamp_min(1e-9), m.mean(1), m[torch.arange(len(xb)), cam.argmax(1)],
            fall(cam.argsort(1, descending=True)), fall(att.argsort(1, descending=True)),
            fall(torch.rand(len(xb), N_TOKENS, generator=gen).argsort(1)),
            (att * m).sum(1) / att.sum(1), m[torch.arange(len(xb)), att.argmax(1)]], 1))
    keys = ["cam_on_leaf", "leaf_area", "peak_on_leaf", "fall_cam", "fall_attention", "fall_random",
            "attention_on_leaf", "attention_peak_on_leaf"]
    return dict(zip(keys, torch.cat(rows).mean(0).tolist()))


if __name__ == "__main__":
    data = load_data()
    x = as_input(data["test"][0])
    mask = torch.stack([true_mask(n) for n in data["test_names"]])
    rough = data["test_mask"][:, 0].float()
    iou = ((rough * mask).sum((1, 2)) / ((rough + mask) > 0).float().sum((1, 2)).clamp_min(1)).median().item()
    out = {"photos": len(x), "mask_overlap_median": iou, "models": {}}
    print(f"our outline against the dataset's own outline: median overlap {iou:.2f}")
    for path in sorted((ROOT / "checkpoints/leaf").glob("*.pt")):
        if path.stem == "teacher" or path.stem[:-2] in ("dense_small", "moe", "moe_kd", "moe_full"):
            r = out["models"][path.stem] = study(load(path), x, mask)
            print(path.stem, {k: round(v, 3) for k, v in r.items()})
    (ROOT / "results/explain.json").write_text(json.dumps(out, indent=1))
