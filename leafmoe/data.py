"""Tomato leaf photos: loading, leaf-safe split, leaf masks and augmentation.

PlantVillage has several photos of the same leaf. All photos of one leaf go to the
same split, otherwise the test score would be too good. Its photos also share a plain
lab background, so training replaces the background in 70% of the images.
"""
import json
import math
import random
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from sklearn.datasets import load_sample_image

from .models import SIZE

ROOT = Path(__file__).resolve().parents[1]
LARGE, BIG = ROOT / "data/leaves144_train.npy", 144
RAW, CACHE = ROOT / "data/plantvillage", ROOT / "data/leaves96.npz"
FOLDERS = ["Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold", "Septoria_leaf_spot",
           "Spider_mites Two-spotted_spider_mite", "Target_Spot", "Tomato_Yellow_Leaf_Curl_Virus",
           "Tomato_mosaic_virus", "healthy"]
CLASSES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mould", "Septoria leaf spot",
           "Spider mites", "Target spot", "Yellow leaf curl virus", "Mosaic virus", "Healthy"]


def read(path, size=SIZE):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BOX))


def leaf_of(folder, name, table):
    """Identity of the physical leaf, and whether the dataset itself states it.

    For photos missing from the dataset's list: "Leaf 69.1" is leaf 69, and photos with only a
    camera number are kept together in blocks of 20, because neighbouring shots can show one leaf.
    """
    key = name.split("___")[-1].rsplit(".", 1)[0].lower().strip()
    hits = [h for h in table.get(key, []) if h.startswith(folder + ":::")]
    if hits:
        return hits[0], True
    m = re.match(r"(.*leaf (\d+))", key)
    if m and int(m[2]) < 2000:       # larger ones are camera numbers too
        return f"{folder}:::{m[1]}", False
    if m := re.match(r"(.*?)(\d+)\D*$", key):
        return f"{folder}:::{m[1]}block{int(m[2]) // 20}", False
    return f"{folder}:::{name}", False


def black_background(images):
    """Photos whose background was already painted black. In this dataset all of them are late blight,
    so a model could learn "black means late blight". They are left out of every split."""
    edge = np.concatenate([images[:, :4].reshape(len(images), -1, 3), images[:, -4:].reshape(len(images), -1, 3),
                           images[:, :, :4].reshape(len(images), -1, 3)], 1)
    return (edge.max(-1) < 14).mean(1) > 0.6


def prepare():
    """Resize every photo once and write the split. 70% train, 15% validation, 15% test, by leaf."""
    table = json.loads((RAW / "leaf-map.json").read_text())
    names, labels, leaves, known = [], [], [], 0
    for c, f in enumerate(FOLDERS):
        folder = "Tomato___" + f
        for p in sorted((RAW / "color" / folder).iterdir()):
            if p.suffix == ".part":
                continue
            leaf, ok = leaf_of(folder, p.name, table)
            known += ok
            names.append(f"{folder}/{p.name}")
            labels.append(c)
            leaves.append(leaf)
    split = np.empty(len(names), dtype="U5")
    y, leaves = np.array(labels), np.array(leaves)
    for c in range(len(FOLDERS)):
        idx = np.where(y == c)[0]
        groups = sorted(set(leaves[idx]))
        random.Random(58 + c).shuffle(groups)
        target = {"test": 0.15 * len(idx), "val": 0.15 * len(idx)}
        where, count = {}, {"test": 0, "val": 0}
        for g in groups:
            size = int((leaves[idx] == g).sum())
            part = next((s for s in ("test", "val") if count[s] < target[s]), "train")
            if part != "train":
                count[part] += size
            where[g] = part
        split[idx] = [where[g] for g in leaves[idx]]
    with ThreadPoolExecutor(12) as ex:
        images = np.stack(list(ex.map(lambda n: read(RAW / "color" / n), names)))
    keep, names = ~black_background(images), np.array(names)
    left_out = names[~keep].tolist()
    images, y, names, leaves, split = images[keep], y[keep], names[keep], leaves[keep], split[keep]
    with ThreadPoolExecutor(12) as ex:
        np.save(LARGE, np.stack(list(ex.map(lambda n: read(RAW / "color" / n, BIG), names[split == "train"]))))
    with ProcessPoolExecutor(8) as ex:
        masks = np.stack(list(ex.map(outline, images, chunksize=100)))
    np.savez(CACHE, images=images, masks=masks, labels=y, names=names, leaves=leaves, split=split)
    (ROOT / "data/split.json").write_text(json.dumps({**{s: names[split == s].tolist() for s in ("train", "val", "test")}, "left_out_black_background": left_out}))
    print(f"{len(names)} photos, {len(set(leaves))} leaves, leaf known for {known}, {len(left_out)} left out (black background)")
    for s in ("train", "val", "test"):
        print(s, (split == s).sum(), np.bincount(y[split == s]).tolist())


@lru_cache
def load():
    """{'train': (uint8 images as B,3,H,W, labels), ...} plus the photo names."""
    d = np.load(CACHE)
    out = {}
    for s in ("train", "val", "test"):
        k = d["split"] == s
        out[s] = (torch.from_numpy(d["images"][k]).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(d["labels"][k]).long())
        out[s + "_names"] = d["names"][k].tolist()
        out[s + "_mask"] = torch.from_numpy(d["masks"][k])[:, None]
    for s in ("val", "test"):
        x = as_input(out[s][0])
        x = swap_background(x, out[s + "_mask"], backgrounds(len(x), torch.Generator().manual_seed(7), s))
        out[s + "_new"] = ((x * 255).round().byte(), out[s][1])
    return out


def as_input(x):
    return x.float() / 255


# ---------------------------------------------------------------- leaf outline
def outline(photo):
    """Leaf outline of one photo, (H, W, 3) uint8 -> (H, W) bool.

    The usual colour of the photo's border is taken as background. Leaf pixels are the ones whose
    colour is far from it (threshold chosen per photo, Otsu). Holes are then filled, because
    diseased spots are often grey or brown and must stay part of the leaf.
    """
    a = ndimage.gaussian_filter(photo.astype(np.float32) / 255, (1, 1, 0))
    c = a - a.mean(-1, keepdims=True)
    border = np.concatenate([c[:5].reshape(-1, 3), c[-5:].reshape(-1, 3), c[:, :5].reshape(-1, 3), c[:, -5:].reshape(-1, 3)])
    far = np.sqrt(((c - np.median(border, 0)) ** 2).sum(-1))
    count, edges = np.histogram(far, 128)
    mid = (edges[:-1] + edges[1:]) / 2
    w, mu = count.cumsum(), (count * mid).cumsum()
    between = (mu[-1] * w - w[-1] * mu) ** 2 / np.maximum(w * (w[-1] - w), 1)
    m = np.pad(far > 0.8 * mid[between[:-1].argmax()], 8)
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=3))
    parts, n = ndimage.label(ndimage.binary_opening(m))
    if n:
        size = np.bincount(parts.ravel())
        size[0] = 0
        m = parts == size.argmax()
    return m[8:-8, 8:-8]


def swap_background(x, mask, scene):
    """x and scene: (B, 3, H, W) in 0..1, mask: (B, 1, H, W) of 0 or 1. Photos without a usable outline stay as they are."""
    area = mask.float().mean((1, 2, 3), keepdim=True)
    m = F.avg_pool2d(mask.float(), 3, 1, 1)
    m = torch.where((area > 0.03) & (area < 0.92), m, torch.ones_like(m))
    return m * x + (1 - m) * scene


@lru_cache
def _scene(name):
    """Scenes from two photos that come with scikit-learn. Training, validation and test never share one."""
    file, left, right = {"train": ("china.jpg", 0, 380), "val": ("china.jpg", 380, 640), "test": ("flower.jpg", 0, 640)}[name]
    return torch.from_numpy(load_sample_image(file)[:, left:right].copy()).permute(2, 0, 1).float() / 255


def backgrounds(n, gen, scene="train"):
    """Crops of an ordinary photo with random brightness and colour order. Validation and test use other scenes."""
    img = _scene(scene)
    out = []
    for _ in range(n):
        s = int(torch.randint(60, 250, (1,), generator=gen))
        top = int(torch.randint(img.shape[1] - s, (1,), generator=gen))
        left = int(torch.randint(img.shape[2] - s, (1,), generator=gen))
        c = F.interpolate(img[None, :, top:top + s, left:left + s], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0]
        if torch.rand(1, generator=gen) < 0.5:
            c = c[torch.randperm(3, generator=gen)]
        out.append(c * (0.5 + 0.8 * torch.rand(1, generator=gen)))
    return torch.stack(out).clamp(0, 1)


def textures(n, gen):
    """Invented backgrounds: random colours with noise at several sizes, a little like soil, cloth or grass."""
    r = lambda *shape: torch.rand(*shape, generator=gen)
    a, b = r(n, 3, 1, 1), r(n, 3, 1, 1)
    mix = torch.zeros(n, 1, SIZE, SIZE)
    for cells in (3, 6, 12, 24, 48, 96):
        noise = F.interpolate(r(n, 1, cells, cells), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        mix = mix + noise * r(n, 1, 1, 1) ** 2
    lo, hi = mix.amin((2, 3), keepdim=True), mix.amax((2, 3), keepdim=True)
    mix = (mix - lo) / (hi - lo)
    return a + (b - a) * mix * r(n, 1, 1, 1)


def new_scenes(x, gen):
    """One background per photo: ordinary photo, invented texture, or out-of-focus leaves."""
    n = len(x)
    near = x[torch.randperm(n, generator=gen)]
    k = int(torch.randint(2, 5, (1,), generator=gen))
    near = F.interpolate(F.avg_pool2d(near[:, :, 20:76, 20:76], 2 * k), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    kind = torch.rand(n, generator=gen)[:, None, None, None]
    return torch.where(kind < 0.3, backgrounds(n, gen), torch.where(kind < 0.75, textures(n, gen), near))


def large_train():
    """Training photos at 144 x 144, in the order of load()["train"]. Turning and zooming these keeps the
    result as sharp as a normal 96 x 96 photo; doing it on the small ones would blur every training photo."""
    return torch.from_numpy(np.load(LARGE, mmap_mode="c")).permute(0, 3, 1, 2)


def augment(x, mask, gen, swap=0.7):
    """Random turn, zoom, flip, sharpness, light and colour; often a new background. Any size in, SIZE out, 0..1."""
    b = len(x)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(b, generator=gen)
    pick = torch.where(torch.rand(b, generator=gen) < swap)[0]
    if len(pick):
        x = x.clone()
        x[pick] = swap_background(x[pick], F.interpolate(mask[pick].float(), size=x.shape[2:]),
                                  F.interpolate(new_scenes(x[pick], gen), size=x.shape[2:], mode="bilinear", align_corners=False))
    ang, zoom, flip = r(-math.pi, math.pi), r(0.7, 1.15), torch.where(torch.rand(b, generator=gen) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * zoom, torch.sin(ang) * zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, r(-0.12, 0.12)], 1), torch.stack([sin * flip, cos, r(-0.12, 0.12)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, (b, 3, SIZE, SIZE), align_corners=False), padding_mode="reflection", align_corners=False)
    s = lambda v: v[:, None, None, None]
    x = torch.lerp(x, F.avg_pool2d(x, 3, 1, 1, count_include_pad=False), s(r(-1, 0.8)))   # sharper or out of focus
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * s(r(0.75, 1.25))                                    # colour strength
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (mean + (x - mean) * s(r(0.75, 1.3))) * s(r(0.75, 1.25))                # contrast, light
    return (x * (1 + 0.08 * torch.randn(b, 3, 1, 1, generator=gen))).clamp(0, 1)  # colour cast


if __name__ == "__main__":
    prepare()
