"""Data loading, 5-fold splits, augmentation and drawing pre-processing.

The dataset is the UCI "Optical Recognition of Handwritten Digits" test set that
ships inside scikit-learn: 1,797 images, 8x8 pixels, values 0..16, ten classes.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split

N_FOLDS = 5
SPLIT_SEED = 42


def load_arrays():
    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)
    return x, d.target.astype(np.int64)


def fold_indices(fold):
    """Return (train, val, test) indices. Each image is in exactly one test fold."""
    x, y = load_arrays()
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    rest, test = list(skf.split(x, y))[fold]
    train, val = train_test_split(rest, test_size=0.2, stratify=y[rest], random_state=SPLIT_SEED)
    return train, val, test


def load_fold(fold):
    x, y = load_arrays()
    return {
        name: (torch.from_numpy(x[i]), torch.from_numpy(y[i]))
        for name, i in zip(("train", "val", "test"), fold_indices(fold))
    }


def augment(x, gen):
    """Small random rotation, scaling and shift of a batch of 8x8 images."""
    n = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=gen)
    a, s = u(-12, 12) * math.pi / 180, u(0.88, 1.12)
    tx, ty = u(-0.14, 0.14), u(-0.14, 0.14)
    theta = torch.stack(
        [torch.stack([a.cos() * s, -a.sin() * s, tx], 1), torch.stack([a.sin() * s, a.cos() * s, ty], 1)], 1
    )
    grid = F.affine_grid(theta, (n, 1, 8, 8), align_corners=False)
    return F.grid_sample(x[:, None], grid, align_corners=False)[:, 0]


def drawing_to_input(pixels):
    """Turn a square grey drawing (0..1, ink = 1) into the 8x8 form the dataset uses.

    The UCI images were made by fitting each digit into a 32x32 bitmap and counting
    ink pixels in 4x4 blocks. The same steps are repeated here. Digits in the dataset
    are about 5.4 columns wide, so wide drawings are narrowed to 20 of 32 pixels.
    """
    img = np.asarray(pixels, dtype=np.float32)
    ink = img > 0.35
    if not ink.any():
        return None
    r, c = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    crop = torch.from_numpy(img[r[0] : r[-1] + 1, c[0] : c[-1] + 1])[None, None]
    h, w = crop.shape[-2:]
    scale = 32.0 / max(h, w)
    nh, nw = max(1, round(h * scale)), min(20, max(1, round(w * scale)))
    fit = F.interpolate(crop, size=(nh, nw), mode="bilinear", align_corners=False)
    canvas = torch.zeros(1, 1, 32, 32)
    top, left = (32 - nh) // 2, (32 - nw) // 2
    canvas[..., top : top + nh, left : left + nw] = fit
    return F.avg_pool2d((canvas > 0.4).float(), 4)[0, 0]
