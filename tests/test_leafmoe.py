"""Checks for the leaf model. Tests that need photos or trained files are skipped without them."""
import json
import re

import numpy as np
import pytest
import torch

from leafmoe.data import CACHE, CLASSES, ROOT, augment, leaf_of, outline
from leafmoe.models import DENSE_SMALL, N_TOKENS, STUDENT, TEACHER, LeafMoE, cost

needs_photos = pytest.mark.skipif(not CACHE.exists(), reason="run experiments/get_leaves.py and python -m leafmoe.data")
needs_app = pytest.mark.skipif(not (ROOT / "web/model/leaf.onnx").exists(), reason="run python -m leafmoe.export")


def test_each_patch_visits_one_expert():
    m, seen = LeafMoE(STUDENT).eval(), []
    for b in m.blocks:
        for e in b.moe.experts:
            e.register_forward_hook(lambda _, i, o: seen.append(len(i[0])))
    m(torch.rand(2, 3, 96, 96))
    assert sum(seen) == 2 * N_TOKENS * STUDENT.depth


@pytest.mark.parametrize("cfg", [STUDENT, TEACHER, DENSE_SMALL])
def test_gradcam_matches_autograd(cfg):
    torch.manual_seed(1)
    m, x = LeafMoE(cfg).eval(), torch.rand(2, 3, 96, 96)
    h = m.tokens(x)[0].detach().requires_grad_()
    m.head(h.mean(1))[:, 4].sum().backward()
    weight = h.grad.mean(1, keepdim=True)                       # Grad-CAM: average gradient per feature
    assert torch.allclose((weight * h).sum(-1), m.explain(x)["cam"][:, 4], atol=1e-5)


def test_cam_adds_up_to_the_score():
    m, x = LeafMoE(STUDENT).eval(), torch.rand(3, 3, 96, 96)
    o = m.explain(x)
    assert torch.allclose(o["cam"].sum(-1) + m.head.bias, o["logits"], atol=1e-4)
    assert torch.allclose(o["logits"], m(x)[0], atol=1e-4)


def test_attention_rollout_is_a_distribution():
    a = LeafMoE(STUDENT).eval().explain(torch.rand(2, 3, 96, 96))["attention"]
    assert a.min() >= 0 and torch.allclose(a.sum(1), torch.ones(2), atol=1e-4)


def test_cost_counts_real_weights():
    c = cost(STUDENT)
    expert = sum(p.numel() for p in LeafMoE(STUDENT).blocks[0].moe.experts[0].parameters())
    assert c["params"] - c["active_params"] == 3 * 3 * expert


def test_leaf_names_are_grouped():
    f = "Tomato___healthy"
    assert leaf_of(f, "a___GH_HL Leaf 259.1.JPG", {})[0] == leaf_of(f, "b___GH_HL Leaf 259.2.JPG", {})[0]
    assert leaf_of(f, "a___GH_HL Leaf 25.JPG", {})[0] != leaf_of(f, "b___GH_HL Leaf 259.JPG", {})[0]
    assert leaf_of(f, "a___GHLB2 Leaf 8855.JPG", {})[0] == leaf_of(f, "b___GHLB2 Leaf 8856.JPG", {})[0]


def test_outline_keeps_diseased_spots():
    photo = np.full((96, 96, 3), 128, np.uint8)
    photo[24:72, 24:72] = (50, 150, 25)
    photo[40:50, 40:50] = 128                                    # a grey spot in the middle of the leaf
    m = outline(photo)
    assert m[45, 45] and m[30, 30] and not m[5, 5]


def test_augment_keeps_range_and_repeats():
    x, m = torch.rand(6, 3, 96, 96), torch.zeros(6, 1, 96, 96, dtype=torch.bool)
    m[:, :, 20:70, 20:70] = True
    a, b = (augment(x, m, torch.Generator().manual_seed(3)) for _ in range(2))
    assert torch.equal(a, b) and a.shape == x.shape and a.min() >= 0 and a.max() <= 1


@needs_photos
def test_no_leaf_is_in_two_splits():
    d = np.load(CACHE)
    parts = [set(d["leaves"][d["split"] == s]) for s in ("train", "val", "test")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


@needs_app
def test_phone_file_matches_pytorch():
    from leafmoe.export import check
    from leafmoe.train import load
    assert check(load(ROOT / "checkpoints/leaf/moe_full_0.pt"), ROOT / "web/model/leaf.onnx", torch.rand(5, 3, 96, 96)) < 1e-3


@needs_app
def test_app_words_match_the_model():
    text = (ROOT / "web/text.js").read_text(encoding="utf8")
    names = re.findall(r'\{ en: \["([^"]+)"', text)
    assert [n.replace(" leaf", "") if n.startswith("Healthy") else n for n in names] == CLASSES
    assert json.loads((ROOT / "web/model/info.json").read_text())["classes"] == CLASSES


@needs_app
def test_offline_list_has_real_files():
    core = re.search(r"CORE = \[(.*?)\]", (ROOT / "web/sw.js").read_text(), re.S)[1]
    missing = [f for f in re.findall(r'"([^"]+)"', core) if f != "./" and not (ROOT / "web" / f).exists()]
    assert not missing


@needs_photos
def test_no_photo_with_a_painted_background():
    from leafmoe.data import black_background
    assert not black_background(np.load(CACHE)["images"]).any()
