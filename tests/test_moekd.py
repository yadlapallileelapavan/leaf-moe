"""Run with: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moekd import losses  # noqa: E402
from moekd.data import N_FOLDS, drawing_to_input, fold_indices  # noqa: E402
from moekd.models import STUDENT, TEACHER, ModelConfig, MoELayer, PatchMoE, cost, patchify  # noqa: E402
from moekd.train import _labelled_mask  # noqa: E402


def test_folds_do_not_leak_and_cover_everything():
    seen = []
    for f in range(N_FOLDS):
        tr, va, te = map(set, fold_indices(f))
        assert not (tr & va or tr & te or va & te)
        seen += te
    assert sorted(seen) == list(range(1797))


def test_patchify_keeps_reading_order():
    img = torch.arange(64.0).view(1, 8, 8)
    p = patchify(img)
    assert p.shape == (1, 16, 4)
    assert p[0, 0].tolist() == [0, 1, 8, 9]
    assert p[0, 5].tolist() == [18, 19, 26, 27]


def test_only_chosen_experts_run():
    """Sparsity must be real: an expert may only receive the tokens routed to it."""
    layer, seen = MoELayer(STUDENT), []
    for e in layer.experts:
        e.register_forward_hook(lambda m, i, o: seen.append(len(i[0])))
    _, route = layer(torch.randn(3, 16, STUDENT.dim))
    assert sum(seen) == 3 * 16 * STUDENT.top_k
    assert route["chosen"].shape == (3, 16, 1)


def test_sparse_output_equals_masked_dense_sum():
    layer = MoELayer(ModelConfig(top_k=2))
    x = torch.randn(2, 16, 32)
    out, r = layer(x)
    every = torch.stack([e(x) for e in layer.experts], -2)
    mask = torch.zeros_like(r["probs"]).scatter(-1, r["chosen"], 1.0)
    assert torch.allclose(out, (every * (r["probs"] * mask)[..., None]).sum(-2), atol=1e-5)


def test_router_gets_gradient_when_top_k_is_one():
    m = PatchMoE(STUDENT)
    m(torch.rand(4, 8, 8))[0].sum().backward()
    assert all(b.moe.router.weight.grad.abs().sum() > 0 for b in m.blocks)


def test_distillation_losses_are_zero_for_identical_models():
    m = PatchMoE(STUDENT).eval()
    logits, routes = m(torch.rand(4, 8, 8))
    assert losses.answer_distillation(logits, logits, 4.0).item() == pytest.approx(0, abs=1e-5)
    assert losses.routing_distillation(routes, routes).item() == pytest.approx(0, abs=1e-5)


def test_layer_map_pairs_layers_by_relative_depth():
    assert losses.layer_map(STUDENT.depth, TEACHER.depth) == [0, 1]
    assert losses.layer_map(2, 4) == [1, 3]


def test_balance_loss_is_one_when_even_and_larger_when_collapsed():
    even = {"probs": torch.full((1, 4, 4), 0.25), "chosen": torch.arange(4).view(1, 4, 1)}
    p = torch.tensor([0.97, 0.01, 0.01, 0.01]).expand(1, 4, 4)
    collapsed = {"probs": p, "chosen": torch.zeros(1, 4, 1, dtype=torch.long)}
    assert losses.load_balance([even]).item() == pytest.approx(1.0)
    assert losses.load_balance([collapsed]).item() > 3


def test_cost_counts_skipped_experts():
    c = cost(STUDENT)
    per_expert = sum(p.numel() for p in PatchMoE(STUDENT).blocks[0].moe.experts[0].parameters())
    assert c["params"] - c["active_params"] == STUDENT.depth * 3 * per_expert


def test_label_share_is_balanced():
    y = torch.arange(1000) % 10
    m = _labelled_mask(y, 0.1, 0)
    assert torch.bincount(y[m]).tolist() == [10] * 10


def test_drawing_is_cropped_and_empty_pad_is_rejected():
    blank = np.zeros((64, 64))
    assert drawing_to_input(blank) is None
    blank[5:25, 40:50] = 1                       # a small stroke in one corner
    x = drawing_to_input(blank)
    assert x.shape == (8, 8) and x.max() == 1
    assert x[0].max() == 1 and x[7].max() == 1   # stretched to full height
