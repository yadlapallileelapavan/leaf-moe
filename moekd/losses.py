"""The four terms of the training objective."""
import torch
import torch.nn.functional as F


def answer_distillation(student_logits, teacher_logits, temperature):
    """T^2 * KL(teacher || student) on temperature-softened class probabilities."""
    t = temperature
    return t * t * F.kl_div(
        F.log_softmax(student_logits / t, -1), F.log_softmax(teacher_logits / t, -1),
        log_target=True, reduction="batchmean",
    )


def layer_map(student_depth, teacher_depth):
    """Pair each student layer with an evenly spaced teacher layer, e.g. 2 and 2 -> [0, 1], 2 and 4 -> [1, 3]."""
    return [round((i + 1) * teacher_depth / student_depth) - 1 for i in range(student_depth)]


def routing_distillation(student_routes, teacher_routes):
    """KL(teacher gate || student gate), averaged over tokens and paired layers."""
    terms = []
    for s, t in zip(student_routes, layer_map(len(student_routes), len(teacher_routes))):
        logq, p = s["logits"].log_softmax(-1), teacher_routes[t]["probs"]
        terms.append((p * (p.clamp_min(1e-9).log() - logq)).sum(-1).mean())
    return torch.stack(terms).mean()


def load_balance(routes):
    """Switch-Transformer balance loss: E * sum(token share * mean gate). 1.0 = even."""
    terms = []
    for r in routes:
        n = r["probs"].shape[-1]
        share = F.one_hot(r["chosen"], n).float().mean((0, 1, 2))
        terms.append(n * (share * r["probs"].mean((0, 1))).sum())
    return torch.stack(terms).mean()


def router_information(routes):
    """Negative mutual information between tokens and experts (teacher only).

    Low when every token has a clear favourite expert AND all experts are used
    equally. Without it a fully active teacher has no reason to specialise its
    experts, so its routing would hold nothing for the student to learn.
    """
    terms = []
    for r in routes:
        p = r["probs"].clamp_min(1e-9)
        m = p.mean((0, 1))
        terms.append((m * m.log()).sum() - (p * p.log()).sum(-1).mean())
    return torch.stack(terms).mean()
