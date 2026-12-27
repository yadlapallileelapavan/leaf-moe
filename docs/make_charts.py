"""Draw the result charts from results/*.json.

    python docs/make_charts.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/figures"
R = json.loads((ROOT / "results/results.json").read_text())
H = json.loads((ROOT / "results/histories.json").read_text())
M = R["models"]
INK, MUTED, GRID, BOARD, BLUE, GREY = "#0c2238", "#47596b", "#dde4ea", "#0b2f52", "#0072ce", "#8fa3b5"
ORANGE, GREEN = "#e4572e", "#00935e"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f6f9", "#0b2f52"])
plt.rcParams.update({
    "font.family": ["Bahnschrift", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
})
NAMES = {
    "teacher": "Teacher, all experts on", "dense_small": "Dense student, same work",
    "dense_small_kd": "Dense student, same work, distilled", "dense_large": "Dense student, same size",
    "moe": "Sparse student, labels only", "moe_kd": "Sparse student, copies answers",
    "moe_full": "Sparse student, copies answers and routing",
}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def dots(rows, name, height):
    fig, ax = plt.subplots(figsize=(9, height))
    for i, (label, key, strong) in enumerate(rows):
        a = M[key]["acc"]
        ax.scatter([100 * v for v in a["folds"]], [i] * 5, s=26, color=GREY, zorder=2, label="One fold" if i == 0 else None)
        ax.scatter(100 * a["mean"], i, s=120, color=BLUE if strong else BOARD, edgecolor="white", lw=1.5, zorder=3,
                   label="Mean of five folds" if i == 0 else None)
        ax.text(1.02, i, f"{100 * a['mean']:.2f}%", transform=ax.get_yaxis_transform(), va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Test accuracy (%), axis does not start at zero")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, name)


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, title, runs in [
        (axes[0], "All labels", [("moe", "Labels only", ORANGE), ("moe_full", "Distilled", BLUE)]),
        (axes[1], "One label in ten", [("few_moe", "Labels only", ORANGE), ("few_moe_full", "Distilled", BLUE)]),
    ]:
        for key, label, color in runs:
            v = 100 * np.array([[e["val_acc"] for e in H[key][f]] for f in sorted(H[key])])
            x = np.arange(1, v.shape[1] + 1)
            ax.fill_between(x, v.min(0), v.max(0), color=color, alpha=0.14, lw=0)
            ax.plot(x, v.mean(0), color=color, lw=2, label=label)
        ax.set(title=title, xlabel="Epoch", ylim=(0, 102), xlim=(1, v.shape[1]))
        ax.grid(axis="y")
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("Validation accuracy (%)")
    fig.tight_layout(w_pad=2.5)
    save(fig, "curves")


def loss_terms():
    h = H["moe_full"]["0"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.7))
    for ax, (k, t) in zip(axes, [("label", "Label loss"), ("answer", "Answer loss"), ("route", "Routing loss"), ("balance", "Balance loss")]):
        ax.plot([e["epoch"] for e in h], [e[k] for e in h], color=BLUE, lw=2)
        ax.set(title=t, xlabel="Epoch")
        ax.grid(axis="y")
        ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "loss_terms")


def sparsity():
    keys = ["moe_full", "k2", "k3", "k4"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    for ax, title, vals, fmt in [
        (axes[0], "Test accuracy (%)", [100 * M[k]["acc"]["mean"] for k in keys], "{:.2f}"),
        (axes[1], "Multiply-adds per image (thousand)", [M[k]["macs"] / 1e3 for k in keys], "{:.0f}"),
        (axes[2], "Time for one image (ms)", [M[k]["latency_ms"]["batch1"] for k in keys], "{:.2f}"),
    ]:
        if ax is axes[0]:
            for i, k in enumerate(keys):
                ax.scatter([i] * 5, [100 * v for v in M[k]["acc"]["folds"]], s=22, color=GREY)
            ax.scatter(range(4), vals, s=110, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
            ax.set_xlim(-0.5, 3.7)
            for i, v in enumerate(vals):
                ax.text(i + 0.14, v, fmt.format(v), va="center", ha="left", size=10)
        else:
            ax.bar(range(4), vals, width=0.5, color=BLUE)
            for i, v in enumerate(vals):
                ax.text(i, v, fmt.format(v), va="bottom", ha="center", size=10)
            ax.set_ylim(0, max(vals) * 1.15)
        ax.set_xticks(range(4), ["1", "2", "3", "4"])
        ax.set(title=title, xlabel="Experts per patch")
        ax.title.set_size(11.5)
        ax.grid(axis="y")
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=2)
    save(fig, "sparsity")


def duration():
    rows = [("Labels only", "moe", "long_moe"), ("Copies answers", "moe_kd", "long_moe_kd"), ("Copies answers\nand routing", "moe_full", "long_moe_full")]
    fig, ax = plt.subplots(figsize=(8, 2.7))
    for i, (_, a, b) in enumerate(rows):
        x, y = 100 * M[a]["acc"]["mean"], 100 * M[b]["acc"]["mean"]
        ax.plot([x, y], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter(x, i, s=110, color=ORANGE, edgecolor="white", lw=1.5, zorder=2, label="80 epochs" if i == 0 else None)
        ax.scatter(y, i, s=110, color=BLUE, edgecolor="white", lw=1.5, zorder=3, label="240 epochs" if i == 0 else None)
        for v, side in ((min(x, y), "right"), (max(x, y), "left")):
            ax.text(v + (0.06 if side == "left" else -0.06), i, f"{v:.2f}%", ha=side, va="center", size=10)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set(ylim=(2.5, -0.5), xlim=(96.8, 99.1), xlabel="Mean test accuracy (%), axis does not start at zero")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "duration")


def agreement():
    rows = [("Labels only", "moe"), ("Copies answers", "moe_kd"), ("Copies answers and routing", "moe_full")]
    fig, ax = plt.subplots(figsize=(8, 2.3))
    for i, (n, k) in enumerate(rows):
        v = 100 * M[k]["route_agree"]["mean"]
        ax.barh(i, v, height=0.5, color=BLUE if k == "moe_full" else GREY)
        ax.text(max(v, 25) + 1.5, i, f"{v:.0f}%", va="center")
    ax.axvline(25, color=INK, lw=1.2, ls="--")
    ax.text(25.8, -0.62, "chance, 25%", size=10, color=MUTED)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set(xlim=(0, 105), ylim=(2.5, -0.85), xlabel="Patches where student and teacher prefer the same expert (%)")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    save(fig, "agreement")


def confusion():
    c = np.array(R["confusion_moe_full"])
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    off = c.copy()
    np.fill_diagonal(off, 0)
    ax.imshow(off, cmap=SEQ, vmin=0, vmax=max(4, off.max()))
    for i in range(10):
        for j in range(10):
            if c[i, j]:
                dark = i != j and off[i, j] > 0.55 * max(4, off.max())
                ax.text(j, i, c[i, j], ha="center", va="center", size=10, color="white" if dark else INK,
                        alpha=0.6 if i == j else 1)
    ax.set(xticks=range(10), yticks=range(10), xlabel="Digit predicted", ylabel="True digit")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "confusion")


def experts():
    fig, axes = plt.subplots(1, 4, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    for l in range(2):
        a = 100 * np.array(M["moe_full"]["class_share"][l])
        ax = axes[l]
        ax.imshow(a, cmap=SEQ, vmin=0, vmax=70, aspect="auto")
        for i in range(10):
            for j in range(4):
                ax.text(j, i, f"{a[i, j]:.0f}", ha="center", va="center", size=9.5, color="white" if a[i, j] > 38 else INK)
        ax.set(xticks=range(4), xticklabels="ABCD", yticks=range(10), title=f"Layer {l + 1}: % of each\ndigit's patches", xlabel="Expert")
        if l == 0:
            ax.set_ylabel("Digit")
        p = np.array(M["moe_full"]["position_share"][l]).argmax(-1).reshape(4, 4)
        ax = axes[l + 2]
        ax.set(xlim=(0, 4), ylim=(4, 0), xticks=[], yticks=[], title=f"Layer {l + 1}: main expert\nat each position", aspect="equal")
        for r in range(4):
            for c in range(4):
                e = p[r, c]
                ax.add_patch(plt.Rectangle((c + 0.03, r + 0.03), 0.94, 0.94, color=["#0072ce", "#e4572e", "#00935e", "#8e3fa8"][e]))
                ax.text(c + 0.5, r + 0.5, "ABCD"[e], color="white", ha="center", va="center", size=13)
    for ax in axes:
        ax.tick_params(length=0)
        ax.title.set_size(11)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "experts")


if __name__ == "__main__":
    dots([(n, k, k == "moe_full") for k, n in NAMES.items()], "accuracy", 3.6)
    dots([("Labels only", "few_moe", False), ("Copies answers", "few_moe_kd", False),
          ("Copies answers and routing", "few_moe_full", True)], "few_labels", 1.8)
    # the same chart with large text and short names, for the slides
    short = ["Teacher", "Dense, same work", "Dense, same work, distilled", "Dense, same size", "Sparse, labels only", "Sparse, copies answers", "Sparse, copies both"]
    with plt.rc_context({"font.size": 15}):
        dots([(n, k, k == "moe") for n, k in zip(short, NAMES)], "accuracy_slide", 5.2)
    for f in (curves, loss_terms, sparsity, duration, agreement, confusion, experts):
        f()
    print("charts written to", FIG)
