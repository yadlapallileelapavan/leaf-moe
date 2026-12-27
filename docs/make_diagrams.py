"""Draw the block diagrams used in the app, the report and the slides.

    python docs/make_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, TINT, BOARD, LINE = "#0c2238", "#47596b", "#e9eff4", "#0b2f52", "#8fa3b5"
EXPERT = {"A": "#0072ce", "B": "#e4572e", "C": "#00935e", "D": "#8e3fa8"}
plt.rcParams.update({"font.family": ["Bahnschrift", "DejaVu Sans"], "text.color": INK, "svg.fonttype": "path"})


def canvas(w, h, scale=0.72):
    """Coordinates are w by h units. A scale below 1 makes the text larger against the boxes."""
    fig, ax = plt.subplots(figsize=(w * scale, h * scale))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, w, h, text="", fc="white", ec=INK, color=INK, size=11, bold=False, lw=1.4, va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ty = y + h / 2 if va == "center" else y + h - 0.24
    ax.text(x + w / 2, ty, text, ha="center", va="center", size=size, color=color,
            weight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p, q, color=INK, lw=1.6, style="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, linestyle=style,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def experts(ax, x, y, on, r=0.15, gap=0.37):
    for i, (n, c) in enumerate(EXPERT.items()):
        active = n in on
        ax.add_patch(Circle((x + i * gap, y), r, fc=c if active else "white", ec=c if active else LINE, lw=1.5))
        ax.text(x + i * gap, y - 0.01, n, ha="center", va="center", size=8, weight="bold",
                color="white" if active else MUTED)


def save(fig, name, svg=False):
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white")
    if svg:
        fig.savefig(ROOT / f"app/static/{name}.svg", facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = canvas(13, 6.6)
    box(ax, 0.2, 2.75, 1.35, 1.1, "Image\n8 × 8", fc=TINT, size=12)
    box(ax, 1.95, 2.75, 1.5, 1.1, "16 patches\n2 × 2 each", fc=TINT, size=12)
    arrow(ax, (1.55, 3.3), (1.95, 3.3))
    for y, title, layers, on, dim, fc in [
        (4.2, "Teacher: 2 layers, every expert on", 2, "ABCD", "Token size 96", "#f4f7fa"),
        (0.3, "Student: 2 layers, one expert on per patch", 2, "A", "Token size 32", "#f4f7fa"),
    ]:
        box(ax, 4.0, y, 6.35, 2.1, fc=fc, ec=BOARD, lw=2)
        ax.text(4.2, y + 1.8, title, size=12.5, weight="bold", va="center")
        ax.text(10.15, y + 1.8, dim, size=10.5, color=MUTED, va="center", ha="right")
        box(ax, 4.2, y + 0.35, 1.35, 1.05, "Embed and\nadd position", size=10.5)
        box(ax, 5.9, y + 0.35, 1.2, 1.05, "Self-\nattention", size=10.5)
        box(ax, 7.45, y + 0.35, 0.85, 1.05, "Router", size=10.5, fc=BOARD, color="white")
        box(ax, 8.6, y + 0.35, 1.6, 1.05)
        ax.text(9.4, y + 1.14, "4 experts", ha="center", va="center", size=10.5)
        experts(ax, 8.845, y + 0.68, on)
        for a, b in [(5.55, 5.9), (7.1, 7.45), (8.3, 8.6)]:
            arrow(ax, (a, y + 0.87), (b, y + 0.87), lw=1.3)
        ax.text(8.05, y + 0.17, f"Attention, router and experts repeat {layers} times", size=9.5, color=MUTED, ha="center", va="center")
        arrow(ax, (3.45, 3.3), (4.0, y + 1.05))
        box(ax, 10.8, y + 0.5, 1.95, 1.1, "Digit scores\n0 to 9", fc=TINT, size=12)
        arrow(ax, (10.35, y + 1.05), (10.8, y + 1.05))
    arrow(ax, (7.87, 4.2), (7.87, 2.42), color=EXPERT["B"], lw=2.4)
    ax.text(7.72, 3.3, "Routing distillation\ncopy which expert\nthe teacher prefers", ha="right", va="center", size=10.5)
    arrow(ax, (11.77, 4.7), (11.77, 1.92), color=EXPERT["A"], lw=2.4)
    ax.text(11.62, 3.3, "Answer distillation\ncopy the softened\nprobabilities", ha="right", va="center", size=10.5)
    save(fig, "architecture", svg=True)


def moe_layer():
    fig, ax = canvas(11, 4.6)
    box(ax, 0.2, 1.8, 1.4, 1.0, "One token\nx", fc=TINT, size=12)
    box(ax, 2.3, 1.8, 1.7, 1.0, "Router\nsoftmax(W x)", fc=BOARD, color="white", size=12)
    arrow(ax, (1.6, 2.3), (2.3, 2.3))
    weights = dict(A=0.07, B=0.81, C=0.09, D=0.03)
    for i, (n, c) in enumerate(EXPERT.items()):
        y, on = 3.75 - i * 1.05, n == "B"
        ax.add_patch(FancyBboxPatch((5.6, y - 0.32), 2.3, 0.72, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=c if on else "white", ec=c if on else LINE, lw=1.6))
        ax.text(6.75, y + 0.04, f"Expert {n}" + ("" if on else ", skipped"), ha="center", va="center", size=12,
                color="white" if on else MUTED, weight="bold" if on else "normal")
        arrow(ax, (4.0, 2.3), (5.6, y + 0.04), color=c if on else LINE, lw=3 if on else 1.1, style="-" if on else "--")
        ax.text(5.5, y + (0.3 if i < 3 else -0.22), f"{weights[n]:.0%}", ha="right", va="center", size=11, weight="bold" if on else "normal")
    arrow(ax, (7.9, 2.74), (9.1, 2.35), color=EXPERT["B"], lw=3)
    box(ax, 9.1, 1.8, 1.7, 1.0, "Output\n0.81 × B(x)", fc=TINT, size=12)
    save(fig, "moe_layer")


def objective():
    fig, ax = canvas(11, 4.9)
    rows = [
        ("True label", "Cross-entropy", "Is the digit right?", "1 − α", LINE),
        ("Teacher's\nsoftened answer", "KL divergence × T²", "Which digits look alike?", "α", EXPERT["A"]),
        ("Teacher's\nrouter weights", "KL divergence per patch", "Which expert suits this patch?", "β", EXPERT["B"]),
        ("Share of patches\nper expert", "Balance loss", "Are all experts being used?", "λ", EXPERT["C"]),
    ]
    for i, (src, name, why, w, c) in enumerate(rows):
        y = 3.85 - i * 1.18
        box(ax, 0.2, y, 2.75, 0.85, src, fc=TINT, size=11.5)
        box(ax, 3.6, y, 3.3, 0.85, f"{name}\n{why}", size=11)
        arrow(ax, (2.95, y + 0.42), (3.6, y + 0.42))
        arrow(ax, (6.9, y + 0.42), (8.65, 2.5), color=c, lw=2.2)
        ax.text(7.12, y + (0.62 if i < 3 else 0.08), w, size=13, weight="bold", ha="left")
    box(ax, 8.65, 1.9, 2.1, 1.2, "Total loss\nupdates the\nstudent only", fc=BOARD, color="white", size=12)
    save(fig, "objective")


def workflow():
    fig, ax = canvas(12, 3.0)
    steps = ["Split 1,797\nimages into\n5 folds", "Train the\nteacher on\nlabels", "Freeze the\nteacher", "Train each\nstudent on\nall four losses",
             "Keep the best\nvalidation\nweights", "Score once\non the unseen\ntest fold"]
    for i, s in enumerate(steps):
        x = 0.2 + i * 1.98
        box(ax, x, 0.9, 1.6, 1.3, s, fc=BOARD if i == 3 else TINT, color="white" if i == 3 else INK, size=11)
        ax.text(x + 0.02, 2.42, f"{i + 1}", size=13, weight="bold")
        if i < 5:
            arrow(ax, (x + 1.6, 1.55), (x + 1.98, 1.55))
    ax.text(6, 0.42, "Steps 2 to 6 are repeated for every fold, so each image is tested exactly once", ha="center", size=11, color=MUTED)
    save(fig, "workflow")


def system():
    fig, ax = canvas(12, 5.2)
    for x, w, t in [(0.2, 3.3, "Browser"), (4.35, 3.3, "FastAPI server"), (8.5, 3.3, "Models and files")]:
        box(ax, x, 0.3, w, 4.6, fc="#f4f7fa", ec=LINE)
        ax.text(x + w / 2, 4.6, t, ha="center", va="center", size=13, weight="bold")
    left = ["Drawing pad and route map", "Live training page", "Results page"]
    mid = ["POST /api/predict\nrun both models", "POST and GET /api/train\nbackground training thread", "GET /api/results"]
    right = ["Trained weights\ncheckpoints/*.pt", "moekd package\nmodels, losses, training loop", "Experiment output\nresults/results.json"]
    for i in range(3):
        y = 3.2 - i * 1.3
        box(ax, 0.4, y, 2.9, 0.95, left[i], size=11)
        box(ax, 4.55, y, 2.9, 0.95, mid[i], fc=BOARD, color="white", size=10.5)
        box(ax, 8.7, y, 2.9, 0.95, right[i], size=11)
        for a, b in [(3.3, 4.55), (7.45, 8.7)]:
            ax.add_patch(FancyArrowPatch((a, y + 0.47), (b, y + 0.47), arrowstyle="<|-|>", mutation_scale=13, color=INK, lw=1.5, shrinkA=2, shrinkB=2))
    save(fig, "system")


def use_case():
    fig, ax = canvas(10, 5.0)
    ax.add_patch(Circle((1.0, 3.3), 0.24, fc="white", ec=INK, lw=2))
    for a, b in [((1, 3.06), (1, 2.3)), ((0.6, 2.8), (1.4, 2.8)), ((1, 2.3), (0.65, 1.7)), ((1, 2.3), (1.35, 1.7))]:
        ax.plot(*zip(a, b), color=INK, lw=2)
    ax.text(1, 1.4, "User", ha="center", size=12.5, weight="bold")
    box(ax, 3.2, 0.2, 6.5, 4.6, fc="#f4f7fa", ec=LINE)
    from matplotlib.patches import Ellipse
    for i, t in enumerate(["Draw or pick a digit", "See the route of every patch", "Compare student with teacher", "Train a new student", "Read the experiment results"]):
        y = 4.3 - i * 0.9
        ax.add_patch(Ellipse((6.45, y), 4.6, 0.68, fc="white", ec=BOARD, lw=1.6))
        ax.text(6.45, y, t, ha="center", va="center", size=12)
        ax.plot([1.5, 4.15], [2.7, y], color=INK, lw=1.2)
    save(fig, "use_case")


def sequence():
    fig, ax = canvas(12, 5.4)
    actors = [("User", 1.35), ("Browser", 4.0), ("Server", 7.0), ("Student and teacher", 10.3)]
    for n, x in actors:
        box(ax, x - 1.15, 4.75, 2.3, 0.5, n, fc=BOARD, color="white", size=11.5)
        ax.plot([x, x], [0.2, 4.75], color=LINE, lw=1.2, ls="--", zorder=0)
    msgs = [(0, 1, "Draws a digit"), (1, 2, "Sends a 64 × 64 drawing"), (2, 2, "Crops and shrinks it to 8 × 8"), (2, 3, "Runs both models"),
            (3, 2, "Probabilities and expert choices"), (2, 1, "Answer, routes and costs"), (1, 0, "Shows the route map")]
    for i, (a, b, t) in enumerate(msgs):
        y, xa, xb = 4.25 - i * 0.6, actors[a][1], actors[b][1]
        if a == b:
            ax.plot([xa, xa + 0.45, xa + 0.45], [y + 0.1, y + 0.1, y - 0.15], color=INK, lw=1.5)
            arrow(ax, (xa + 0.45, y - 0.15), (xa, y - 0.15), lw=1.5)
            ax.text(xa + 0.58, y, t, va="center", size=10.5)
        else:
            arrow(ax, (xa, y), (xb, y), lw=1.5)
            ax.text((xa + xb) / 2, y + 0.15, t, ha="center", size=10.5)
    save(fig, "sequence")


if __name__ == "__main__":
    for f in (architecture, moe_layer, objective, workflow, system, use_case, sequence):
        f()
    print("diagrams written to", FIG)
