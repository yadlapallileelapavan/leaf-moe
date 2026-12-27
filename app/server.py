"""Web app: draw a digit, watch its patches get routed, train a student live.

    python app/server.py        then open http://127.0.0.1:8000
"""
import json
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moekd.data import drawing_to_input, load_fold  # noqa: E402
from moekd.losses import layer_map  # noqa: E402
from moekd.models import ModelConfig, STUDENT, cost  # noqa: E402
from moekd.train import TrainConfig, accuracy, fit, load, make_pool  # noqa: E402

FOLD = 0   # the app shows the models from fold 0, on images those models never saw
STATIC = Path(__file__).parent / "static"
STUDENTS = {1: "moe_full", 2: "k2", 3: "k3", 4: "k4"}
app = FastAPI(title="MoE routing and distillation")


@lru_cache
def model(name):
    path = ROOT / "checkpoints" / f"{name}_fold{FOLD}.pt"
    if not path.exists():
        raise HTTPException(503, f"{path.name} is missing. Run: python experiments/run_all.py")
    return load(path)


@lru_cache
def fold_data():
    return load_fold(FOLD)


POOL_LOCK = threading.Lock()


@lru_cache
def _pool():
    return make_pool(fold_data()["train"][0], model("teacher"), seed=FOLD)


def pool():
    """The teacher's outputs, prepared once. The lock stops two threads doing it twice."""
    with POOL_LOCK:
        return _pool()


# ---------------------------------------------------------------- prediction
Unit = Annotated[float, Field(ge=0, le=1)]


class PredictIn(BaseModel):
    grid: list[list[Unit]] | None = None       # an 8x8 image, or
    drawing: list[list[Unit]] | None = None    # a square drawing to be pre-processed
    top_k: int = Field(1, ge=1, le=4)
    temperature: float = Field(4.0, ge=1, le=20)


def square(rows, size, what):
    if len(rows) != size or any(len(r) != size for r in rows):
        raise HTTPException(422, f"{what} must be {size} by {size}")
    return rows


@torch.no_grad()
def trace(m, x):
    logits, routes = m(x)
    return logits[0], [
        {"probs": r["probs"][0].tolist(), "chosen": r["chosen"][0].tolist()} for r in routes
    ]


@app.post("/api/predict")
def predict(body: PredictIn):
    if body.drawing is not None:
        x = drawing_to_input(square(body.drawing, len(body.drawing), "drawing"))
        if x is None:
            raise HTTPException(422, "The drawing is empty")
    elif body.grid is not None:
        x = torch.tensor(square(body.grid, 8, "grid"))
    else:
        raise HTTPException(422, "Send a grid or a drawing")
    teacher, student = model("teacher"), model(STUDENTS[body.top_k])
    t_logits, t_routes = trace(teacher, x[None])
    s_logits, s_routes = trace(student, x[None])
    pairs = layer_map(len(s_routes), len(t_routes))
    return {
        "input": x.tolist(),
        "student": {"probs": s_logits.softmax(-1).tolist(), "routes": s_routes, "cost": cost(student.cfg)},
        "teacher": {
            "probs": t_logits.softmax(-1).tolist(),
            "soft": (t_logits / body.temperature).softmax(-1).tolist(),
            "routes": [t_routes[i] for i in pairs],
            "layers": [i + 1 for i in pairs],
            "cost": cost(teacher.cfg),
        },
    }


@app.get("/api/samples")
def samples():
    """Three unseen test images per digit."""
    x, y = fold_data()["test"]
    return [{"label": c, "grid": x[i].tolist()} for c in range(10) for i in torch.where(y == c)[0][:3]]


@app.get("/api/results")
def results():
    path = ROOT / "results/results.json"
    if not path.exists():
        raise HTTPException(503, "No results yet. Run: python experiments/run_all.py")
    return json.loads(path.read_text())


# ------------------------------------------------------------- live training
class TrainIn(BaseModel):
    distil: bool = True
    epochs: int = Field(20, ge=3, le=80)
    top_k: int = Field(1, ge=1, le=4)
    temperature: float = Field(4.0, ge=1, le=20)
    alpha: float = Field(0.7, ge=0, le=1)
    route: float = Field(0.5, ge=0, le=2)
    label_frac: float = Field(1.0, ge=0.05, le=1)


JOB = {"state": "idle"}
LOCK, STOP = threading.Lock(), threading.Event()


def run_job(req):
    try:
        cfg = TrainConfig(epochs=req.epochs, temperature=req.temperature, alpha=req.alpha,
                          route=req.route, label_frac=req.label_frac)
        m, info = fit(ModelConfig(**{**STUDENT.to_dict(), "top_k": req.top_k}), fold_data(), cfg,
                      pool(), req.distil,
                      on_epoch=JOB["history"].append, should_stop=STOP.is_set)
        JOB.update(test_acc=accuracy(m, *fold_data()["test"]), best_val=info["best_val"],
                   state="stopped" if STOP.is_set() else "done")
    except Exception as e:  # shown in the app instead of dying silently in a thread
        JOB.update(state="failed", error=getattr(e, "detail", None) or str(e))


@app.post("/api/train")
def train(req: TrainIn):
    with LOCK:
        if JOB["state"] == "running":
            raise HTTPException(409, "A student is already training. Stop it first.")
        JOB.clear()
        JOB.update(state="running", history=[], settings=req.model_dump())
        STOP.clear()
    threading.Thread(target=run_job, args=(req,), daemon=True).start()
    return JOB


@app.get("/api/train")
def train_status():
    return JOB


@app.post("/api/train/stop")
def train_stop():
    STOP.set()
    return JOB


@app.middleware("http")
async def always_check_for_updates(request, call_next):
    """Without this a browser may keep an old script after the project is edited."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    if (ROOT / f"checkpoints/teacher_fold{FOLD}.pt").exists():
        threading.Thread(target=pool, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
