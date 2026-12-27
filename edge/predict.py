"""Check one leaf photo on the board and save a picture that shows where the model looked.

    python3 predict.py photo.jpg
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent


def prepare(image, size):
    """Middle square of the photo as 1,3,size,size numbers from 0 to 1."""
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    square = image.crop((left, top, left + side, top + side))
    small = np.asarray(square.resize((size, size), Image.Resampling.BOX), np.float32) / 255
    return square, small.transpose(2, 0, 1)[None]


def main(path):
    info = json.loads((HERE / "info.json").read_text())
    model = ort.InferenceSession(str(HERE / "leaf.onnx"), providers=["CPUExecutionProvider"])
    square, x = prepare(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), info["size"])
    start = time.perf_counter()
    logits, _, attention, gates = model.run(None, {"photo": x})
    ms = 1000 * (time.perf_counter() - start)
    p = np.exp(logits[0] - logits[0].max())
    p /= p.sum()
    order = p.argsort()[::-1]
    if p[order[0]] < info["sure_min"]:
        print("Not sure. Closest:", ", ".join(f"{info['classes'][i]} {100 * p[i]:.0f}%" for i in order[:2]))
    else:
        print(f"{info['classes'][order[0]]}, {100 * p[order[0]]:.0f}% confident")
    used = np.bincount(gates[0].argmax(-1).ravel(), minlength=info["experts"])
    print("Patches handled by expert A to D:", *used, f"| {ms:.1f} ms")
    heat = attention[0].reshape(info["grid"], info["grid"])
    heat = heat - heat.min()
    heat = Image.fromarray((255 * (heat / max(np.percentile(heat, 95), 1e-9)).clip(0, 1)).astype(np.uint8)).resize(square.size, Image.Resampling.BICUBIC)
    out = Path(path).with_name(Path(path).stem + "-attention.jpg")
    Image.composite(square, Image.blend(square, Image.new("RGB", square.size, (0, 18, 10)), 0.85), heat).save(out, quality=92)
    print("Attention picture saved to", out)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 predict.py photo.jpg")
    main(sys.argv[1])
