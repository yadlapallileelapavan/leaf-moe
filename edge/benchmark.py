"""Speed, memory and accuracy on a small board (Raspberry Pi, Jetson Nano) or any computer.

Copy the whole `edge` folder to the board, then:

    python3 -m pip install -r requirements.txt
    python3 benchmark.py

It writes result-<name of the device>.json. Send that file back for the report.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROUNDS, REPEAT = 20, 10          # 200 timed photos per model, in turns


def device():
    for p in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        if os.path.exists(p):
            return Path(p).read_text().strip("\x00\n ")
    return f"{platform.system()} {platform.machine()}, {platform.processor() or 'unknown processor'}"


def temperature():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def memory_mb():
    try:
        line = next(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmRSS"))
        return int(line.split()[1]) / 1024
    except OSError:
        return None


def session(path, threads):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def main():
    d = np.load(HERE / "photos.npz")
    photos, labels = d["photos"].astype(np.float32) / 255, d["labels"]
    out = {"device": device(), "python": platform.python_version(), "onnxruntime": ort.__version__, "cores": os.cpu_count(),
           "photos": len(labels), "start_temperature": temperature(), "models": []}
    print(out["device"])
    for threads in (1, min(4, os.cpu_count() or 1)):     # 4 is what the boards have; more threads only fight each other
        s = {n: session(HERE / f"{n}.onnx", threads) for n in ("student", "dense", "teacher")}
        times = {n: [] for n in s}
        for r in range(-3, ROUNDS):                       # the first rounds only warm up
            for n, m in s.items():
                for i in range(REPEAT):
                    x = photos[(r * REPEAT + i) % len(photos)][None]
                    t = time.perf_counter()
                    m.run(None, {"photo": x})
                    if r >= 0:
                        times[n].append(1000 * (time.perf_counter() - t))
        for n, m in s.items():
            row = {"model": n, "threads": threads, "median_ms": float(np.median(times[n])), "p95_ms": float(np.percentile(times[n], 95)),
                   "file_mb": (HERE / f"{n}.onnx").stat().st_size / 1e6}
            if threads == 1:
                guess = [int(m.run(None, {"photo": p[None]})[0].argmax()) for p in photos]
                row["accuracy"] = float((np.array(guess) == labels).mean())
            out["models"].append(row)
            print(f"{n:8s} {threads:2d} thread(s): median {row['median_ms']:7.2f} ms, 95% within {row['p95_ms']:7.2f} ms"
                  + (f", accuracy {100 * row['accuracy']:.1f}%" if "accuracy" in row else ""))
        if out["cores"] == 1:
            break
    out.update(end_temperature=temperature(), memory_mb=memory_mb())
    name = "".join(c if c.isalnum() else "-" for c in (sys.argv[1] if len(sys.argv) > 1 else platform.node() or "device"))
    (HERE / f"result-{name}.json").write_text(json.dumps(out, indent=1))
    print(f"written to result-{name}.json")


if __name__ == "__main__":
    main()
