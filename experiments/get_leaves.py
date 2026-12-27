"""Download the tomato part of PlantVillage, one image at a time.

    python experiments/get_leaves.py

Colour photos: at most 900 per class. Segmented photos (background removed): only for
the test split, to check whether the explanations look at the leaf.
Source: github.com/spMohanty/PlantVillage-Dataset, licence CC BY-SA 3.0.
"""
import json
import random
import socket
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/plantvillage"
API = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/"
RAW = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/"
LEAF_MAP = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf_grouping/leaf-map.json"
PER_CLASS = 900


# Some networks advertise IPv6 but drop it, and Python then waits on every address in turn.
_lookup = socket.getaddrinfo
socket.getaddrinfo = lambda *a, **k: [r for r in _lookup(*a, **k) if r[0] == socket.AF_INET] or _lookup(*a, **k)


def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            return urllib.request.urlopen(req, timeout=20).read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1 + 2 * i)


def fetch(job):
    url, path = job
    if path.exists() and path.stat().st_size > 0:
        return 0
    data = get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(data)
    part.replace(path)
    return len(data)


def download(jobs, what):
    done = size = 0
    with ThreadPoolExecutor(32) as ex:
        for b in ex.map(fetch, jobs):
            done, size = done + 1, size + b
            if done % 1000 == 0:
                print(f"{what}: {done}/{len(jobs)}, {size / 1e6:.0f} MB new", flush=True)
    print(f"{what}: {len(jobs)} files, {size / 1e6:.0f} MB new", flush=True)


def color():
    listing = OUT / "listing.json"
    if not listing.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        folders = {d["name"]: d["sha"] for d in json.loads(get(API + "contents/raw/color")) if "Tomato" in d["name"]}
        with ThreadPoolExecutor(5) as ex:
            trees = list(ex.map(lambda s: json.loads(get(API + "git/trees/" + s))["tree"], folders.values()))
        listing.write_text(json.dumps({k: sorted(e["path"] for e in t) for k, t in zip(folders, trees)}))
    if not (OUT / "leaf-map.json").exists():
        (OUT / "leaf-map.json").write_bytes(get(LEAF_MAP))
    jobs = []
    for name, files in json.loads(listing.read_text()).items():
        pick = random.Random(58).sample(files, min(PER_CLASS, len(files)))
        jobs += [(RAW + "color/" + urllib.parse.quote(f"{name}/{f}"), OUT / "color" / name / f) for f in sorted(pick)]
    random.Random(0).shuffle(jobs)
    download(jobs, "colour")


def segmented():
    names = json.loads((ROOT / "data/split.json").read_text())["test"]
    jobs = []
    for n in names:
        s = n.rsplit(".", 1)[0] + "_final_masked.jpg"
        jobs.append((RAW + "segmented/" + urllib.parse.quote(s), OUT / "segmented" / s))
    download(jobs, "segmented")


if __name__ == "__main__":
    segmented() if "--segmented" in sys.argv else color()
