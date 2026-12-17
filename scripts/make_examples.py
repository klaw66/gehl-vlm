"""Figure: one example image per VLM grade with the model's reason and pedestrian count.

  python scripts/make_examples.py --dataset osv --model Qwen2.5-VL-7B-Instruct --condition rubric
Images are drawn at random (seed 0) among images with that grade; nothing is hand-picked.
"""
import argparse
import os
import sys
import textwrap
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gehl.vlm import GRADES  # noqa: E402

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/workspace/data"))
RES = Path(os.environ.get("GEHL_RESULTS", ROOT / "results"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="osv")
    ap.add_argument("--model", default="Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--condition", default="rubric")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    v = pd.read_csv(RES / "vlm" / f"{a.dataset}__{a.model}__{a.condition}.csv")
    man = pd.read_csv(RES / "manifests" / f"{a.dataset}.csv")
    det = pd.read_csv(RES / "detect" / f"{a.dataset}.csv")
    d = v.merge(man, on="image_id").merge(det, on="image_id")
    picks = []
    for g in GRADES:
        s = d[(d.grade == g) & (d.facade_visible == True)]  # noqa: E712
        if len(s):
            picks.append(s.sample(1, random_state=a.seed).iloc[0])
    nf = d[d.facade_visible == False]  # noqa: E712
    if len(nf):
        picks.append(nf.sample(1, random_state=a.seed).iloc[0])
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    axes = axes.ravel()
    for ax in axes[len(picks):]:
        ax.axis("off")
    for ax, r in zip(axes, picks):
        ax.imshow(Image.open(DATA_ROOT / r["path"]).convert("RGB"))
        ax.axis("off")
        head = f"grade {r['grade']}" if r["facade_visible"] else "facade_visible = false"
        ax.set_title(f"{head} · people={r['n_people']}", fontsize=11, color="#191919")
        ax.text(0, -0.03, "\n".join(textwrap.wrap(str(r["reason"]), 60)[:3]), transform=ax.transAxes,
                va="top", fontsize=9, color="#666666")
    fig.tight_layout()
    out = RES / "figures" / f"examples_{a.dataset}_{a.model}_{a.condition}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)
