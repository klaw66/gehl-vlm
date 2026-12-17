"""Count pedestrians (COCO 'person') with RT-DETR, independent of the VLM.

  python scripts/run_detect.py --dataset osv
Output: results/detect/<dataset>.csv
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gehl.detect import DETECTOR_ID, count_people, load_detector  # noqa: E402
from gehl.vlm import count_params  # noqa: E402

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/workspace/data"))
RES = Path(os.environ.get("GEHL_RESULTS", ROOT / "results"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="osv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    man = pd.read_csv(RES / "manifests" / f"{a.dataset}.csv")
    if a.limit:
        man = man.head(a.limit)
    model, proc, pid = load_detector(device=a.device)
    print(f"{DETECTOR_ID}: {count_params(model):,} parameters")
    t0, counts = time.time(), []
    for i in range(0, len(man), a.batch):
        paths = [str(DATA_ROOT / p) for p in man["path"].iloc[i:i + a.batch]]
        counts += count_people(model, proc, pid, paths, a.threshold)
        print(f"  {len(counts)}/{len(man)}  {len(counts) / (time.time() - t0):.1f} img/s", flush=True)
    out = pd.DataFrame({"image_id": man["image_id"], "n_people": counts})
    out_path = RES / "detect" / f"{a.dataset}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path}: mean people/image = {out['n_people'].mean():.2f}, "
          f"share with >=1 person = {(out['n_people'] > 0).mean():.2%}")
