"""Print the VLM's grades next to the pedestrian counts, one row per image.

  python scripts/show_grades.py --condition rubric
"""
import argparse
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("GEHL_RESULTS", ROOT / "results"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="osv")
    ap.add_argument("--model", default="Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--condition", default="rubric")
    ap.add_argument("--rows", type=int, default=10)
    a = ap.parse_args()
    v = pd.read_csv(RES / "vlm" / f"{a.dataset}__{a.model}__{a.condition}.csv")
    det = RES / "detect" / f"{a.dataset}.csv"
    if det.exists():
        v = v.merge(pd.read_csv(det), on="image_id", how="left")
    cols = [c for c in ["image_id", "facade_visible", "grade", "n_people", "reason"] if c in v.columns]
    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    print(v[cols].head(a.rows).to_string(index=False))
    print(f"\n{len(v)} images · parse failures {int((~v['parse_ok']).sum())} · "
          f"grades {v['grade'].value_counts().reindex(list('ABCDE'), fill_value=0).to_dict()}")
