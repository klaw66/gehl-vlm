"""Grade facades with a VLM.

  python scripts/run_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --condition rubric --dataset osv
Output: results/vlm/<dataset>__<model>__<condition>.csv (resumable; raw output kept).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gehl.vlm import build_messages, count_params, generate_batch, load_vlm, parse_output  # noqa: E402

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/workspace/data"))
RES = Path(os.environ.get("GEHL_RESULTS", ROOT / "results"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--condition", default="rubric", choices=["norubric", "rubric", "fewshot"])
    ap.add_argument("--dataset", default="osv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fewshot-file", default=str(ROOT / "fewshot" / "examples.json"))
    a = ap.parse_args()

    man = pd.read_csv(RES / "manifests" / f"{a.dataset}.csv")
    if a.limit:
        man = man.head(a.limit)
    tag = a.model.split("/")[-1]
    out_path = RES / "vlm" / f"{a.dataset}__{tag}__{a.condition}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out_path)["image_id"]) if out_path.exists() else set()
    todo = man[~man["image_id"].isin(done)]
    print(f"[{a.dataset} | {tag} | {a.condition}] {len(man)} images, {len(done)} done, {len(todo)} to go")

    model, proc = load_vlm(a.model, device=a.device)
    n_params = count_params(model)
    line = f"{a.model}: {n_params:,} parameters ({n_params / 1e9:.2f}B)"
    print(line)
    with open(RES / "param_counts.txt", "a") as f:
        f.write(line + "\n")

    fewshot = None
    if a.condition == "fewshot":
        fewshot = json.load(open(a.fewshot_file))
        for ex in fewshot:
            ex["path"] = str(DATA_ROOT / ex["path"])

    t0, n_done = time.time(), 0
    for i in range(0, len(todo), a.batch):
        chunk = todo.iloc[i:i + a.batch]
        msgs = [build_messages(str(DATA_ROOT / p), a.condition, fewshot) for p in chunk["path"]]
        raws = generate_batch(model, proc, msgs)
        recs = []
        for iid, raw in zip(chunk["image_id"], raws):
            r = parse_output(raw)
            r.update(image_id=iid, model=tag, condition=a.condition, raw=raw)
            recs.append(r)
        pd.DataFrame(recs).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
        n_done += len(chunk)
        el = time.time() - t0
        print(f"  {len(done) + n_done}/{len(man)}  {n_done / el:.2f} img/s  "
              f"last: {recs[-1]['grade']} fv={recs[-1]['facade_visible']} ok={recs[-1]['parse_ok']}", flush=True)

    df = pd.read_csv(out_path)
    print(f"done: {len(df)} rows, parse failures: {(~df['parse_ok']).sum()}, "
          f"facade_visible: {(df['facade_visible'] == True).sum()}")  # noqa: E712


if __name__ == "__main__":
    main()
