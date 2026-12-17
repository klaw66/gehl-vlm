"""Build image manifests for the datasets used in this project.

Images live under $DATA_ROOT (default /workspace/data); manifests are written to
results/manifests/<dataset>.csv with paths relative to $DATA_ROOT.

  python scripts/prepare_data.py osv --clip-top 1200 --n 1200   (after scripts/screen_osv.py)
  python scripts/prepare_data.py pp  --n 1200 --seed 0
  python scripts/prepare_data.py upb
"""
import argparse
import io
import os
import random
import re
import zipfile
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/workspace/data"))
OUT = Path(os.environ.get("GEHL_RESULTS", Path(__file__).resolve().parents[1] / "results")) / "manifests"
HF = "https://huggingface.co/datasets"


def prep_osv(n, seed, land_cover, clip_top=None, shards=("00", "04")):
    """OSV-5M (Mapillary street-level images) from test shards images/test/{00,04}.zip."""
    root = DATA_ROOT / "osv"
    meta = pd.read_csv(root / "test.csv", dtype={"id": str})
    zfs = {sh: zipfile.ZipFile(root / f"images/test/{sh}.zip") for sh in shards}
    names = {Path(x).stem: (sh, x) for sh, zf in zfs.items() for x in zf.namelist() if x.lower().endswith(".jpg")}
    meta = meta[meta["id"].isin(names)].copy()
    print(f"OSV test shards {shards}: {len(names)} images, {len(meta)} with metadata")
    clip_path = OUT.parent / "osv_clip_scores.csv"
    if clip_top and clip_path.exists():  # keep the CLIP top-k "street with buildings" images
        clip = pd.read_csv(clip_path, dtype={"id": str, "shard": str})[["id", "clip_street_with_buildings"]]
        meta = meta.merge(clip, on="id").nlargest(clip_top, "clip_street_with_buildings")
        print(f"  after CLIP screen (top {clip_top}): {len(meta)}, min score "
              f"{meta['clip_street_with_buildings'].min():.3f}")
    if land_cover is not None:
        meta = meta[meta["land_cover"].isin(land_cover)]
        print(f"  after land_cover filter {land_cover}: {len(meta)}")
    meta = meta.sample(n=min(n, len(meta)), random_state=seed)
    out_dir = root / "images_sel"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for _, r in meta.iterrows():
        dst = out_dir / f"{r['id']}.jpg"
        if not dst.exists():
            sh, member = names[r["id"]]
            dst.write_bytes(zfs[sh].read(member))
        rows.append(dict(image_id=f"osv_{r['id']}", path=str(dst.relative_to(DATA_ROOT)),
                         country=r["country"], city=r["city"], lat=r["latitude"], lon=r["longitude"],
                         land_cover=r["land_cover"], clip=r.get("clip_street_with_buildings")))
    return pd.DataFrame(rows)


def prep_pp(n, seed):
    """Place Pulse 2.0 images (Google Street View, 400x300) with their per-image
    'beautiful' score, taken from the moritzef/placepulse_controlnet upload.
    Only the needed row groups are fetched with HTTP range requests."""
    import fsspec
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    out_dir = DATA_ROOT / "pp" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_shard = [], -(-n // 7)
    for s in range(7):
        url = f"{HF}/moritzef/placepulse_controlnet/resolve/main/data/train-0000{s}-of-00007.parquet"
        pf = pq.ParquetFile(fsspec.open(url, block_size=2**20).open())
        groups = rng.sample(range(pf.metadata.num_row_groups), k=max(1, per_shard // 100 + 1))
        got = 0
        for g in groups:
            t = pf.read_row_group(g, columns=["image", "prompt"]).to_pylist()
            for r in t:
                if got >= per_shard:
                    break
                m = re.search(r"assigned a (\w+)-score of ([\d.]+)", r["prompt"])
                pid = Path(r["image"]["path"]).stem
                dst = out_dir / f"{pid}.jpg"
                if not dst.exists():
                    dst.write_bytes(r["image"]["bytes"])
                rows.append(dict(image_id=f"pp_{pid}", path=str(dst.relative_to(DATA_ROOT)),
                                 pp_attribute=m.group(1), pp_score=float(m.group(2))))
                got += 1
        print(f"  shard {s}: {got} images")
    df = pd.DataFrame(rows).drop_duplicates("image_id")
    return df.head(n)


def prep_upb():
    """UPB-MTL100 (Montreal): the 50 real photographs (panels p6-p10) + human consensus labels."""
    root = DATA_ROOT / "upb"
    meta = pd.read_csv(root / "data/metadata.csv")
    meta = meta[meta["source_type"] == "real"]
    cons = pd.read_csv(root / "data/annotations/consensus_per_image_fr.csv")
    hp = [c for c in cons.columns if c.startswith("Présence Humaine")][0]
    be = [c for c in cons.columns if c.startswith("Environnement Bâti")][0]
    cons = cons[["image_id", hp, be]].rename(columns={hp: "human_presence_fr", be: "built_env_fr"})
    df = meta.merge(cons, on="image_id", how="left")
    df["path"] = "upb/" + df["image_path"]
    df["image_id"] = "upb_" + df["image_id"]
    return df[["image_id", "path", "human_presence_fr", "built_env_fr"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["osv", "pp", "upb"])
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--land-cover", type=float, nargs="*", default=None)
    ap.add_argument("--clip-top", type=int, default=None, help="OSV: keep CLIP top-k before sampling")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = {"osv": lambda: prep_osv(a.n, a.seed, a.land_cover, a.clip_top),
          "pp": lambda: prep_pp(a.n, a.seed),
          "upb": prep_upb}[a.dataset]()
    df.to_csv(OUT / f"{a.dataset}.csv", index=False)
    print(f"wrote {len(df)} rows -> {OUT / f'{a.dataset}.csv'}")
