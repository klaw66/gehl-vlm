"""Zero-shot CLIP screening of an OSV-5M shard for street scenes with buildings.

OSV-5M is sampled for global geolocation, so most images are rural roads. Grading every
image with a 7B VLM would waste GPU hours, so we first keep images that CLIP finds most
similar to "a street with buildings". The prompts are deliberately neutral about facade
quality (no 'shops', 'busy', 'glass') so the screen does not pre-select active facades.

  python scripts/screen_osv.py --shards 00 04  -> results/osv_clip_scores.csv
"""
import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/workspace/data"))
ROOT = Path(__file__).resolve().parents[1]
CLIP_ID = "openai/clip-vit-large-patch14"
POS = ["a street-level photo of a street with buildings along the sidewalk",
       "a street-level photo of a town or city street lined with building facades"]
NEG = ["a photo of a rural road through fields or forest", "a photo of a highway",
       "a photo of countryside or mountains", "a photo of a dirt track", "a blurry photo through a car windshield"]

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", default=["00", "04"])
    a = ap.parse_args()
    zfs = {sh: zipfile.ZipFile(DATA_ROOT / f"osv/images/test/{sh}.zip") for sh in a.shards}
    names = [(sh, x) for sh, zf in zfs.items() for x in zf.namelist() if x.lower().endswith(".jpg")]
    model = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to("cuda").eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID)
    print(f"{CLIP_ID}: {sum(p.numel() for p in model.parameters()):,} parameters; {len(names)} images")
    with torch.inference_mode():
        t = proc(text=POS + NEG, return_tensors="pt", padding=True).to("cuda")
        tf = model.get_text_features(**t)
        tf = tf / tf.norm(dim=-1, keepdim=True)
        rows = []
        for i in range(0, len(names), 128):
            chunk = names[i:i + 128]
            ims = [Image.open(io.BytesIO(zfs[sh].read(n))).convert("RGB") for sh, n in chunk]
            x = proc(images=ims, return_tensors="pt").to("cuda")
            f = model.get_image_features(pixel_values=x["pixel_values"].half())
            f = f / f.norm(dim=-1, keepdim=True)
            p = (100 * f @ tf.T).softmax(-1)
            s = p[:, :len(POS)].sum(-1).float().cpu().tolist()
            rows += [(Path(n).stem, sh, v) for (sh, n), v in zip(chunk, s)]
            if i % 6400 == 0:
                print(f"  {len(rows)}/{len(names)}", flush=True)
    df = pd.DataFrame(rows, columns=["id", "shard", "clip_street_with_buildings"])
    df.to_csv(ROOT / "results/osv_clip_scores.csv", index=False)
    print(df["clip_street_with_buildings"].describe())
    print("share > 0.5:", (df["clip_street_with_buildings"] > 0.5).mean())
