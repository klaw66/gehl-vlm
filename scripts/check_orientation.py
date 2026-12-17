"""Flag upside-down images (some Mapillary images in OSV-5M are stored rotated 180°).

CLIP zero-shot compares each image with its own 180° rotation: an image is flagged when
CLIP finds the rotated copy more "upright street photo"-like than the original by a margin.
  python scripts/check_orientation.py --dataset osv  -> results/orientation_<dataset>.csv
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/workspace/data"))
RES = Path(os.environ.get("GEHL_RESULTS", ROOT / "results"))
CLIP_ID = "openai/clip-vit-large-patch14"
TEXTS = ["an upright street-level photo with the sky at the top", "an upside-down photo with the sky at the bottom"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="osv")
    a = ap.parse_args()
    man = pd.read_csv(RES / "manifests" / f"{a.dataset}.csv")
    model = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to("cuda").eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID)
    out = []
    with torch.inference_mode():
        t = proc(text=TEXTS, return_tensors="pt", padding=True).to("cuda")
        tf = model.get_text_features(**t)
        tf = tf / tf.norm(dim=-1, keepdim=True)
        for i in range(0, len(man), 64):
            ch = man.iloc[i:i + 64]
            ims = [Image.open(DATA_ROOT / p).convert("RGB") for p in ch["path"]]
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to("cuda").half()
            f = model.get_image_features(pixel_values=x)
            f = f / f.norm(dim=-1, keepdim=True)
            p_up = (100 * f @ tf.T).softmax(-1)[:, 1].float().cpu().tolist()
            out += list(zip(ch["image_id"], p_up))
    df = pd.DataFrame(out, columns=["image_id", "p_upside_down"])
    df["upside_down"] = df["p_upside_down"] > 0.5
    df.to_csv(RES / f"orientation_{a.dataset}.csv", index=False)
    print(f"{a.dataset}: flagged upside-down {df.upside_down.sum()} / {len(df)}")
