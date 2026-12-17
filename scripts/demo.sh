#!/usr/bin/env bash
# End-to-end demo on 20 images: pedestrian detection -> VLM grading -> analysis.
# Writes into a separate folder (demo_results/) so the main results are untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
export GEHL_RESULTS=${GEHL_RESULTS:-demo_results}
export HF_HOME=${HF_HOME:-/workspace/hf_cache}
DATASET=${DATASET:-osv}
MODEL=${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
N=${N:-20}

rm -rf "$GEHL_RESULTS"; mkdir -p "$GEHL_RESULTS/manifests"
cp "results/manifests/$DATASET.csv" "$GEHL_RESULTS/manifests/"

echo "=== 1/4 Environment"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"

echo "=== 2/4 Pedestrian detection (RT-DETR) on $N images"
python scripts/run_detect.py --dataset "$DATASET" --limit "$N" --batch 10

echo "=== 3/4 Facade grading with $MODEL (rubric prompt) on $N images"
python scripts/run_vlm.py --model "$MODEL" --condition rubric --dataset "$DATASET" --limit "$N" --batch 10
python - <<'EOF'
import os, glob, pandas as pd
f = glob.glob(os.path.join(os.environ["GEHL_RESULTS"], "vlm", "*.csv"))[0]
d = pd.read_csv(f)
pd.set_option("display.width", 200, "display.max_colwidth", 70)
print(d[["image_id", "facade_visible", "grade", "transparency", "blank_wall", "reason"]].head(8).to_string(index=False))
EOF

echo "=== 4/4 Analysis (Spearman: grade vs pedestrian count)"
python scripts/analyze.py
