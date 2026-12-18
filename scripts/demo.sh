#!/usr/bin/env bash
# The demo from DEMO.md in one go (20 OSV images). Results go to demo_results/.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/demo_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run_detect.py --dataset osv --limit 20
python scripts/run_vlm.py --condition rubric --dataset osv --limit 20
python scripts/show_grades.py
python scripts/run_vlm.py --condition norubric --dataset osv --limit 20
python scripts/analyze.py | sed -n '/## Q1/,$p'
python scripts/make_examples.py --dataset osv
