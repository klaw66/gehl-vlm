# Is Jan Gehl Right? Testing an urban design theory with vision-language models

Jan Gehl argues that active ground-floor facades (small units, many doors, transparency)
keep more people on the street. In Gehl, Kaefer & Reigstad (2006), Copenhagen, "the number of
stops and other activities is seven times greater in front of active rather than passive facades".

This project asks two questions at scale with off-the-shelf foundation models (no fine-tuning):

- **Q1. Consistency** – can a VLM assign Gehl's facade grades (A–E) consistently?
  (agreement between two VLMs; effect of the prompt condition)
- **Q2. Association** – do streets graded higher show more street activity, measured
  *independently* of the VLM (pedestrian count from an object detector; human perception labels)?

This is not a rigorous test of the theory; it is a large-scale check using VLMs.
The whole pipeline (prompting, inference, parsing, detection, analysis) is written from scratch for this project.

## Models

| Role | Model | Parameters (printed by the code) |
|---|---|---|
| Facade grader (VLM) | `Qwen/Qwen2.5-VL-3B-Instruct` | see `results/param_counts.txt` |
| Facade grader (VLM) | `Qwen/Qwen2.5-VL-7B-Instruct` | see `results/param_counts.txt` |
| Pedestrian counter | `PekingU/rtdetr_r101vd_coco_o365` (RT-DETR, COCO "person", score ≥ 0.5) | 76.6M |
| Screening of OSV images | `openai/clip-vit-large-patch14` (zero-shot) | 427.6M |

## Datasets

| Dataset | What is used | Outcome available |
|---|---|---|
| **OSV-5M** (Mapillary, CC-BY-SA-4.0) | test shards `00.zip` + `04.zip`, CLIP-screened to street scenes with buildings | pedestrian count |
| **Place Pulse 2.0** (Google Street View, 400×300) via `moritzef/placepulse_controlnet` | random sample of 1,200 images | pedestrian count, human *beautiful* score |
| **UPB-MTL100** (`rsdmu/urban-perception-benchmark`, CC-BY-NC-4.0) | the 50 real Montreal photos (p6–p10) | pedestrian count, human *Human Presence* label |

## Prompt conditions

- `norubric` (condition 1): zero-shot, "rate how active the ground-floor facades are, A–E".
- `rubric` (condition 2): zero-shot **with definitions** – Gehl's A–E criteria
  (Gehl et al. 2006, Fig. 17) are written into the prompt. Not few-shot.
- `fewshot` (condition 3): rubric + 5 example images with their JSON answers (`fewshot/examples.json`;
  Place Pulse images not in the evaluation sample, chosen by the author as obvious cases). Run with 7B only.

Every condition returns one JSON object: `facade_visible`, `grade`, `transparency`, `blank_wall`, `reason`.
Parse failures are counted and reported (`results/summary.md`), never dropped silently.

## Setup

```bash
pip install -r requirements.txt
export HF_HOME=/workspace/hf_cache          # large cache, outside the repo
export DATA_ROOT=/workspace/data            # images, outside the repo
export HF_HUB_ENABLE_HF_TRANSFER=1
# Optional: export HF_TOKEN=...  (read from the environment; never commit tokens)
```

Download data:

```bash
huggingface-cli download rsdmu/urban-perception-benchmark --repo-type dataset --local-dir $DATA_ROOT/upb
huggingface-cli download osv5m/osv5m test.csv images/test/00.zip images/test/04.zip --repo-type dataset --local-dir $DATA_ROOT/osv
```

## Run

```bash
# 1. manifests
python scripts/prepare_data.py upb
python scripts/prepare_data.py pp --n 1200            # streams only the needed parquet row groups
python scripts/screen_osv.py --shards 00 04            # CLIP screen (GPU)
python scripts/prepare_data.py osv --clip-top 1200 --n 1200

# 2. pedestrian counts (independent outcome)
python scripts/run_detect.py --dataset osv             # also: pp, upb

# 3. VLM grading: {3B, 7B} x {norubric, rubric} x {osv, pp, upb}
python scripts/run_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --condition rubric --dataset osv --batch 16

# 3b. data-quality check: flag upside-down OSV images (CLIP), used as a robustness check
python scripts/check_orientation.py --dataset osv

# 4. analysis -> results/summary.md, results/summary.json, results/figures/
python scripts/analyze.py
python scripts/make_examples.py --dataset osv      # one random image per grade
python scripts/make_slides.py                      # slides/gehl_vlm_slides.pptx from summary.json
```

## What was run

3B and 7B × {no rubric, rubric} on all three datasets (1,200 + 1,200 + 50 images),
7B × few-shot on all three. 0 JSON parse failures in every run. All numbers are in
`results/summary.md`; raw model text is kept in the `raw` column of `results/vlm/*.csv`.

Quick end-to-end demo on 20 images (~40 s on one RTX 3090 once models are cached):

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 bash scripts/demo.sh
```

(env vars `DATASET`, `MODEL`, `N` override the defaults; output goes to `demo_results/`.)

## Layout

```
gehl/prompts.py      prompt conditions (rubric text from Gehl et al. 2006)
gehl/vlm.py          Qwen2.5-VL loading, batched generation, JSON parsing, parameter count
gehl/detect.py       RT-DETR pedestrian counting
scripts/             data prep, screening, inference, analysis, figures, slides, demo
fewshot/examples.json   few-shot examples (image ids + JSON answers)
slides/              generated deck
results/             manifests, raw VLM outputs (incl. raw text), detections, summary, figures
```
