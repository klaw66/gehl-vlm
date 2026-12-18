# Source this once before typing the demo commands:   source scripts/demo_env.sh
# Sets environment variables and prepares a separate demo_results/ folder,
# so the demo never touches the main results/.
export GEHL_RESULTS=demo_results
export HF_HOME=${HF_HOME:-/workspace/hf_cache}
export DATA_ROOT=${DATA_ROOT:-/workspace/data}
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONWARNINGS=ignore
export TRANSFORMERS_VERBOSITY=error
rm -rf demo_results && mkdir -p demo_results/manifests
cp results/manifests/osv.csv demo_results/manifests/
echo "demo ready: results go to demo_results/ (GPU $CUDA_VISIBLE_DEVICES)"
