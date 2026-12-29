#!/usr/bin/env bash
# End-to-end pipeline: setup -> data -> graph -> training -> evaluation -> tests -> screenshots.
# Linux / WSL2. Uses the NVIDIA GPU when available and falls back to CPU otherwise.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

VENV="${CROSSPROMO_VENV:-$HOME/.venvs/crosspromo}"
export PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONWARNINGS="ignore::FutureWarning,ignore::UserWarning"
# optional user-space copies of system libraries for headless Chromium (no sudo needed)
for libs in "$HOME/.local/graphcar-libs/usr/lib/x86_64-linux-gnu"; do
  [ -d "$libs" ] && export LD_LIBRARY_PATH="$libs:${LD_LIBRARY_PATH:-}"
done

step() { printf '\n=== [%s] %s ===\n' "$1" "$2"; }

step 0 "environment"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
# shellcheck disable=SC1091
source "$VENV/bin/activate"
uv pip install -q --index-strategy unsafe-best-match -r requirements.txt
python -m playwright install chromium >/dev/null

rm -rf outputs          # every artifact is regenerated
mkdir -p outputs/logs

run() {                 # run a step and keep its console output in outputs/logs/run_e2e.log
  "$@" 2>&1 | tee -a outputs/logs/run_e2e.log
}

step 1 "GPU status";               run python -m src.utils
step 2 "synthetic data";           run python -m src.data_generator
step 3 "dual graph + VIF";         run python -m src.graph_builder
step 4 "train models";             run python -m src.models.bayesian_cross_promo
                                   run python -m src.models.baselines
step 5 "evaluate + visualise";     run python -m src.evaluate
                                   run python -m src.visualize
                                   run python -m src.flow --update-readme
                                   run python -m src.model_comparison --update-readme
step 6 "pytest";                   run python -m pytest -q tests/test_pipeline.py -p no:cacheprovider
step 7 "API + UI screenshots";     run python tests/capture_screenshots.py
step 8 "summary";                  run python -m src.summary
