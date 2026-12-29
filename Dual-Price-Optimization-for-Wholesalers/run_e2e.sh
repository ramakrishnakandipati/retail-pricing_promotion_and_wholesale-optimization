#!/usr/bin/env bash
# End-to-end: data -> training -> optimisation -> evaluation -> plots -> tests -> API/UI screenshots.
# Linux / WSL2. Uses the NVIDIA GPU when available and falls back to CPU otherwise.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

VENV="${DUALPRICE_VENV:-$HOME/.venvs/dualprice}"
export PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$PWD" PYTHONWARNINGS="ignore::FutureWarning,ignore::UserWarning"
# optional user-space copies of system libraries for headless Chromium (no sudo needed)
libs="$HOME/.local/graphcar-libs/usr/lib/x86_64-linux-gnu"
if [ -d "$libs" ]; then export LD_LIBRARY_PATH="$libs:${LD_LIBRARY_PATH:-}"; fi

step() { printf '\n=== [%s] %s ===\n' "$1" "$2"; }

step 0 "environment"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
# shellcheck disable=SC1091
source "$VENV/bin/activate"
uv pip install -q --index-strategy unsafe-best-match -r requirements.txt
python -m playwright install chromium >/dev/null

rm -rf outputs          # every artifact is regenerated
mkdir -p outputs/{data,models,plots,feature_visualizations,screenshots,metrics,logs}
run() { "$@" 2>&1 | tee -a outputs/logs/e2e_run.log; }

run python -c "import sys; from src.utils.gpu_utils import telemetry; print(sys.version); print(telemetry())"

step 1 "synthetic data";   run python -m src.data.synthetic_generator
step 2 "demand models";    run python -m src.models.demand_model
step 3 "pass-through ECM"; run python -m src.models.passthrough_ecm
step 4 "optimise and backtest"; run python -m src.evaluation.backtester
step 5 "visualisations";   run python -m src.evaluation.visualizer
                           run python -m src.evaluation.flow
                           run python -m src.evaluation.model_comparison
step 6 "pytest";           run python -m pytest -q tests -p no:cacheprovider
step 7 "screenshots (starts and stops API and UI)"; run python tests/capture_screenshots.py
step 8 "README results";   run python scripts/build_readme_results.py

step 9 "artifacts"
for folder in models plots feature_visualizations screenshots metrics logs; do
  count=$(find "outputs/$folder" -type f -size +0 | wc -l)
  echo "outputs/$folder: $count files" | tee -a outputs/logs/e2e_run.log
  [ "$count" -gt 0 ] || { echo "outputs/$folder is empty"; exit 1; }
done
echo "done" | tee -a outputs/logs/e2e_run.log
