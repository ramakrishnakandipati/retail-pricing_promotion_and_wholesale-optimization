#!/usr/bin/env bash
# End-to-end: data -> training -> evaluation -> plots -> docs -> API/UI -> tests -> screenshots.
# Linux / WSL2. Uses the NVIDIA GPU when available and falls back to CPU otherwise.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

VENV="${OFFER_VENV:-$HOME/.venvs/offerredemption}"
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

SERVERS=()
cleanup() {             # stop only the servers started here
  for pid in "${SERVERS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

step 1 "device";          run python -c "from src.utils.device import telemetry; print(telemetry())"
step 2 "synthetic data";  run python -m src.data.synthetic_generator
step 3 "train models";    run python -m src.models.baseline_estimator
                          run python -m src.models.hurdle_bunching_net
                          run python -m src.models.nested_logit_bundle
step 4 "evaluate";        run python -m src.evaluation.metrics
                          run python -m src.evaluation.visualizer
                          run python -m src.flow
                          run python -m src.model_comparison
                          run python scripts/build_docs.py

step 5 "start API and UI"
read -r API_PORT UI_PORT < <(python -c "from src.utils import load_config as c; s=c()['serving']; print(s['api_port'], s['ui_port'])")
for port in "$API_PORT" "$UI_PORT"; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "port $port is already in use; stop that service or change config/config.yaml"; exit 1
  fi
done
python -m src.api.app > outputs/logs/api_server.log 2>&1 &
SERVERS+=("$!")
python -m streamlit run src/ui/streamlit_app.py --server.port "$UI_PORT" --server.headless true \
  --browser.gatherUsageStats false > outputs/logs/ui_server.log 2>&1 &
SERVERS+=("$!")

step 6 "pytest";          run python -m pytest -q tests -p no:cacheprovider
step 7 "screenshots";     run python scripts/capture_screenshots.py

step 8 "artifacts"
for folder in models plots feature_visualizations metrics logs screenshots; do
  count=$(find "outputs/$folder" -type f -size +0 | wc -l)
  echo "outputs/$folder: $count files" | tee -a outputs/logs/e2e_run.log
  [ "$count" -gt 0 ] || { echo "outputs/$folder is empty"; exit 1; }
done
echo "done"
