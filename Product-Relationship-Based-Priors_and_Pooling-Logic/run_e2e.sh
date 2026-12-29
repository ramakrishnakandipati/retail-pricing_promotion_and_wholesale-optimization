#!/usr/bin/env bash
# One-command pipeline: setup -> data -> graph -> features -> train -> plots -> eval -> tests.
# Linux / WSL2 with an NVIDIA GPU. CPU only if CUDA_VISIBLE_DEVICES="" is set explicitly.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

VENV="${GRAPHCAR_VENV:-$HOME/.venvs/graphcar}"
export PATH="$HOME/.local/bin:$PATH" PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONWARNINGS="ignore::UserWarning" HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
# optional user-space copies of system libraries for headless Chromium (no sudo needed)
[ -d "$HOME/.local/graphcar-libs/usr/lib/x86_64-linux-gnu" ] &&
  export LD_LIBRARY_PATH="$HOME/.local/graphcar-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

step() { printf '\n=== [%s] %s ===\n' "$1" "$2"; }

step 0 "environment"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
# shellcheck disable=SC1091
source "$VENV/bin/activate"
uv pip install -q --index-strategy unsafe-best-match -r requirements.txt
python -m playwright install chromium >/dev/null

# the pipeline regenerates outputs/ from scratch
rm -rf outputs
mkdir -p outputs/logs

step 1 "GPU audit";                 python -m src.utils.gpu_utils
step 2 "synthetic data";            python -m src.data.synthetic_retail_gen
step 3 "similarity graph";          python -m src.graph.similarity_graph
step 4 "control function + EDA";    python -m src.models.endogeneity
                                    python -m src.visualization.feature_viz
step 5 "train models";              python -m src.models.taxonomy_baseline
                                    python -m src.models.graph_car_model
step 6 "model plots";               python -m src.visualization.model_plots
step 7 "evaluate";                  python -m src.evaluation.evaluator
step 7 "sanity scenario: elasticity follows the taxonomy"
for module in data.synthetic_retail_gen graph.similarity_graph models.endogeneity \
              models.taxonomy_baseline models.graph_car_model evaluation.evaluator; do
  GRAPHCAR_SCENARIO=taxonomy python -m "src.$module"
done
step 7 "end-to-end flows + README"; python -m src.flow --update-readme
step 8 "pytest";                    python -m pytest -q tests/test_pipeline.py -p no:cacheprovider

step 9 "API + UI + Playwright"
API_PORT=$(python -c "from src.utils.config import load_config as c; print(c()['serving']['api_port'])")
UI_PORT=$(python -c "from src.utils.config import load_config as c; print(c()['serving']['ui_port'])")
PIDS=()
cleanup() { for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT
python api/app.py > outputs/logs/api_server.log 2>&1 & PIDS+=($!)
streamlit run ui/streamlit_app.py --server.headless true --server.address 127.0.0.1 \
  --server.port "$UI_PORT" --browser.gatherUsageStats false > outputs/logs/ui_server.log 2>&1 & PIDS+=($!)
for url in "http://127.0.0.1:$API_PORT/health" "http://127.0.0.1:$UI_PORT"; do
  for _ in $(seq 1 90); do curl -fs "$url" >/dev/null && break; sleep 2; done
  curl -fs "$url" >/dev/null || { echo "server did not start: $url"; exit 1; }
done
python -m pytest -q tests/test_ui_playwright.py -p no:cacheprovider

printf '\nPipeline complete. Metrics: outputs/metrics/benchmark_summary.json\n'
