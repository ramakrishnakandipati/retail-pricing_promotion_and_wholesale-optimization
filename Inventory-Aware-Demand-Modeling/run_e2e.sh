#!/usr/bin/env bash
# End to end: install -> train and evaluate -> API and UI -> tests -> screenshots -> README.
# Works in Git Bash on Windows and on Linux. Uses the NVIDIA GPU when present, else the CPU.
#   IAP_SKIP_INSTALL=1 bash run_e2e.sh         reuse an existing .venv without reinstalling
#   IAP_PYTHON=/path/to/python bash run_e2e.sh  base interpreter for a new .venv; pick one that
#                                               already has CUDA PyTorch to skip that download
set -euo pipefail
cd "$(dirname "$0")"

step() { printf '\n=== [%s] %s ===\n' "$1" "$2"; }
PIDS=()
cleanup() {
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

step 1 "environment"
if [ ! -d .venv ]; then
  BASE_PY="${IAP_PYTHON:-$(command -v python || command -v python3)}"
  "$BASE_PY" -c "import sys; sys.exit(not (sys.version_info >= (3, 10)))" || {
    echo "Python 3.10+ is required; $BASE_PY is older. Set IAP_PYTHON to a newer interpreter."; exit 1; }
  "$BASE_PY" -m venv --system-site-packages .venv
fi
if [ -x .venv/Scripts/python.exe ]; then PY="$PWD/.venv/Scripts/python.exe"; else PY="$PWD/.venv/bin/python"; fi
export PYTHONPATH="$PWD" PYTHONUTF8=1 PYTHONWARNINGS="ignore::FutureWarning" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
if [ -z "${IAP_SKIP_INSTALL:-}" ]; then
  "$PY" -m pip install -q --disable-pip-version-check -r requirements.txt
  "$PY" -m playwright install chromium
fi

mkdir -p outputs/{data,models,plots,feature_visualizations,screenshots,metrics,logs}
find outputs -type f ! -name .gitkeep -delete   # every artifact is regenerated

read -r API_PORT UI_PORT < <("$PY" -c "from src.utils.device import load_config as c; x=c(); print(x['api']['port'], x['ui']['port'])" | tr -d '\r')
for port in "$API_PORT" "$UI_PORT"; do
  "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1',$port))==0)" \
    || { echo "port $port is already in use; stop that process or change configs/config.yaml"; exit 1; }
done

step 2 "train and evaluate"
"$PY" -m src.pipeline.train_and_evaluate
"$PY" -m src.pipeline.flow
"$PY" presentation/collect_metrics.py       # every model at every stage

step 3 "start API (:$API_PORT) and UI (:$UI_PORT)"
"$PY" -m api.app > outputs/logs/api_console.log 2>&1 &
PIDS+=($!)
"$PY" -m streamlit run ui/streamlit_app.py --server.headless true --server.address 127.0.0.1 \
  --server.port "$UI_PORT" --browser.gatherUsageStats false > outputs/logs/ui_console.log 2>&1 &
PIDS+=($!)
wait_for() {
  for _ in $(seq 1 90); do
    "$PY" -c "import urllib.request; urllib.request.urlopen('$1', timeout=2)" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "server did not become healthy: $1"; cat outputs/logs/*_console.log; return 1
}
wait_for "http://127.0.0.1:$API_PORT/health"
wait_for "http://127.0.0.1:$UI_PORT/_stcore/health"

step 4 "pytest"
"$PY" -m pytest -q tests -p no:cacheprovider 2>&1 | tee outputs/logs/pytest.log

step 5 "screenshots"
"$PY" tests/capture_screenshots.py

step 6 "README"
"$PY" -m src.pipeline.update_readme

step 7 "artifacts"
for folder in models plots feature_visualizations screenshots metrics logs; do
  count=$(find "outputs/$folder" -type f -size +0 ! -name .gitkeep | wc -l)
  echo "outputs/$folder: $count files"
  [ "$count" -gt 0 ] || { echo "outputs/$folder is empty"; exit 1; }
done
echo "all steps passed"
