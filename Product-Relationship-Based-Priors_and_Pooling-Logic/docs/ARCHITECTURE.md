# Architecture

## System design

```mermaid
flowchart LR
  subgraph offline[Offline pipeline: run_e2e.sh]
    D[synthetic_retail_gen] --> G[similarity_graph]
    D --> E[endogeneity]
    G --> C[graph_car_model]
    E --> C
    E --> T[taxonomy_baseline]
    C --> V[evaluator]
    T --> V
    V --> P[model_plots]
  end
  C --> A[(outputs/)]
  T --> A
  G --> A
  A --> S[serving.PricingEngine]
  S --> API[Flask + Flasgger]
  S --> UI[Streamlit]
```

Each stage is a separate Python process that reads and writes files under `outputs/`, so any stage
can be rerun on its own (`python -m src.models.graph_car_model`).

Serving needs only NumPy and PyTorch: posterior draws are stored as `.npz`, so the API and UI do not
start JAX.

## GPU execution graph

| Stage | Framework | On GPU |
|---|---|---|
| text embeddings | PyTorch / sentence-transformers | encoder forward pass |
| similarity, PMI, Jaccard, fusion | PyTorch | dense matrix products and top-k |
| first-stage regression, sufficient statistics | PyTorch float64 | chunked $Z^\top Z$ accumulation |
| SVI and NUTS | JAX / NumPyro float64 | 4 vectorized chains |
| price optimization, row predictions | PyTorch float32 | draws × SKUs × price grid |
| data simulation, UMAP, plotting | NumPy, umap-learn, Matplotlib | CPU |

`XLA_PYTHON_CLIENT_PREALLOCATE=false` lets JAX and PyTorch share one card. Stages fail loudly when no
GPU is present unless `CUDA_VISIBLE_DEVICES=""` is set.

The CAR eigenvalues are computed once on the host by NumPyro; only the quadratic form is sparse.
At 540 nodes this costs little, but it is the part that would not scale to very large catalogues.

## Source modules

The requested layout, plus four small modules:

| Module | Why it exists |
|---|---|
| `src/serving.py` | one inference path shared by evaluator, plots, API and UI |
| `src/models/likelihood.py` | likelihood and nuisance priors shared by both models |
| `src/models/inference.py` | SVI/NUTS runners, telemetry, diagnostics |
| `src/utils/config.py` | configuration and scenario overrides |
| `src/flow.py` | per-SKU and overall stage metrics for the workbench and README |
| `src/evaluation/model_comparison.py` | scores every estimator, including simple references, against the truth |

## outputs/ artifact schema

| Path | Content |
|---|---|
| `data/panel_{train,test,coldstart}.parquet` | SKU-store-week rows |
| `data/skus.csv`, `sku_truth.csv`, `dgp_truth.json` | catalogue; hidden truth used only for evaluation |
| `data/baskets.parquet` | receipt lines from training weeks |
| `graph/W_warm*.npz`, `W_cold*.npz` | fused and per-modality sparse matrices |
| `graph/edges.csv`, `graph_stats.json`, `embeddings.npy` | edge list, statistics, vectors |
| `models/*_idata.nc`, `*_draws.npz`, `*_svi.pkl` | ArviZ InferenceData, draws, SVI checkpoint |
| `models/first_stage.pkl`, `encoder.json`, `sku_market.csv` | control function, encoder settings, current price and cost |
| `feature_visualizations/`, `plots/` | 300 DPI PNG plus some HTML |
| `metrics/benchmark_summary.json` | headline metrics |
| `metrics/sku_elasticities.csv` | mean, SD, P05/P50/P95, HDI per SKU and model |
| `metrics/cold_start_eval.csv`, `optimization_results.json`, `convergence_*.json` | details |
| `metrics/model_comparison.json` | elasticity error of every estimator |
| `metrics/flow_examples.json` | stage-by-stage metrics of four example SKUs and the overall table |
| `screenshots/` | Swagger, six workbench tabs and four example flows |
| `logs/pipeline_run.log`, `training_telemetry.jsonl`, `api_requests.jsonl`, `gpu_memory_audit.json` | logs |
| `scenarios/taxonomy/` | the sanity run, same schema |

NUTS telemetry is recorded every 50 iterations and written after each phase finishes, not live.
