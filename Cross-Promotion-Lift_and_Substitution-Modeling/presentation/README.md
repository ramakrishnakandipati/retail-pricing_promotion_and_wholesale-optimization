# Presentation

| File | Content |
|---|---|
| `Cross-Promotion_End-to-End.pptx` | Table of contents, end-to-end flow, stages, model comparison, metrics, workbench story, eight scenarios, appendix, glossary and abbreviations |
| `build_deck.py` | Rebuilds the deck from `outputs/` |
| `assets/` | Cropped figures, screenshots and rendered equations used by the deck |

## End-to-end flow at a glance

```mermaid
flowchart LR
    D[1 Data<br/>sales + receipts] --> G[2 Dual graph<br/>substitutes + complements]
    D --> M[3 Models<br/>Bayesian, ridge, Poisson]
    G --> M
    M --> F[4 Holdout forecast]
    M --> S[5 Campaign simulation<br/>margin components]
    S --> V[6 Decision<br/>approve or reject]
    V --> A[API and Streamlit app]
```

| Stage | Question it answers | Code | Main metrics |
|---|---|---|---|
| 1 Data | What was sold, at what price, with what else? | `src/data_generator.py` | Promotion rate |
| 2 Dual graph | Which products compete or go together? | `src/graph_builder.py` | Edge precision and recall, VIF |
| 3 Models | How much does each promotion move each product? | `src/models/` | R-hat, sign accuracy, coefficient error |
| 4 Forecast | Does it predict unseen weeks? | `src/evaluate.py` | RMSE, MAE, WAPE |
| 5 Simulation | What happens to category margin? | `src/optimizer.py` | Profit error and correlation |
| 6 Decision | Should we run it? | `src/serving.py`, `src/flow.py` | Approval precision, margin captured |

Detail: [project README](../README.md) and [mathematical formulation](../docs/MATHEMATICAL_FORMULATION.md).

## Rebuild

From the project root, after `./run_e2e.sh` has filled `outputs/`:

```bash
python presentation/build_deck.py      # needs python-pptx, Pillow, matplotlib
```

Metrics are read from `outputs/`. Narration, the screenshot crop boxes and the configuration slide are written in
the script, so revisit them if the app layout, scenario picks or `configs/config.yaml` change.
