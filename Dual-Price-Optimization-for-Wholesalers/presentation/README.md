# Presentation

| File | Content |
|---|---|
| `Dual-Price-Optimization_End-to-End.pptx` | 60 slides: contents, summary, end-to-end flow, stage detail, model comparisons, metrics (overall, stage, channel, flow), workbench story, six scenarios, limits, appendix, abbreviations and glossary |
| `build_deck.py` | Rebuilds the deck from `outputs/` |
| `assets/` | Cropped screenshots, equations and figures used by the deck |

Rebuild after `run_e2e.sh` (needs `python-pptx`, `Pillow`, `lxml`, `pandas`):

```bash
python presentation/build_deck.py
```

Metrics are read from `outputs/`; the narrative text is written in `build_deck.py`, so reread it after a rerun.
Screenshot crops use fixed pixel positions and need checking if the app layout changes.

## End-to-end flow at a glance

```mermaid
flowchart LR
    A[1 Account and SKU data] --> B[2 Demand model]
    B --> C[3 Pass-through model<br/>diagnostics]
    B --> D[4 Retailer best response]
    D <--> E[5 Wholesaler optimisation]
    E --> F[6 Decision and check]
```

| Stage | Question | Code | Main metric |
|---|---|---|---|
| 1 Account and SKU data | What happened? | `src/data/synthetic_generator.py` | Row counts, shipment-to-scan ratio |
| 2 Demand model | How do shoppers react to price? | `src/models/demand_model.py` | WAPE, elasticity error |
| 3 Pass-through model | How fast do cost moves reach the shelf? | `src/models/passthrough_ecm.py` | τ error, R² |
| 4 Retailer best response | What shelf price will they set? | `src/optimization/stackelberg_solver.py` | Shelf price match |
| 5 Wholesaler optimisation | Which terms earn most? | `src/optimization/stackelberg_solver.py` | Profit, parity, budget |
| 6 Decision and check | Should we adopt them? | `src/evaluation/` | Lift against status quo, share of oracle |

The alternatives compared at each stage are produced by `src/evaluation/model_comparison.py` and saved to
`outputs/metrics/model_comparison.json`.
