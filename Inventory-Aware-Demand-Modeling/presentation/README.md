# Presentation

| File | Content |
|---|---|
| `Inventory-Aware-Pricing_End-to-End.pptx` | 83 slides: contents, summary, end-to-end flow and documentation, models, stage-by-stage comparison, overall / stage / flow metrics, app screenshots, six scenarios, limits, appendix, abbreviations and glossary |
| `collect_metrics.py` | Scores every model at every stage; writes `outputs/metrics/model_comparison.json` |
| `build_deck.py` | Rebuilds the deck from `outputs/` |
| `assets/` | Cropped screenshots and equations used by the deck |

## Rebuild

`run_e2e.sh` regenerates `outputs/`, including `model_comparison.json`, so build the deck after it:

```bash
bash run_e2e.sh
python presentation/build_deck.py
```

The last step needs `python-pptx`, `Pillow`, `lxml`, `matplotlib`, `pandas` and `pyyaml`.

Metrics are read from `outputs/`; the narrative text is written in `build_deck.py`, so reread it after a rerun.
Screenshot crops use fixed pixel positions and need checking if the app layout changes.

## End-to-end flow at a glance

```mermaid
flowchart LR
    A[1 Sales and stock history] --> B[2 Demand recovery]
    B --> C[3 Horizon forecast]
    C --> D[4 Shadow price]
    D --> E[5 Price decision]
    E --> F[6 Ground-truth check]
```
