# Presentation

| File | Content |
|---|---|
| `Conditional-Offer-Redemption_End-to-End.pptx` | 73 slides: table of contents, summary, end-to-end flow, stage detail, model comparisons, metrics (overall, segment, offer type, flow, stage), workbench story, six scenarios, limits, appendix, abbreviations and domain terms |
| `build_deck.py` | Rebuilds the deck from `outputs/` |
| `assets/` | Cropped figures, screenshots and rendered equations used by the deck |

## End-to-end flow at a glance

```mermaid
flowchart LR
    A[1 Offer and shoppers] --> B[2 Baseline<br/>basket without offer]
    B --> C[3 Offer decomposition<br/>distance, rate, friction]
    C --> D[4a Hurdle + bunching<br/>spend, basket]
    C --> E[4b Nested logit<br/>bundle]
    D --> F[5 Incrementality<br/>and guardrails]
    E --> F
    F --> G[6 Decision<br/>launch or reject]
```

| Stage | Question | Code | Main metric |
|---|---|---|---|
| 1 Offer and shoppers | Who gets which offer? | `src/data/synthetic_generator.py` | Row counts |
| 2 Baseline | What would they buy anyway? | `src/models/baseline_estimator.py` | R², MAE |
| 3 Offer decomposition | How far is the hurdle? | `src/features/offer_decomposer.py` | Hand-checked features |
| 4 Response model | Who qualifies, and by how much? | `src/models/` | AUC, Brier, likelihood |
| 5 Incrementality | Does it add margin? | `src/serving.py`, `src/evaluation/` | Error against truth |
| 6 Decision | Launch or reject? | `src/flow.py`, `src/models/offer_optimizer.py` | Sign agreement |

Detail: [project README](../README.md) and [architecture and formulas](../ARCHITECTURE.md).

## Rebuild

From the project root, after `bash scripts/run_e2e.sh` has filled `outputs/`:

```bash
python presentation/build_deck.py      # needs python-pptx, Pillow, matplotlib, numpy, PyYAML
```

Metrics are read from `outputs/` and `config/config.yaml`. Narration, scenario stories, the model-winner summary
and screenshot crop boxes are written in the script, so check them if results or the app layout change.
