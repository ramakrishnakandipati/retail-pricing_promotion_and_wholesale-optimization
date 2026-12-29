# Presentation

| File | Content |
|---|---|
| `Graph-CAR_End-to-End.pptx` | 51-slide deck: table of contents, flow, models, metrics, workbench scenarios, appendix, glossary and abbreviations |
| `build_deck.py` | Rebuilds the deck from `outputs/` |
| `model_comparison.py` | Scores every estimator against the simulator truth and writes `outputs/metrics/model_comparison.json` |
| `assets/` | Cropped figures and screenshots used by the deck |

## End-to-end flow at a glance

```mermaid
flowchart LR
    D[1 Data] --> G[2 Similarity graph]
    D --> C[3 Control function]
    G --> M[4 Graph-CAR]
    C --> M
    C --> T[4 Taxonomy baseline]
    M --> E[5 Elasticity and cold start]
    T --> E
    E --> V[6 Evaluation]
    E --> P[7 Price optimisation]
    P --> S[API and workbench]
```

Detail: [project README](../README.md), [methodology](../docs/METHODOLOGY.md),
[architecture](../docs/ARCHITECTURE.md), [API](../docs/API_SPEC.md).

## Rebuild

Run from the project root after `./run_e2e.sh`, which recreates `outputs/`:

```bash
python presentation/model_comparison.py   # project environment (GPU)
python presentation/build_deck.py         # needs python-pptx and Pillow
```

The scenario narration on the workbench slides quotes values visible in the current screenshots.
Check it after regenerating them. All results come from synthetic data.
