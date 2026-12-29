# Dual Price Optimization for Wholesalers

A GPU-accelerated **Stackelberg (leader-follower) pricing engine**. A wholesaler sets the invoice price `p_w`,
the off-invoice allowance `a_off` and the scan-back allowance `a_scan`, anticipating the shelf price each retail
account will choose in response. All data is synthetic.

**Contents:** [At a glance](#end-to-end-at-a-glance) · [Business context](#business-context) ·
[Architecture](#architecture) · [Stage by stage](#the-flow-stage-by-stage) · [Results](#results) ·
[Model comparison](#model-comparison) · [Metrics explained](#metrics-explained) ·
[End-to-end examples](#end-to-end-flows) · [Formulas](#mathematical-formulation) · [Limits](#modelling-decisions-and-limits) ·
[Setup](#setup-and-run) · [Screenshots](#screenshots) · [Presentation](#presentation)

## End-to-end at a glance

```mermaid
flowchart LR
  A["1. Account and SKU data"] --> B["2. Demand model"]
  A --> C["3. Pass-through model"]
  B --> D["4. Retailer best response"]
  D <--> E["5. Wholesaler optimisation"]
  E --> F["6. Decision and check"]
  C -. diagnostics .-> F
```

| Stage | Question | Code | Main output | Main metric |
|---|---|---|---|---|
| [1](#stage-1-account-and-sku-data) | What happened? | `src/data`, `src/features` | Weekly panel | Shipment-to-scan ratio |
| [2](#stage-2-demand-model) | How do shoppers react to price? | `src/models/demand_model.py` | `η`, `δ`, `μ` per pair | WAPE, elasticity error |
| [3](#stage-3-pass-through-model) | How fast do cost moves reach the shelf? | `src/models/passthrough_ecm.py` | `τ+`, `τ-`, `θ`, `β` | τ error, R² |
| [4](#stage-4-retailer-best-response) | What shelf price will the retailer set? | `src/optimization` | `p_r*` per candidate | Shelf price match |
| [5](#stage-5-wholesaler-optimisation) | Which terms earn most? | `src/optimization` | `p_w`, `a_off`, `a_scan` | Profit, spend, parity |
| [6](#stage-6-decision-and-check) | Should we adopt them? | `src/evaluation` | Verdict per policy and pair | Lift, share of oracle |

## Business context

- **Sell-in vs sell-through.** The wholesaler sells cases *in* to the retailer; consumers buy units *through* the
  till. The two can diverge for weeks.
- **Pocketed margin.** A retailer may keep part of an allowance instead of lowering the shelf price.
- **Off-invoice** is deducted on the invoice, whatever the retailer then does. It is simple, but it can be pocketed
  and invites **forward-buying and diverting**: buying extra at the deal price to sell later or elsewhere.
- **Scan-back** is paid per unit scanned at or below a contracted price `p_promo`. It pays for performance, and
  creates a cliff: just above `p_promo` it is worth nothing.
- **Channel parity.** Wholesale prices to accounts in one market (DMA) are kept within a band as a Robinson-Patman
  guardrail. This is a modelling guardrail, not legal advice.

## Architecture

A batch pipeline trains the models and writes artifacts to `outputs/`. One serving layer reads them. The API and
the UI contain no model logic of their own.

### System context

```mermaid
flowchart LR
  analyst(["Pricing analyst"]) --> ui["Streamlit workbench<br/>port 8501"]
  systems(["Other systems"]) --> api["Flask REST API<br/>port 5000, Swagger"]
  ui --> engine["Serving engine<br/>src/serving.py"]
  api --> engine
  ui -. "API tester" .-> api
  engine --> store[("Artifacts<br/>outputs/")]
  pipeline["Training pipeline<br/>run_e2e.sh"] --> store
  engine --> gpu{{"CUDA GPU<br/>CPU fallback"}}
  pipeline --> gpu
```

### Components

```mermaid
flowchart TB
  subgraph data["Data layer"]
    gen["synthetic_generator.py"] --> feat["feature_engineering.py"]
  end
  subgraph models["Model layer"]
    dem["demand_model.py<br/>ElasticityNet, XGBoost"]
    ecm["passthrough_ecm.py<br/>asymmetric ECM"]
  end
  subgraph decide["Decision layer"]
    solver["stackelberg_solver.py<br/>bi-level search"]
  end
  subgraph evaluate["Evaluation layer"]
    back["backtester.py"]
    flow["flow.py"]
    comp["model_comparison.py"]
    vis["visualizer.py"]
  end
  subgraph serve["Serving layer"]
    srv["serving.py"] --> api["api/app.py"]
    srv --> ui["ui/streamlit_app.py"]
  end
  data --> models --> decide
  decide --> evaluate
  models --> serve
  decide --> serve
  evaluate -- "metrics and plots" --> ui
  formulas["formulas.py<br/>equations and glossary"] --> api
  formulas --> ui
```

### Pipeline run order

```mermaid
flowchart LR
  s0["0. Environment<br/>uv venv, CUDA check"] --> s1["1. Data"] --> s2["2. Demand models"] --> s3["3. Pass-through"]
  s3 --> s4["4. Optimise and backtest"] --> s5["5. Plots, flows,<br/>model comparison"] --> s6["6. pytest"]
  s6 --> s7["7. Start API and UI,<br/>screenshots, stop"] --> s8["8. README numbers"] --> s9["9. Check outputs"]
```

### An optimisation request

```mermaid
sequenceDiagram
  participant C as Client
  participant A as Flask API
  participant E as Engine
  participant S as Solver (GPU)
  C->>A: POST /api/v1/optimize/bilevel
  A->>A: Validate types and ranges
  A->>E: optimize(pairs, constraints)
  E->>E: Default budget = status-quo weekly spend
  E->>S: Build candidate tables
  S->>S: Retailer argmax for every candidate
  S->>S: Margin floor mask, DMA parity, budget bisection
  S-->>E: p_w, a_off, a_scan per pair
  E->>S: Solve naive benchmark on the same pairs
  E-->>A: Summary and plan
  A-->>C: JSON
```

### How the architecture works, step by step

1. **Generate.** A seeded generator writes a weekly panel and the planted parameters.
2. **Train.** The demand and pass-through models are fitted on weeks 1-88 and saved as weights and parameter tables.
3. **Load once.** `Engine` reads the data and artifacts a single time and keeps them in memory.
4. **Answer.** Every question (predict, optimise, simulate, reaction curve) is a call on the engine, so the API, the
   UI, the backtester and the flows cannot disagree on the arithmetic.
5. **Score.** Evaluation uses the planted demand, which the planning models never read.
6. **Publish.** Metrics go to JSON and CSV; the UI, this README and the slide deck read them from there.

## The flow, stage by stage

### Stage 1: Account and SKU data

```mermaid
flowchart LR
  a["40 SKUs, 12 accounts,<br/>104 weeks"] --> b["Wholesale price path<br/>and allowance events"]
  b --> c["Shelf price:<br/>asymmetric ECM,<br/>snapped to .49 .79 .99"]
  c --> d["Scan-out units:<br/>log-linear demand"]
  b --> e["Shipments:<br/>forward-buying on off-invoice"]
  d --> e
  d --> f["Features and<br/>time split"]
  e --> f
```

1. Each SKU gets a cost and list price; each account gets a channel and a DMA (one account per channel per DMA).
2. The wholesale price moves in occasional steps up and down; off-invoice and scan-back events are drawn per channel.
3. The shelf price follows the asymmetric error-correction rule, with temporary price cuts, then snaps to an allowed
   ending.
4. Demand responds to shelf price, promotion, season and holidays.
5. Shipments add forward-bought units in off-invoice weeks and draw them down over the next three weeks.
6. Features add signed price changes, lags, shipment-to-scan ratios and price-ending flags. Weeks 89-104 are held out.

### Stage 2: Demand model

```mermaid
flowchart LR
  p["log price (centred per pair),<br/>promo flag"] --> sum(("+"))
  h["Global + channel + account<br/>+ SKU + pair effects"] --> mu["μ"]
  h --> eta["η = -softplus"]
  h --> delta["δ = softplus"]
  mu --> sum
  eta --> sum
  delta --> sum
  x["season, holiday"] --> ctx["linear w'x + small network"] --> sum
  sum --> y["log demand"]
```

1. Each coefficient is a sum of effects from coarse to fine; finer effects are shrunk harder, so thin pairs borrow
   strength from their SKU, account and channel.
2. `softplus` fixes the signs: demand always falls with price and always rises with a promotion.
3. The context network never sees price, so it cannot undo monotonicity.
4. Training uses AdamW with a cosine schedule and mixed precision on CUDA.
5. A monotone XGBoost model is trained on the same split as a challenger.

### Stage 3: Pass-through model

```mermaid
flowchart LR
  u["Wholesale increase"] -- "τ+" --> d["Change in shelf price"]
  v["Wholesale cut"] -- "τ-" --> d
  s["Change in scan-back"] -- "γ" --> d
  g["Gap: last shelf price<br/>- β × last wholesale price"] -- "θ" --> d
```

1. The change in shelf price is split into the response to cost increases, to cost cuts, to scan-back changes and to
   the long-run gap.
2. `θ` is constrained to (-1, 0) and `β` to be positive.
3. Coefficients are estimated per account-category, pooled through global, account and category terms.
4. The result feeds the diagnostics tab and the predict API. It does not override the solver's best response.

### Stage 4: Retailer best response

```mermaid
flowchart TD
  t["Candidate terms<br/>p_w, a_off, a_scan"] --> g["For every allowed shelf price"]
  g --> c{"price at or below p_promo?"}
  c -- yes --> y["Unit margin includes a_scan<br/>demand includes promo lift"]
  c -- no --> n["No scan-back, no lift"]
  y --> u["Profit - margin-target penalty"]
  n --> u
  u --> best["p_r* = highest utility"]
```

1. The grid holds every `.49`, `.79` and `.99` price from 0.65x to 1.6x the pair's reference price.
2. For each candidate, utility is computed at every grid price in one tensor operation.
3. The penalty keeps the retailer near its target margin.
4. The argmax is exact on the grid, and a test checks that no other grid price gives higher utility.

### Stage 5: Wholesaler optimisation

```mermaid
flowchart TD
  a["46 p_w × 17 a_off × 17 a_scan<br/>per pair"] --> b["Retailer best response<br/>(stage 4)"]
  b --> c["Wholesaler profit<br/>and trade spend"]
  c --> d["Mask tuples below<br/>the margin floor"]
  d --> e["DMA parity: best price window<br/>of width Δmax per SKU and DMA"]
  e --> f{"Spend within budget?"}
  f -- no --> g["Raise the spend penalty<br/>(bisection)"] --> e
  f -- yes --> h["Optimal p_w, a_off, a_scan"]
```

1. Candidates are evaluated once, in chunks of 32 pairs, and kept as tables.
2. The margin floor removes infeasible tuples.
3. Parity is solved exactly on the grid: every window of width `Δmax` is tried and the one with the highest group
   total wins.
4. The budget links all pairs, so a multiplier penalises spend and is raised until the plan fits. This is feasible
   under the planning model but not proven globally optimal.
5. Pairs with no feasible tuple are flagged, not dropped.

### Stage 6: Decision and check

```mermaid
flowchart LR
  sq["Status quo:<br/>last 13 weeks of terms"] --> t["True demand and<br/>true best response"]
  nv["Naive:<br/>assumes full pass-through"] --> t
  sk["Stackelberg:<br/>learned demand"] --> t
  or["Oracle:<br/>true demand"] --> t
  t --> m["Profit, volume, ROI,<br/>leakage, pass-through efficiency"]
  m --> v["Verdict per pair:<br/>adopt or keep status quo"]
```

1. All four policies face the same constraints and the same trade budget.
2. Each is scored on the planted demand, so no policy is graded by its own model.
3. The naive policy marks up net cost at the retailer's target margin and passes on every allowance it receives.
4. The per-pair verdict uses model estimates only; the truth then shows whether its direction was right.

## Results

<!-- results:start -->
Run on `NVIDIA GeForce RTX 3090`. Data is synthetic.

**Demand, 16-week holdout**

| Model | WAPE | RMSE (units) | R² |
|---|---|---|---|
| ElasticityNet | 0.098 | 46.0 | 0.960 |
| XGBoost | 0.116 | 55.5 | 0.941 |

Elasticity recovery: correlation 0.942, MAE 0.147 against the planted values.

**Pass-through (estimate / planted)**

| Channel | τ+ | τ- | θ |
|---|---|---|---|
| Convenience | 0.81 / 0.75 | 0.58 / 0.55 | -0.43 / -0.18 |
| EDLP Mass | 0.93 / 0.93 | 0.88 / 0.90 | -0.56 / -0.30 |
| Hi-Lo Grocery | 0.85 / 0.86 | 0.50 / 0.46 | -0.60 / -0.22 |

Holdout R² of Δp_r is 0.65. τ is recovered well; θ is estimated much more negative than planted, because temporary price cuts and price-ending rounding revert quickly. Do not read θ as a reliable adjustment speed.

**Policies, weekly totals on the ground-truth simulator**

| Policy | Wholesaler profit | Retailer profit | Volume | Trade spend | ROI | Leakage |
|---|---|---|---|---|---|---|
| Status quo | \$420,054 | \$594,485 | 176,030 | \$40,097 | -0.15 | \$12,221 |
| Naive single-level | \$461,898 | \$685,419 | 206,803 | \$38,695 | -0.06 | \$551 |
| Stackelberg bi-level | \$511,225 | \$557,701 | 184,509 | \$24,340 | 2.46 | \$57 |
| Oracle (solver with true demand) | \$559,314 | \$583,288 | 205,172 | \$40,000 | 2.00 | \$30 |

- Stackelberg vs status quo: +21.7% wholesaler profit; vs naive: +10.7%.
- It reaches 91.4% of the oracle. Its own model expected \$562,547, more than it realised.
- Retailer profit vs status quo: -6.2%.
- Trade budget: \$40,097 per week (status-quo spend). Realised Stackelberg spend is \$24,340, because some scan-backs the model expected to trigger do not.
<!-- results:end -->

## Model comparison

<!-- comparison:start -->
Generated from `outputs/metrics/model_comparison.json` (`python -m src.evaluation.model_comparison`). Every alternative is fitted on weeks 1-88 and judged on weeks 89-104 or on the ground-truth simulator.

```mermaid
flowchart LR
  d["Demand: mean, per-pair regression,<br/>XGBoost, ElasticityNet"] --> r["Shelf price: naive markup,<br/>ECM forecast, best response"]
  e["Pass-through: none, pooled,<br/>per-channel, hierarchical ECM"] --> r
  r --> p["Decision: solver with each demand model,<br/>scored on true demand"]
```

### Stage 2: demand models

| Model | WAPE | RMSE (units) | R² | Elasticity MAE | Elasticity correlation |
|---|---|---|---|---|---|
| Historical mean | 26.2% | 117.8 | 0.737 | n/a | n/a |
| Per-pair regression | 10.1% | 47.6 | 0.957 | 0.333 | 0.737 |
| XGBoost | 11.6% | 55.5 | 0.941 | 1.444 | 0.300 |
| ElasticityNet | 9.8% | 46.0 | 0.960 | 0.147 | 0.942 |

- **Historical mean** ignores price. It shows how much of the variation price and season explain.
- **Per-pair regression** fits each SKU-account alone. It forecasts well, but each elasticity rests on one pair's data, so it is noisier.
- **XGBoost** is flexible, and monotone in price. Trees give step-shaped price response, so the implied elasticity is poor (MAE 1.44) although the forecast is reasonable.
- **ElasticityNet** pools across the hierarchy and estimates elasticity directly, so thin pairs borrow strength from related ones.
- Lowest holdout WAPE: **ElasticityNet**.

### Stage 3: pass-through models

| Model | RMSE ($) | R² | τ+ error | τ- error |
|---|---|---|---|---|
| No price change | 0.762 | 0.000 | n/a | n/a |
| Pooled symmetric ECM | 0.519 | 0.536 | 0.170 | 0.190 |
| Pooled asymmetric ECM | 0.519 | 0.536 | 0.094 | 0.161 |
| Per-channel asymmetric ECM | 0.446 | 0.656 | 0.028 | 0.031 |
| Hierarchical asymmetric ECM | 0.448 | 0.654 | 0.071 | 0.065 |

- **Symmetric** pooling forces one pass-through rate for increases and cuts, so its τ errors are largest.
- **Pooled asymmetric** captures the average gap but not the difference between channels.
- **Best τ recovery: Per-channel asymmetric ECM.** The planted differences are mainly by channel. The hierarchical model estimates at account-category level and adds noise the simpler model avoids.
- The pipeline still uses the hierarchical model for diagnostics. Stronger pooling toward channel is the obvious improvement.

### Stage 4: predicting the shelf price

Each method predicts the shelf price at the terms the Stackelberg solver chose.

| Method | Exact price | Mean error ($) | Trigger correct |
|---|---|---|---|
| Naive markup | 16.2% | 0.65 | 33.3% |
| Pass-through ECM forecast | 12.5% | 0.75 | 34.0% |
| Best response (learned demand) | 67.5% | 0.33 | 67.7% |

- **Naive markup** ignores the retailer's optimisation and the promo cliff.
- **ECM forecast** is a one-week dynamic model, not built to predict a static optimum.
- **Best response** matches most often. The truth here is itself a best response, so this method has a home advantage; real retailers may not optimise this way.

### Stages 5-6: which demand model gives the best decisions

The same solver and constraints run with each demand model inside, and the chosen terms are scored on true demand.

| Demand inside the solver | Planned profit | True profit | Share of oracle | Trade spend |
|---|---|---|---|---|
| Per-pair regression | \$563,158 | \$497,778 | 89.0% | \$27,356 |
| XGBoost | \$617,754 | \$437,115 | 78.2% | \$13,244 |
| ElasticityNet | \$562,547 | \$511,226 | 91.4% | \$24,340 |
| Oracle (true demand) | \$559,314 | \$559,314 | 100.0% | \$40,000 |

- **Planned minus true profit** is the optimism a model brings: the solver picks the terms its errors flatter most.
- **Naive pricing earns \$461,898** for reference. A demand model that lands below it is worse than not modelling the retailer at all.
- **Forecast accuracy is not decision quality.** What matters is the slope of demand with price, not only the level.

### Scorecard

| Stage | Best on this data | Used by the pipeline |
|---|---|---|
| 2 Demand | ElasticityNet | ElasticityNet |
| 3 Pass-through | Per-channel asymmetric ECM | Hierarchical asymmetric ECM |
| 4 Shelf price | Best response (learned demand) | Best response |
| 5-6 Decision | ElasticityNet demand | ElasticityNet demand |
<!-- comparison:end -->

## Metrics explained

| Metric | Definition | Better | How to read it |
|---|---|---|---|
| WAPE | Sum of absolute errors / sum of actual units | Lower | Forecast error as a share of volume |
| RMSE | Root of the mean squared error | Lower | Punishes large misses |
| R² | Share of variance explained | Higher | 1 is perfect, 0 is no better than the mean |
| Elasticity MAE | Mean gap between learned and planted `η` | Lower | Whether price sensitivity is right, which drives decisions |
| τ error | Mean gap between estimated and planted pass-through | Lower | Whether the asymmetry is recovered |
| Exact price match | Share of pairs whose predicted shelf price equals the true one | Higher | Reliability of the retailer prediction |
| Trigger accuracy | Share of pairs whose scan-back trigger is predicted correctly | Higher | Whether the cliff is on the right side |
| Wholesaler profit | Margin after allowances and the diverting penalty, per week | Higher | The objective |
| Retailer profit | Shelf margin including allowances, per week | Context | Who pays for the gain |
| Trade spend ROI | (Profit with allowances - profit without) / trade spend | Higher | Below 0 means the allowances lose money |
| Pass-through efficiency | Shelf price reduction × units / trade spend | Higher | How much of each dollar reaches shoppers; above 1 includes retailer markup |
| Forward-buying leakage | Off-invoice rate × units bought ahead | Lower | Money spent on units not sold through at that time |
| Share of oracle | Profit / profit of the solver given true demand | Higher | What model error costs |
| DMA spread | Largest wholesale price gap within a SKU and DMA | Within `Δmax` | Parity compliance |

Stage-level values for every metric are in [Overall metrics by stage](#overall-metrics-by-stage).

## End-to-end flows

<!-- flows:start -->
Generated by `python -m src.evaluation.flow`; the same numbers appear in the **End-to-End Flow** tab and in `outputs/metrics/flow_examples.json`.
Each channel has two examples, chosen from model estimates only: the largest and the smallest predicted profit change against status quo. They are extremes, not typical pairs. The synthetic truth then checks each decision.

```mermaid
flowchart LR
  s1["1. Account and SKU data"] --> s2["2. Demand model"] --> s3["3. Pass-through model"] --> s4["4. Retailer best response"] --> s5["5. Wholesaler optimisation"] --> s6["6. Decision and check"]
```

### Overall metrics by stage

| Stage | Metric | Value |
|---|---|---|
| 1 Account and SKU data | SKU-account pairs / weekly rows | 480 / 49,920 |
| 1 Account and SKU data | Shipments / scan: off-invoice weeks vs plain weeks | 1.47 vs 0.96 |
| 2 Demand model | Holdout WAPE: ElasticityNet / XGBoost | 9.8% / 11.6% |
| 2 Demand model | Holdout R²: ElasticityNet / XGBoost | 0.960 / 0.941 |
| 2 Demand model | Elasticity correlation / mean absolute error | 0.942 / 0.147 |
| 3 Pass-through model | Holdout R² of weekly price change | 0.654 |
| 3 Pass-through model | Mean absolute error of τ+ / τ- | 0.071 / 0.065 |
| 4 Retailer best response | Predicted shelf price equals true best response | 67.5% of pairs |
| 4 Retailer best response | Mean absolute shelf price error | \$0.33 |
| 4 Retailer best response | Scan-back trigger predicted correctly | 67.7% of pairs |
| 5 Wholesaler optimisation | Trade spend, planned / budget | \$39,885 / \$40,097 |
| 5 Wholesaler optimisation | Largest DMA spread / limit | \$0.25 / \$0.25 |
| 5 Wholesaler optimisation | Pairs with no feasible terms | 0 |
| 6 Decision and check | Weekly wholesaler profit: status quo / naive / Stackelberg | \$420,054 / \$461,898 / \$511,225 |
| 6 Decision and check | Stackelberg vs status quo / vs naive | +21.7% / +10.7% |
| 6 Decision and check | Share of oracle profit | 91.4% |
| 6 Decision and check | Pairs where Stackelberg truly beats status quo | 78.3% |
| 6 Decision and check | Examples whose predicted direction matches truth | 5 of 6 |

### All examples

| Example | Verdict | Predicted change / week | True change / week | Direction matches |
|---|---|---|---|---|
| EDLP Mass 1: SKU-006 at ACC-07 | ADOPT | \$1,535 | \$1,843 | yes |
| EDLP Mass 2: SKU-033 at ACC-10 | ADOPT | \$47 | \$52 | yes |
| Hi-Lo Grocery 1: SKU-006 at ACC-11 | ADOPT | \$1,550 | \$1,594 | yes |
| Hi-Lo Grocery 2: SKU-016 at ACC-11 | ADOPT | \$106 | \$106 | yes |
| Convenience 1: SKU-006 at ACC-06 | ADOPT | \$389 | \$372 | yes |
| Convenience 2: SKU-025 at ACC-12 | KEEP STATUS QUO | -\$26 | \$57 | **no** |

### EDLP Mass 1: SKU-006 at ACC-07

```mermaid
flowchart TD
  n1["1. Account and SKU data<br/>SKU-006 at ACC-07, list $13.18"]
  n2["2. Demand model<br/>elasticity -3.60 (true -3.83)"]
  n3["3. Pass-through model<br/>τ+ 1.03, τ- 0.81"]
  n4["4. Retailer best response<br/>shelf price $15.99, scan-back triggered"]
  n5["5. Wholesaler optimisation<br/>p_w $13.58, off $0.00, scan $0.66"]
  n6["6. Decision and check<br/>ADOPT: true change $1,843 per week"]
  n1 --> n2 --> n3 --> n4 --> n5 --> n6
```

1. **Data.** EDLP Mass / DMA-East / Snacks. Unit cost and list price are \$8.85 / \$13.18. Weeks of history, with off-invoice and scan-back weeks in brackets: 104 (2 / 7).
2. **Demand.** Learned and true elasticity are -3.603 / -3.827: a 1% higher shelf price costs about 3.6% of units.
3. **Pass-through.** Estimated and planted rates are 1.03 / 0.94 for increases and 0.81 / 0.90 for cuts. This is context; it does not set the terms.
4. **Retailer response.** At the chosen terms the retailer's best shelf price is \$15.99. With the same wholesale price and no allowance it would be \$17.79; scan-back triggered: yes.
5. **Optimisation.** Of the candidate tuples (feasible in brackets), 13,294 (7,613), the solver picks wholesale price, off-invoice and scan-back of \$13.58 / \$0.00 / \$0.66.
6. **Decision.** ADOPT. The model predicts \$1,535 per week against status quo; the true change is \$1,843, so the predicted direction was right.

| Stage | Metric | Value |
|---|---|---|
| 1 Account and SKU data | Channel / DMA / category | EDLP Mass / DMA-East / Snacks |
|  | Unit cost c_w / list price | \$8.85 / \$13.18 |
|  | Promo ceiling p_promo | \$15.99 |
|  | Margin target / penalty λ | 23.1% / \$513,581 |
|  | Weeks of history (off-invoice / scan-back) | 104 (2 / 7) |
|  | Mean shelf price / weekly units | \$16.60 / 895 |
|  | Shipments / scan, off-invoice weeks vs plain weeks | 1.18 vs 1.00 |
| 2 Demand model | Elasticity η, learned / true | -3.603 / -3.827 |
|  | Promo lift δ, learned / true | 0.175 / 0.239 |
|  | Holdout WAPE for this pair | 7.8% |
| 3 Pass-through model | τ+ estimated / planted | 1.03 / 0.94 |
|  | τ- estimated / planted | 0.81 / 0.90 |
|  | θ estimated / planted | -0.60 / -0.30 |
|  | Long-run markup β | 1.29 |
|  | Role | diagnostic; the solver computes the best response directly |
| 4 Retailer best response | Best shelf price p_r* | \$15.99 |
|  | Same p_w with no allowance | \$17.79 |
|  | Scan-back triggered (p_r* ≤ p_promo) | yes |
|  | Retail margin / target | 19.2% / 23.1% |
|  | Expected units | 1,122 (no allowance 642) |
|  | Retailer profit per week | \$3,450 |
|  | Shelf prices evaluated per candidate | 48 |
|  | True best shelf price at these terms | \$15.99 |
| 5 Wholesaler optimisation | Optimal p_w / a_off / a_scan | \$13.58 / \$0.00 / \$0.66 |
|  | Candidate tuples (feasible) | 13,294 (7,613) |
|  | Wholesaler margin / floor | 30.0% / 12% |
|  | DMA p_w across accounts | \$13.58, \$13.81, \$13.58 (limit spread \$0.25) |
|  | Weekly trade spend | \$740 |
|  | Profit given up to parity and budget | \$133 |
|  | Expected wholesaler profit | \$4,564 |
| 6 Decision and check | Verdict (from model estimates) | ADOPT |
|  | Predicted change vs status quo | \$1,535 |
|  | True change vs status quo | \$1,843 |
|  | Predicted direction matches truth | yes |
|  | True wholesaler profit: status quo | \$2,854 |
|  | True wholesaler profit: naive | \$4,180 |
|  | True wholesaler profit: Stackelberg | \$4,697 |
|  | True retailer profit: status quo to Stackelberg | \$2,552 to \$3,550 |
|  | True volume: status quo to Stackelberg | 605 to 1,155 |

![EDLP 1 flow](outputs/screenshots/flow_edlp_1.png)

### EDLP Mass 2: SKU-033 at ACC-10

```mermaid
flowchart TD
  n1["1. Account and SKU data<br/>SKU-033 at ACC-10, list $7.40"]
  n2["2. Demand model<br/>elasticity -3.06 (true -2.91)"]
  n3["3. Pass-through model<br/>τ+ 0.91, τ- 0.92"]
  n4["4. Retailer best response<br/>shelf price $8.99, scan-back triggered"]
  n5["5. Wholesaler optimisation<br/>p_w $7.31, off $0.00, scan $0.19"]
  n6["6. Decision and check<br/>ADOPT: true change $52 per week"]
  n1 --> n2 --> n3 --> n4 --> n5 --> n6
```

1. **Data.** EDLP Mass / DMA-West / Beverages. Unit cost and list price are \$4.95 / \$7.40. Weeks of history, with off-invoice and scan-back weeks in brackets: 104 (2 / 5).
2. **Demand.** Learned and true elasticity are -3.059 / -2.912: a 1% higher shelf price costs about 3.1% of units.
3. **Pass-through.** Estimated and planted rates are 0.91 / 0.93 for increases and 0.92 / 0.92 for cuts. This is context; it does not set the terms.
4. **Retailer response.** At the chosen terms the retailer's best shelf price is \$8.99. With the same wholesale price and no allowance it would be \$9.49; scan-back triggered: yes.
5. **Optimisation.** Of the candidate tuples (feasible in brackets), 13,294 (7,720), the solver picks wholesale price, off-invoice and scan-back of \$7.31 / \$0.00 / \$0.19.
6. **Decision.** ADOPT. The model predicts \$47 per week against status quo; the true change is \$52, so the predicted direction was right.

| Stage | Metric | Value |
|---|---|---|
| 1 Account and SKU data | Channel / DMA / category | EDLP Mass / DMA-West / Beverages |
|  | Unit cost c_w / list price | \$4.95 / \$7.40 |
|  | Promo ceiling p_promo | \$8.99 |
|  | Margin target / penalty λ | 23.0% / \$107,085 |
|  | Weeks of history (off-invoice / scan-back) | 104 (2 / 5) |
|  | Mean shelf price / weekly units | \$10.00 / 233 |
|  | Shipments / scan, off-invoice weeks vs plain weeks | 1.32 vs 1.00 |
| 2 Demand model | Elasticity η, learned / true | -3.059 / -2.912 |
|  | Promo lift δ, learned / true | 0.100 / 0.152 |
|  | Holdout WAPE for this pair | 7.8% |
| 3 Pass-through model | τ+ estimated / planted | 0.91 / 0.93 |
|  | τ- estimated / planted | 0.92 / 0.92 |
|  | θ estimated / planted | -0.58 / -0.30 |
|  | Long-run markup β | 1.29 |
|  | Role | diagnostic; the solver computes the best response directly |
| 4 Retailer best response | Best shelf price p_r* | \$8.99 |
|  | Same p_w with no allowance | \$9.49 |
|  | Scan-back triggered (p_r* ≤ p_promo) | yes |
|  | Retail margin / target | 20.7% / 23.0% |
|  | Expected units | 361 (no allowance 277) |
|  | Retailer profit per week | \$673 |
|  | Shelf prices evaluated per candidate | 27 |
|  | True best shelf price at these terms | \$8.99 |
| 5 Wholesaler optimisation | Optimal p_w / a_off / a_scan | \$7.31 / \$0.00 / \$0.19 |
|  | Candidate tuples (feasible) | 13,294 (7,720) |
|  | Wholesaler margin / floor | 29.8% / 12% |
|  | DMA p_w across accounts | \$7.31, \$7.44, \$7.44 (limit spread \$0.25) |
|  | Weekly trade spend | \$67 |
|  | Profit given up to parity and budget | \$51 |
|  | Expected wholesaler profit | \$786 |
| 6 Decision and check | Verdict (from model estimates) | ADOPT |
|  | Predicted change vs status quo | \$47 |
|  | True change vs status quo | \$52 |
|  | Predicted direction matches truth | yes |
|  | True wholesaler profit: status quo | \$750 |
|  | True wholesaler profit: naive | \$796 |
|  | True wholesaler profit: Stackelberg | \$802 |
|  | True retailer profit: status quo to Stackelberg | \$692 to \$687 |
|  | True volume: status quo to Stackelberg | 350 to 368 |

![EDLP 2 flow](outputs/screenshots/flow_edlp_2.png)

### Hi-Lo Grocery 1: SKU-006 at ACC-11

```mermaid
flowchart TD
  n1["1. Account and SKU data<br/>SKU-006 at ACC-11, list $13.18"]
  n2["2. Demand model<br/>elasticity -3.52 (true -3.71)"]
  n3["3. Pass-through model<br/>τ+ 0.99, τ- 0.58"]
  n4["4. Retailer best response<br/>shelf price $17.79, scan-back triggered"]
  n5["5. Wholesaler optimisation<br/>p_w $13.73, off $0.00, scan $0.33"]
  n6["6. Decision and check<br/>ADOPT: true change $1,594 per week"]
  n1 --> n2 --> n3 --> n4 --> n5 --> n6
```

1. **Data.** Hi-Lo Grocery / DMA-West / Snacks. Unit cost and list price are \$8.85 / \$13.18. Weeks of history, with off-invoice and scan-back weeks in brackets: 104 (19 / 20).
2. **Demand.** Learned and true elasticity are -3.519 / -3.706: a 1% higher shelf price costs about 3.5% of units.
3. **Pass-through.** Estimated and planted rates are 0.99 / 0.88 for increases and 0.58 / 0.48 for cuts. This is context; it does not set the terms.
4. **Retailer response.** At the chosen terms the retailer's best shelf price is \$17.79. With the same wholesale price and no allowance it would be \$20.49; scan-back triggered: yes.
5. **Optimisation.** Of the candidate tuples (feasible in brackets), 13,294 (7,613), the solver picks wholesale price, off-invoice and scan-back of \$13.73 / \$0.00 / \$0.33.
6. **Decision.** ADOPT. The model predicts \$1,550 per week against status quo; the true change is \$1,594, so the predicted direction was right.

| Stage | Metric | Value |
|---|---|---|
| 1 Account and SKU data | Channel / DMA / category | Hi-Lo Grocery / DMA-West / Snacks |
|  | Unit cost c_w / list price | \$8.85 / \$13.18 |
|  | Promo ceiling p_promo | \$17.79 |
|  | Margin target / penalty λ | 32.7% / \$203,179 |
|  | Weeks of history (off-invoice / scan-back) | 104 (19 / 20) |
|  | Mean shelf price / weekly units | \$18.54 / 560 |
|  | Shipments / scan, off-invoice weeks vs plain weeks | 1.55 vs 0.89 |
| 2 Demand model | Elasticity η, learned / true | -3.519 / -3.706 |
|  | Promo lift δ, learned / true | 0.388 / 0.391 |
|  | Holdout WAPE for this pair | 10.2% |
| 3 Pass-through model | τ+ estimated / planted | 0.99 / 0.88 |
|  | τ- estimated / planted | 0.58 / 0.48 |
|  | θ estimated / planted | -0.60 / -0.22 |
|  | Long-run markup β | 1.42 |
|  | Role | diagnostic; the solver computes the best response directly |
| 4 Retailer best response | Best shelf price p_r* | \$17.79 |
|  | Same p_w with no allowance | \$20.49 |
|  | Scan-back triggered (p_r* ≤ p_promo) | yes |
|  | Retail margin / target | 24.7% / 32.7% |
|  | Expected units | 831 (no allowance 343) |
|  | Retailer profit per week | \$3,646 |
|  | Shelf prices evaluated per candidate | 55 |
|  | True best shelf price at these terms | \$17.79 |
| 5 Wholesaler optimisation | Optimal p_w / a_off / a_scan | \$13.73 / \$0.00 / \$0.33 |
|  | Candidate tuples (feasible) | 13,294 (7,613) |
|  | Wholesaler margin / floor | 33.2% / 12% |
|  | DMA p_w across accounts | \$13.50, \$13.73, \$13.58 (limit spread \$0.25) |
|  | Weekly trade spend | \$274 |
|  | Profit given up to parity and budget | \$104 |
|  | Expected wholesaler profit | \$3,786 |
| 6 Decision and check | Verdict (from model estimates) | ADOPT |
|  | Predicted change vs status quo | \$1,550 |
|  | True change vs status quo | \$1,594 |
|  | Predicted direction matches truth | yes |
|  | True wholesaler profit: status quo | \$2,236 |
|  | True wholesaler profit: naive | \$2,708 |
|  | True wholesaler profit: Stackelberg | \$3,830 |
|  | True retailer profit: status quo to Stackelberg | \$3,203 to \$3,689 |
|  | True volume: status quo to Stackelberg | 563 to 841 |

![Hi-Lo 1 flow](outputs/screenshots/flow_hilo_1.png)

### Hi-Lo Grocery 2: SKU-016 at ACC-11

```mermaid
flowchart TD
  n1["1. Account and SKU data<br/>SKU-016 at ACC-11, list $6.48"]
  n2["2. Demand model<br/>elasticity -3.22 (true -3.15)"]
  n3["3. Pass-through model<br/>τ+ 0.85, τ- 0.58"]
  n4["4. Retailer best response<br/>shelf price $8.79"]
  n5["5. Wholesaler optimisation<br/>p_w $6.48, off $0.00, scan $0.00"]
  n6["6. Decision and check<br/>ADOPT: true change $106 per week"]
  n1 --> n2 --> n3 --> n4 --> n5 --> n6
```

1. **Data.** Hi-Lo Grocery / DMA-West / Personal Care. Unit cost and list price are \$4.36 / \$6.48. Weeks of history, with off-invoice and scan-back weeks in brackets: 104 (11 / 14).
2. **Demand.** Learned and true elasticity are -3.219 / -3.151: a 1% higher shelf price costs about 3.2% of units.
3. **Pass-through.** Estimated and planted rates are 0.85 / 0.88 for increases and 0.58 / 0.48 for cuts. This is context; it does not set the terms.
4. **Retailer response.** At the chosen terms the retailer's best shelf price is \$8.79. No scan-back is offered here.
5. **Optimisation.** Of the candidate tuples (feasible in brackets), 13,294 (7,551), the solver picks wholesale price, off-invoice and scan-back of \$6.48 / \$0.00 / \$0.00.
6. **Decision.** ADOPT. The model predicts \$106 per week against status quo; the true change is \$106, so the predicted direction was right.

| Stage | Metric | Value |
|---|---|---|
| 1 Account and SKU data | Channel / DMA / category | Hi-Lo Grocery / DMA-West / Personal Care |
|  | Unit cost c_w / list price | \$4.36 / \$6.48 |
|  | Promo ceiling p_promo | \$8.79 |
|  | Margin target / penalty λ | 32.7% / \$76,809 |
|  | Weeks of history (off-invoice / scan-back) | 104 (11 / 14) |
|  | Mean shelf price / weekly units | \$9.40 / 353 |
|  | Shipments / scan, off-invoice weeks vs plain weeks | 1.76 vs 0.91 |
| 2 Demand model | Elasticity η, learned / true | -3.219 / -3.151 |
|  | Promo lift δ, learned / true | 0.310 / 0.308 |
|  | Holdout WAPE for this pair | 7.5% |
| 3 Pass-through model | τ+ estimated / planted | 0.85 / 0.88 |
|  | τ- estimated / planted | 0.58 / 0.48 |
|  | θ estimated / planted | -0.54 / -0.22 |
|  | Long-run markup β | 1.41 |
|  | Role | diagnostic; the solver computes the best response directly |
| 4 Retailer best response | Best shelf price p_r* | \$8.79 |
|  | Same p_w with no allowance | \$8.79 |
|  | Scan-back triggered (p_r* ≤ p_promo) | yes |
|  | Retail margin / target | 26.3% / 32.7% |
|  | Expected units | 570 (no allowance 570) |
|  | Retailer profit per week | \$1,316 |
|  | Shelf prices evaluated per candidate | 27 |
|  | True best shelf price at these terms | \$8.79 |
| 5 Wholesaler optimisation | Optimal p_w / a_off / a_scan | \$6.48 / \$0.00 / \$0.00 |
|  | Candidate tuples (feasible) | 13,294 (7,551) |
|  | Wholesaler margin / floor | 32.7% / 12% |
|  | DMA p_w across accounts | \$6.29, \$6.48, \$6.52 (limit spread \$0.25) |
|  | Weekly trade spend | \$0 |
|  | Profit given up to parity and budget | \$72 |
|  | Expected wholesaler profit | \$1,208 |
| 6 Decision and check | Verdict (from model estimates) | ADOPT |
|  | Predicted change vs status quo | \$106 |
|  | True change vs status quo | \$106 |
|  | Predicted direction matches truth | yes |
|  | True wholesaler profit: status quo | \$1,088 |
|  | True wholesaler profit: naive | \$906 |
|  | True wholesaler profit: Stackelberg | \$1,194 |
|  | True retailer profit: status quo to Stackelberg | \$1,435 to \$1,301 |
|  | True volume: status quo to Stackelberg | 593 to 563 |

![Hi-Lo 2 flow](outputs/screenshots/flow_hilo_2.png)

### Convenience 1: SKU-006 at ACC-06

```mermaid
flowchart TD
  n1["1. Account and SKU data<br/>SKU-006 at ACC-06, list $13.18"]
  n2["2. Demand model<br/>elasticity -2.78 (true -3.16)"]
  n3["3. Pass-through model<br/>τ+ 0.75, τ- 0.54"]
  n4["4. Retailer best response<br/>shelf price $19.79, scan-back triggered"]
  n5["5. Wholesaler optimisation<br/>p_w $13.50, off $0.00, scan $0.49"]
  n6["6. Decision and check<br/>ADOPT: true change $372 per week"]
  n1 --> n2 --> n3 --> n4 --> n5 --> n6
```

1. **Data.** Convenience / DMA-South / Snacks. Unit cost and list price are \$8.85 / \$13.18. Weeks of history, with off-invoice and scan-back weeks in brackets: 104 (9 / 5).
2. **Demand.** Learned and true elasticity are -2.781 / -3.159: a 1% higher shelf price costs about 2.8% of units.
3. **Pass-through.** Estimated and planted rates are 0.75 / 0.76 for increases and 0.54 / 0.57 for cuts. This is context; it does not set the terms.
4. **Retailer response.** At the chosen terms the retailer's best shelf price is \$19.79. With the same wholesale price and no allowance it would be \$21.99; scan-back triggered: yes.
5. **Optimisation.** Of the candidate tuples (feasible in brackets), 13,294 (7,613), the solver picks wholesale price, off-invoice and scan-back of \$13.50 / \$0.00 / \$0.49.
6. **Decision.** ADOPT. The model predicts \$389 per week against status quo; the true change is \$372, so the predicted direction was right.

| Stage | Metric | Value |
|---|---|---|
| 1 Account and SKU data | Channel / DMA / category | Convenience / DMA-South / Snacks |
|  | Unit cost c_w / list price | \$8.85 / \$13.18 |
|  | Promo ceiling p_promo | \$19.79 |
|  | Margin target / penalty λ | 39.3% / \$163,548 |
|  | Weeks of history (off-invoice / scan-back) | 104 (9 / 5) |
|  | Mean shelf price / weekly units | \$20.74 / 193 |
|  | Shipments / scan, off-invoice weeks vs plain weeks | 1.18 vs 0.99 |
| 2 Demand model | Elasticity η, learned / true | -2.781 / -3.159 |
|  | Promo lift δ, learned / true | 0.206 / 0.197 |
|  | Holdout WAPE for this pair | 9.6% |
| 3 Pass-through model | τ+ estimated / planted | 0.75 / 0.76 |
|  | τ- estimated / planted | 0.54 / 0.57 |
|  | θ estimated / planted | -0.41 / -0.18 |
|  | Long-run markup β | 1.59 |
|  | Role | diagnostic; the solver computes the best response directly |
| 4 Retailer best response | Best shelf price p_r* | \$19.79 |
|  | Same p_w with no allowance | \$21.99 |
|  | Scan-back triggered (p_r* ≤ p_promo) | yes |
|  | Retail margin / target | 34.3% / 39.3% |
|  | Expected units | 266 (no allowance 162) |
|  | Retailer profit per week | \$1,807 |
|  | Shelf prices evaluated per candidate | 61 |
|  | True best shelf price at these terms | \$19.79 |
| 5 Wholesaler optimisation | Optimal p_w / a_off / a_scan | \$13.50 / \$0.00 / \$0.49 |
|  | Candidate tuples (feasible) | 13,294 (7,613) |
|  | Wholesaler margin / floor | 30.8% / 12% |
|  | DMA p_w across accounts | \$13.50, \$13.65, \$13.50 (limit spread \$0.25) |
|  | Weekly trade spend | \$132 |
|  | Profit given up to parity and budget | \$51 |
|  | Expected wholesaler profit | \$1,105 |
| 6 Decision and check | Verdict (from model estimates) | ADOPT |
|  | Predicted change vs status quo | \$389 |
|  | True change vs status quo | \$372 |
|  | Predicted direction matches truth | yes |
|  | True wholesaler profit: status quo | \$751 |
|  | True wholesaler profit: naive | \$871 |
|  | True wholesaler profit: Stackelberg | \$1,122 |
|  | True retailer profit: status quo to Stackelberg | \$1,339 to \$1,835 |
|  | True volume: status quo to Stackelberg | 159 to 270 |

![C-Store 1 flow](outputs/screenshots/flow_cstore_1.png)

### Convenience 2: SKU-025 at ACC-12

```mermaid
flowchart TD
  n1["1. Account and SKU data<br/>SKU-025 at ACC-12, list $11.25"]
  n2["2. Demand model<br/>elasticity -2.17 (true -2.13)"]
  n3["3. Pass-through model<br/>τ+ 0.75, τ- 0.52"]
  n4["4. Retailer best response<br/>shelf price $16.99"]
  n5["5. Wholesaler optimisation<br/>p_w $11.05, off $0.00, scan $0.00"]
  n6["6. Decision and check<br/>KEEP STATUS QUO: true change $57 per week"]
  n1 --> n2 --> n3 --> n4 --> n5 --> n6
```

1. **Data.** Convenience / DMA-West / Beverages. Unit cost and list price are \$7.67 / \$11.25. Weeks of history, with off-invoice and scan-back weeks in brackets: 104 (8 / 12).
2. **Demand.** Learned and true elasticity are -2.174 / -2.126: a 1% higher shelf price costs about 2.2% of units.
3. **Pass-through.** Estimated and planted rates are 0.75 / 0.74 for increases and 0.52 / 0.54 for cuts. This is context; it does not set the terms.
4. **Retailer response.** At the chosen terms the retailer's best shelf price is \$16.99. No scan-back is offered here.
5. **Optimisation.** Of the candidate tuples (feasible in brackets), 13,294 (7,159), the solver picks wholesale price, off-invoice and scan-back of \$11.05 / \$0.00 / \$0.00.
6. **Decision.** KEEP STATUS QUO. The model predicts -\$26 per week against status quo; the true change is \$57, so the predicted direction was **wrong**.

| Stage | Metric | Value |
|---|---|---|
| 1 Account and SKU data | Channel / DMA / category | Convenience / DMA-West / Beverages |
|  | Unit cost c_w / list price | \$7.67 / \$11.25 |
|  | Promo ceiling p_promo | \$16.99 |
|  | Margin target / penalty λ | 35.7% / \$72,263 |
|  | Weeks of history (off-invoice / scan-back) | 104 (8 / 12) |
|  | Mean shelf price / weekly units | \$17.94 / 99 |
|  | Shipments / scan, off-invoice weeks vs plain weeks | 1.21 vs 0.99 |
| 2 Demand model | Elasticity η, learned / true | -2.174 / -2.126 |
|  | Promo lift δ, learned / true | 0.163 / 0.126 |
|  | Holdout WAPE for this pair | 8.6% |
| 3 Pass-through model | τ+ estimated / planted | 0.75 / 0.74 |
|  | τ- estimated / planted | 0.52 / 0.54 |
|  | θ estimated / planted | -0.40 / -0.18 |
|  | Long-run markup β | 1.60 |
|  | Role | diagnostic; the solver computes the best response directly |
| 4 Retailer best response | Best shelf price p_r* | \$16.99 |
|  | Same p_w with no allowance | \$16.99 |
|  | Scan-back triggered (p_r* ≤ p_promo) | yes |
|  | Retail margin / target | 35.0% / 35.7% |
|  | Expected units | 137 (no allowance 137) |
|  | Retailer profit per week | \$812 |
|  | Shelf prices evaluated per candidate | 52 |
|  | True best shelf price at these terms | \$16.99 |
| 5 Wholesaler optimisation | Optimal p_w / a_off / a_scan | \$11.05 / \$0.00 / \$0.00 |
|  | Candidate tuples (feasible) | 13,294 (7,159) |
|  | Wholesaler margin / floor | 30.6% / 12% |
|  | DMA p_w across accounts | \$10.85, \$11.05, \$11.05 (limit spread \$0.25) |
|  | Weekly trade spend | \$0 |
|  | Profit given up to parity and budget | \$86 |
|  | Expected wholesaler profit | \$461 |
| 6 Decision and check | Verdict (from model estimates) | KEEP STATUS QUO |
|  | Predicted change vs status quo | -\$26 |
|  | True change vs status quo | \$57 |
|  | Predicted direction matches truth | no |
|  | True wholesaler profit: status quo | \$385 |
|  | True wholesaler profit: naive | \$416 |
|  | True wholesaler profit: Stackelberg | \$443 |
|  | True retailer profit: status quo to Stackelberg | \$693 to \$779 |
|  | True volume: status quo to Stackelberg | 108 to 131 |

![C-Store 2 flow](outputs/screenshots/flow_cstore_2.png)
<!-- flows:end -->

## Mathematical formulation

**A. Lower level: retailer best response**

```math
p_{r,k}^* = \arg\max_{p_r \in \mathcal{G}_k} \Big[ \big(p_r - (p_w - a_{\text{off}}) + a_{\text{scan}}\,\mathbb{I}(p_r \le p_{\text{promo}})\big)\, D_{r,k}(p_r, \mathbf{x}_{k,t}) - \lambda_k \big(m_{r,k}(p_r) - \bar{m}_k\big)^2 \Big]
```

**Realised retail margin**

```math
m_{r,k}(p_r) = \frac{p_r - (p_w - a_{\text{off}}) + a_{\text{scan}}\,\mathbb{I}(p_r \le p_{\text{promo}})}{p_r}
```

**B. Upper level: wholesaler (leader)**

```math
\max_{p_w, a_{\text{off}}, a_{\text{scan}}} \sum_{k=1}^K \Big(p_w - c_w - a_{\text{off},k} - a_{\text{scan},k}\,\mathbb{I}(p_{r,k}^* \le p_{\text{promo}}) - \phi_{\text{div},k}\max(0, a_{\text{off},k} - \bar{a}_{\text{off}})\Big) D_{r,k}(p_{r,k}^*, \mathbf{x}_{k,t})
```

**Constraint 1: wholesaler margin floor**

```math
\frac{p_w - c_w - a_{\text{off},k} - a_{\text{scan},k}\,\mathbb{I}(p_{r,k}^* \le p_{\text{promo}})}{p_w} \ge m_{w,\min}
```

**Constraint 2: DMA channel parity (Robinson-Patman guardrail)**

```math
|p_{w,k} - p_{w,j}| \le \Delta_{\max} \quad \forall (k,j) \in \text{same DMA}
```

**Constraint 3: total trade spend budget**

```math
\sum_{k=1}^K \big(a_{\text{off},k} + a_{\text{scan},k}\,\mathbb{I}(p_{r,k}^* \le p_{\text{promo}})\big)\,D_{r,k}(p_{r,k}^*) \le B_{\text{trade}}
```

**C. Asymmetric error-correction pass-through**

```math
\Delta p_{r,k,t} = \alpha_k + \tau_k^+ \Delta p_{w,k,t}^+ + \tau_k^- \Delta p_{w,k,t}^- + \gamma_k \Delta a_{\text{scan},k,t} + \theta_k \big(p_{r,k,t-1} - \beta_k p_{w,k,t-1}\big) + \epsilon_{k,t}
```

**D. Consumer end demand**

```math
\log D_{r,k,t} = \mu_k + \eta_k \log p_{r,k,t} + \delta_k \mathbb{I}(p_{r,k,t} \le p_{\text{promo}}) + \mathbf{w}^\top \mathbf{x}_{k,t} + \varepsilon_{k,t}
```

### Parameter glossary

| Symbol | Meaning |
|---|---|
| $`p_w`$ | Wholesale invoice list price per unit (USD/unit). |
| $`c_w`$ | Wholesaler unit landed cost of goods sold (USD/unit). |
| $`p_r, p_{r,k}^*`$ | Retail shelf price and account k's profit-maximising shelf price (USD/unit). |
| $`p_{\text{promo}}`$ | Contracted retail promotional price ceiling that unlocks scan-back rebates (USD/unit). |
| $`\mathcal{G}_k`$ | Retailer k's discrete shelf price grid (.49, .79, .99 endings). |
| $`a_{\text{off},k}`$ | Off-invoice unit allowance deducted from the wholesale invoice (USD/unit). |
| $`a_{\text{scan},k}`$ | Scan-back rebate per unit scanned at or below p_promo (USD/unit). |
| $`\tau_k^+, \tau_k^-`$ | Asymmetric pass-through rates for wholesale price increases and cuts. |
| $`\theta_k, \beta_k`$ | Error-correction speed and long-run wholesale-to-retail markup factor. |
| $`\lambda_k, \bar{m}_k`$ | Retailer margin-target adherence penalty (USD) and target gross margin. |
| $`\phi_{\text{div},k}, \bar{a}_{\text{off}}`$ | Forward-buying / diverting penalty and its off-invoice threshold. |
| $`\eta_k, \delta_k`$ | Account-SKU own-price elasticity (< 0) and promotional display/feature lift. |
| $`\Delta_{\max}`$ | Maximum wholesale price spread between accounts in one DMA (USD/unit). |
| $`B_{\text{trade}}`$ | Total trade spend budget cap (USD per week). |
| $`m_{w,\min}`$ | Minimum wholesaler margin floor. |

## Modelling decisions and limits

- **Pass-through in the solver.** The retailer's response is the exact argmax over its price grid. The ECM
  estimates `tau+ / tau-` for diagnostics and the predict API; it does not override the argmax. A static best
  response cannot itself produce asymmetric pass-through.
- **Margin penalty scale.** `(m - m_bar)^2` is a small fraction and profit is in dollars, so `lambda_k` is set
  in dollars relative to each pair's baseline weekly profit.
- **Retailer parameters are inputs.** `lambda_k` and `m_bar_k` are taken as account planning inputs (here: the
  generator's values). Real data would need them estimated or negotiated.
- **Granularity.** `p_w`, `a_off`, `a_scan` and `p_promo` are per SKU-account. DMA parity applies to one SKU
  across the accounts of a DMA.
- **Constraints.** The margin floor is a mask. DMA parity is exact on the grid. The trade budget uses a
  Lagrange-multiplier bisection: the result is feasible under the planning model, not proven globally optimal.
- **Bounded prices.** `p_w` is searched between 0.88x and 1.15x list price.
- **Naive benchmark.** It assumes the retailer marks up net cost at its target margin and passes every
  received allowance to the shelf.
- **Forward-buying** drives shipments and the leakage metric. It enters the objective only through `phi_div`.
- **Synthetic data.** Results show that the method recovers planted behaviour. They are not evidence of the
  lift available on real accounts.

## Setup and run

Linux or WSL2 with an NVIDIA driver (CPU also works). `run_e2e.sh` creates the environment with `uv`
(`~/.venvs/dualprice`, override with `DUALPRICE_VENV`) and **deletes and regenerates `outputs/`**.

```bash
bash run_e2e.sh
# from Windows PowerShell, in this folder:
wsl -d Ubuntu-24.04 bash run_e2e.sh
```

Serve after a run:

```bash
source ~/.venvs/dualprice/bin/activate
python -m src.api.app                        # http://127.0.0.1:5000/apidocs/
streamlit run src/ui/streamlit_app.py        # http://127.0.0.1:8501
```

## API examples

```bash
curl http://127.0.0.1:5000/health

curl -X POST http://127.0.0.1:5000/api/v1/predict/demand-and-passthrough \
  -H 'Content-Type: application/json' \
  -d '{"sku":"SKU-001","account":"ACC-02","p_w":11.0,"a_off":0.0,"a_scan":1.0}'

curl -X POST http://127.0.0.1:5000/api/v1/optimize/bilevel \
  -H 'Content-Type: application/json' \
  -d '{"skus":["SKU-001","SKU-002"],"m_w_min":0.12,"delta_max":0.25,"phi_div":0.5,"B_trade":1000}'

curl -X POST http://127.0.0.1:5000/api/v1/simulate/trade-spend \
  -H 'Content-Type: application/json' \
  -d '{"skus":["SKU-001"],"points":11}'
```

The API has no authentication and binds to localhost. Add both authentication and a production server before
exposing it.

## Repository layout

| Path | Contents |
|---|---|
| `config/config.yaml` | Hyperparameters, solver grids, constraints, ports |
| `src/data`, `src/features` | Generator and features |
| `src/models` | ElasticityNet, XGBoost baseline, asymmetric ECM |
| `src/optimization` | Bi-level solver |
| `src/evaluation` | Backtester, end-to-end flows, model comparison and charts |
| `src/serving.py`, `src/api`, `src/ui` | Inference layer, Flask API, Streamlit UI |
| `src/formulas.py` | Equations and glossary used by this README, Swagger and the UI |
| `tests` | pytest suite and Playwright screenshot script |
| `presentation/` | Slide deck and its build script |

### `outputs/`

| Path | Artifact |
|---|---|
| `data/` | `panel.csv`, `pairs.csv` (with planted truth), `ground_truth.json` (not committed) |
| `models/` | `elasticity_net.pt`, `xgboost_demand.json`, `passthrough_ecm.pt`, parameter tables (not committed) |
| `metrics/` | `demand_metrics.json`, `ecm_metrics.json`, `policy_report.json`, `flow_examples.json`, `model_comparison.json`, policy CSVs |
| `plots/` | Reaction curve, trade-spend frontier and heatmap, policy waterfall (PNG, some HTML) |
| `feature_visualizations/` | Pass-through, shipment-vs-scan and elasticity charts |
| `screenshots/` | Six UI tabs, six end-to-end flows and Swagger |
| `logs/` | Pipeline, API and UI logs (not committed) |

## Charts

![Reaction curve](outputs/plots/stackelberg_reaction_curve.png)
![Frontier](outputs/plots/trade_spend_frontier.png)
![Heatmap](outputs/plots/trade_spend_heatmap.png)
![Policy comparison](outputs/plots/policy_comparison_waterfall.png)
![Pass-through](outputs/feature_visualizations/asymmetric_passthrough_by_channel.png)
![Forward-buying](outputs/feature_visualizations/shipment_vs_scan_diverting.png)
![Elasticity](outputs/feature_visualizations/price_elasticity_distribution.png)

## Screenshots

### Executive overview
![Tab 1](outputs/screenshots/tab1_executive_overview.png)
### Stackelberg simulator
![Tab 2](outputs/screenshots/tab2_stackelberg_simulator.png)
### Account diagnostics
![Tab 3](outputs/screenshots/tab3_account_diagnostics.png)
### Trade promotion planner
![Tab 4](outputs/screenshots/tab4_trade_promotion_planner.png)
### Math and telemetry
![Tab 5](outputs/screenshots/tab5_math_and_telemetry.png)
### End-to-end flow
![Tab 6](outputs/screenshots/tab6_end_to_end_flow.png)
### Swagger API docs
![Swagger](outputs/screenshots/swagger_apidocs.png)

## Presentation

The slide deck with the full flow, model comparisons, scenarios and glossary is in
[presentation/](presentation/README.md).

