# Cross-Promotion Lift and Substitution Modeling

Which promotions add category margin, and which only move shoppers from one shelf slot to another?
This engine learns who **substitutes** and who **complements** whom, estimates each cross effect with a
sign-constrained Bayesian demand model, and approves a promotion only when the posterior probability of a positive
net margin change is at least 0.80. All data is synthetic, with known ground truth, so every estimate can be checked.

## Contents

1. [Architecture](#1-architecture)
2. [End-to-end pipeline](#2-end-to-end-pipeline)
3. [Stage by stage](#3-stage-by-stage)
4. [Models](#4-models)
5. [Metrics and model comparison](#metrics-and-model-comparison)
6. [End-to-end flows](#end-to-end-flows)
7. [Setup, run and API](#setup-run-and-api)
8. [Screenshots](#screenshots)
9. [Mathematical formulation](#mathematical-formulation)

A slide version of this document is in [`presentation/`](presentation/README.md).

## 1. Architecture

### 1.1 System view

```mermaid
flowchart TB
  subgraph L1["Data layer"]
    D1[("skus.csv<br/>panel.csv")]
    D2[("baskets.csv")]
    D3[("ground_truth.npz<br/>scoring only")]
  end
  subgraph L2["Modelling layer (GPU when available)"]
    G["Graph builder<br/>PyTorch"]
    B["Bayesian model<br/>NumPyro / JAX"]
    R["Ridge and Poisson<br/>PyTorch"]
  end
  subgraph L3["Decision layer"]
    E["PromoEngine<br/>loads artifacts once"]
    O["Optimizer<br/>margin split and verdict"]
  end
  subgraph L4["Consumption layer"]
    API["Flask REST API<br/>Swagger UI"]
    UI["Streamlit workbench<br/>6 tabs"]
    REP["Reports, figures,<br/>flows, slide deck"]
  end
  D1 --> G
  D2 --> G
  G --> B
  G --> R
  D1 --> B
  D1 --> R
  B --> E
  G --> E
  E <--> O
  E --> API
  E --> UI
  E --> REP
  R --> REP
  D3 -.-> REP
```

The ground truth never reaches the graph builder or the models. It is read only to score them.

### 1.2 Modules and their responsibilities

```mermaid
flowchart LR
  U[utils.py<br/>config, logs, device] --> DG[data_generator.py]
  DG --> GB[graph_builder.py]
  GB --> CM[models/common.py<br/>panel tensors]
  CM --> BC[models/bayesian_cross_promo.py]
  CM --> BL[models/baselines.py]
  CM --> SV[serving.py]
  OP[optimizer.py] --> SV
  BC --> SV
  SV --> EV[evaluate.py]
  EV --> VZ[visualize.py]
  EV --> FL[flow.py]
  BL --> EV
  FL --> MC[model_comparison.py]
  SV --> AP[api/app.py]
  SV --> ST[ui/streamlit_app.py]
```

| Module | Reads | Writes |
|---|---|---|
| `src/data_generator.py` | `configs/config.yaml` | `outputs/data/` |
| `src/graph_builder.py` | catalog, baskets, panel | `graph.npz`, `graph_vif_diagnostics.json` |
| `src/models/bayesian_cross_promo.py` | panel, graph | `posterior.nc`, `posterior_draws.npz`, `convergence.json` |
| `src/models/baselines.py` | panel, graph | `baselines.npz` |
| `src/evaluate.py` | posterior, baselines, truth | `evaluation_report.*`, `promotion_roi.csv` |
| `src/visualize.py` | artifacts above | `feature_visualizations/`, `plots/` |
| `src/flow.py` | artifacts above | `flow_examples.json`, README flow section |
| `src/model_comparison.py` | artifacts above | `model_comparison.json`, README metrics section |
| `src/serving.py`, `src/optimizer.py` | posterior, graph, catalog | answers for API and app |

### 1.3 What happens on a request

```mermaid
sequenceDiagram
  participant C as Client
  participant A as Flask API
  participant E as PromoEngine
  participant O as Optimizer
  C->>A: POST /api/v1/simulate (SKUs, depth, weeks)
  A->>A: Validate with Pydantic
  alt invalid input or unknown SKU
    A-->>C: 400 or 404 with reason
  else valid
    A->>E: simulate(campaign, weeks)
    E->>O: 1,000 posterior draws + neighbour effects
    O-->>E: margin components per draw
    E-->>A: intervals, P(gain), verdict, affected SKUs
    A-->>C: 200 JSON
  end
```

The Streamlit app calls the same `PromoEngine` in process, so it gives the same answers without the API running.

## 2. End-to-end pipeline

```mermaid
flowchart LR
  S1["1. Data"] --> S2["2. Dual graph"] --> S3["3. Models"] --> S4["4. Holdout forecast"] --> S5["5. Campaign simulation"] --> S6["6. Decision"]
  S1 -.-> S3
  S6 --> OUT["API, app, reports"]
```

`./run_e2e.sh` runs these steps in order and stops at the first failure:

```mermaid
flowchart TD
  a[0. Environment: venv, packages, browser] --> b[1. GPU status]
  b --> c[2. Synthetic data]
  c --> d[3. Dual graph and VIF]
  d --> e[4. Train Bayesian model and baselines]
  e --> f[5. Evaluate, figures, flows, model comparison]
  f --> g[6. pytest]
  g --> h[7. API + app screenshots]
  h --> i[8. Verify every artifact and print summary]
```

## 3. Stage by stage

### Stage 1: Data

Question: *what was sold, at what price, and together with what?*

```mermaid
flowchart LR
  cat["Catalog<br/>60 SKUs, 6 categories,<br/>15 subcategories"] --> truth["True effects<br/>elasticity, substitutes,<br/>complements, residual"]
  cat --> cal["Promotion calendar<br/>156 weeks"]
  cal --> sales["Weekly unit sales<br/>Negative Binomial"]
  truth --> sales
  cal --> bask["60,000 receipt baskets"]
  truth --> bask
```

1. Build the catalog with fictional brands, prices, unit costs and a classic or premium segment.
2. Draw the true effects. SKUs in one subcategory cannibalize each other, half as strongly across segments.
   Each SKU gets a complement partner from a paired subcategory, for example tortilla chips and salsa.
3. Build the calendar: independent deals, category-wide events (more often in holiday weeks) and paired deals.
   Lead rival brands usually mirror each other, which makes promotion columns **collinear** on purpose.
4. Simulate sales, then baskets in which partners co-occur often and two brands of one subcategory rarely do.

`Promo` is discount depth divided by 25%, so a deeper discount causes a larger cross effect.

### Stage 2: Dual graph

Question: *which products compete, and which go together?*

```mermaid
flowchart TD
  att["SKU attributes and description"] --> emb["Embedding<br/>cosine similarity"]
  bas["Receipt baskets"] --> pmi["PMI and joint support"]
  emb --> sub{"Same subcategory,<br/>cosine > 0.45,<br/>PMI < 0.20?"}
  pmi --> sub
  pmi --> comp{"Different subcategory,<br/>PMI > 0.35,<br/>support >= 0.2%?"}
  sub -- yes --> S["S_i: top 5 substitutes"]
  comp -- yes --> C["C_i: top 5 complements"]
  S --> M["M_outside: every other pair"]
  C --> M
  S --> V["VIF before and after pruning"]
  C --> V
```

1. Embed each SKU from subcategory, category, segment, brand, price and hashed description words.
2. Compute PMI from the basket-by-SKU matrix. High PMI means "bought together more than chance".
3. Apply the two rules above and keep the top 5 of each.
4. Compare the variance inflation factor (VIF) of the promotion columns with all SKUs and with neighbours only.

### Stage 3: Models

Question: *how much does each promotion move each product?*

```mermaid
flowchart TD
  P["Weeks 1-124 + graph"] --> W["Warm start: ridge fit,<br/>SVD gives initial U and V"]
  W --> SVI["SVI, 6,000 steps<br/>fast approximate posterior"]
  SVI --> N["NUTS, 4 chains<br/>800 warm-up + 800 draws"]
  N --> CHK["Diagnostics<br/>R-hat, ESS, divergences"]
  N --> KEEP["1,000 posterior draws saved"]
  P --> RID["Ridge per SKU<br/>penalty chosen on the<br/>last 24 training weeks"]
  P --> POI["Poisson GLM per SKU"]
```

Demand for SKU `i` in week `t` is built from separate parts:

```mermaid
flowchart LR
  a["Baseline alpha_i"] --> L(("log expected<br/>units"))
  b["Own price<br/>beta_i x log price ratio"] --> L
  c["Cannibalization<br/>substitute effects <= 0"] --> L
  h["Halo<br/>complement effects >= 0"] --> L
  r["Residual<br/>low-rank, outside graph"] --> L
  x["Trend, season, holiday"] --> L
  L --> y["Negative Binomial<br/>units sold"]
```

The sign priors are the key step. When two rivals are usually promoted together, an unconstrained fit can say that
one promotion *raises* the other's sales. The prior rules that out.

### Stage 4: Holdout forecast

Question: *does it predict weeks it has not seen?*

```mermaid
flowchart LR
  T["Weeks 125-156"] --> K{"Promoted SKUs among<br/>the SKU and its neighbours"}
  K -- 0 --> n[No promotion]
  K -- 1 --> s[Solo promotion]
  K -- "2 or more" --> c[Co-promotion]
  n --> m["RMSE, MAE, WAPE<br/>per model"]
  s --> m
  c --> m
```

Co-promotion weeks are the hard case, because several effects act at once.

### Stage 5: Campaign simulation

Question: *what happens to category margin?*

```mermaid
flowchart TD
  in["Campaign: SKUs, depths, weeks"] --> base["Baseline units, no promotion"]
  in --> promo["Units with the campaign"]
  base --> d["Difference for every SKU,<br/>for every posterior draw"]
  promo --> d
  d --> i["+ Incremental units margin"]
  d --> su["- Discount subsidy"]
  d --> ca["- Cannibalization"]
  d --> ha["+ Halo"]
  d --> sp["+/- Residual spillover"]
  i --> net["Net category margin change"]
  su --> net
  ca --> net
  ha --> net
  sp --> net
```

1. Baseline is a planning week: no season or holiday effect, trend at the end of training.
2. Effects run over every SKU whose neighbourhood **contains** a promoted SKU, because neighbourhoods are not symmetric.
3. A SKU hit by several channels has its change split exactly, so the components always add up.

### Stage 6: Decision

Question: *should the promotion run?*

```mermaid
flowchart TD
  p{"P(net gain > 0) >= 0.80?"}
  p -- yes --> A["APPROVE"]
  p -- no --> R["REJECT (CANNIBALIZATION TRAP)"]
  R --> w{"Which loses more?"}
  w -- "substitutes" --> c["Reason: cannibalization"]
  w -- "promoted SKUs themselves<br/>(subsidy minus extra margin)" --> s["Reason: discount subsidy"]
  A --> rank["Rank by expected margin - 0.5 x SD"]
  R --> rank
  rank --> fw["Flag False Winners: own units +15% or more,<br/>category margin down"]
```

## 4. Models

```mermaid
flowchart LR
  P["Single-SKU Poisson<br/>own price only"] -- "add neighbour promotions" --> R["Unconstrained ridge<br/>any sign"]
  R -- "add sign priors, joint fit,<br/>low-rank term, uncertainty" --> B["Sign-constrained Bayesian"]
```

| | Single-SKU Poisson | Unconstrained ridge | Sign-constrained Bayesian |
|---|---|---|---|
| Fitted | One product at a time | One product at a time | All products jointly |
| Target | Units | log(units + 1) | Units, Negative Binomial |
| Cross effects | None | Graph neighbours | Graph neighbours + low-rank residual |
| Sign of effects | Not applicable | Unrestricted | Fixed by priors |
| Uncertainty | No | No | Posterior draws |
| Approval rule | Expected gain > 0 | Expected gain > 0 | P(gain) >= 0.80 |
| Code | `models/baselines.py` | `models/baselines.py` | `models/bayesian_cross_promo.py` |

**Single-SKU Poisson** is the usual "lift per product" analysis. It cannot see that extra units came from a rival,
or that a promotion sold more of a partner product.

**Unconstrained ridge** sees neighbours, on the same graph as the Bayesian model, so the comparison isolates the
effect of the constraints and joint fitting. With collinear promotions it assigns some effects the wrong sign, which
turns a loss into an apparent gain.

**Sign-constrained Bayesian** shares information across products through hierarchical priors, keeps every effect in
its economically possible direction, and returns a distribution instead of one number. SVI and NUTS are two ways of
fitting this one model: SVI is used as a fast start, NUTS for the final posterior.

<!-- results:start -->
## Metrics and model comparison

Generated by `python -m src.model_comparison --update-readme` from `outputs/metrics/`. Training used weeks 1-124; the holdout is the remaining weeks. GPU training is not bit-for-bit repeatable, so a rerun can move the last digits.

### Metric definitions

| Metric | Meaning | Better |
|---|---|---|
| RMSE / MAE | Typical size of a unit forecast error; RMSE punishes large misses more | Lower |
| WAPE | Total absolute error as a share of total units | Lower |
| Precision / recall | Share of learned edges that are real / share of real edges found | Higher |
| VIF | How much collinearity inflates the variance of a coefficient | Lower |
| R-hat / ESS / divergences | Sampler health checks | Near 1 / high / zero |
| R² | Share of variation in true effects that the estimates explain; negative is worse than guessing the average | Higher |
| Sign accuracy | Share of true effects given the right direction | Higher |
| Profit MAE | Error of predicted weekly net margin change per campaign | Lower |
| True margin captured | Real margin earned by running exactly the approved campaigns | Higher |

### Stage 2: graph quality

| Edge type | Learned | True | Precision | Recall |
|---|---|---|---|---|
| Substitute | 192 | 208 | 100% | 92% |
| Complement | 164 | 100 | 61% | 100% |

| VIF of promotion columns | Mean | Median | 95th percentile | Maximum |
|---|---|---|---|---|
| All other SKUs | 10.6 | 4.7 | 53.0 | 68.9 |
| Graph neighbours only | 2.9 | 1.3 | 8.9 | 24.0 |

Pruning to neighbours removes most of the collinearity. Missed substitute edges count as zero effect; false complement edges get a small positive effect, so halo totals lean optimistic.

### Stage 3: convergence and effect recovery

| Device | SVI | NUTS | Max R-hat | Min ESS | Divergences |
|---|---|---|---|---|---|
| NVIDIA GeForce RTX 3090 | 27.4 s | 190.8 s | 1.01 | 1145.0 | 0 |

| Model | Effect | R² all edges | R² matched | Correlation | RMSE | Sign accuracy | Wrong signs |
|---|---|---|---|---|---|---|---|
| Bayesian | Substitute | 0.01 | 0.38 | 0.70 | 0.059 | 92.3% | 0 of 192 |
| Bayesian | Complement | 0.57 | -0.39 | 0.64 | 0.049 | 100.0% | 0 of 164 |
| Ridge | Substitute | -1.99 | -1.73 | 0.59 | 0.103 | 76.9% | 32 of 192 |
| Ridge | Complement | 0.18 | -1.68 | 0.60 | 0.068 | 97.0% | 26 of 164 |

*All edges* counts a missed or false edge as an error; *matched* uses edges that are both true and learned. Ridge puts 58 of 356 learned effects on the wrong side of zero. The Bayesian model puts 0, but that is guaranteed by its priors: the real evidence is its lower RMSE. Own-price elasticity: R² 0.79, RMSE 0.205.

![Parameter recovery](outputs/plots/parameter_recovery_comparison.png)

### Stage 4: holdout forecast

| RMSE / MAE / WAPE | Bayesian | Ridge | Poisson |
|---|---|---|---|
| All weeks | 29.79 / 20.53 / 18.8% | 31.85 / 21.65 / 19.8% | 39.78 / 25.96 / 23.8% |
| No promotion | 23.53 / 17.19 / 18.3% | 24.42 / 17.73 / 18.9% | 25.01 / 18.10 / 19.3% |
| Solo promotion | 27.99 / 19.90 / 17.8% | 31.05 / 21.83 / 19.6% | 35.57 / 24.72 / 22.2% |
| Co-promotion | 36.44 / 24.67 / 19.8% | 38.86 / 25.85 / 20.8% | 53.46 / 35.48 / 28.5% |

The gap to Poisson is widest in co-promotion weeks, because a model without cross effects cannot explain demand that moves between products.

### Stage 5: campaign profit

Every SKU is promoted alone at each candidate depth: 240 campaigns, the same set for all models.

| Measure | Bayesian | Ridge | Poisson |
|---|---|---|---|
| Profit MAE | 25.9 | 40.5 | 68.8 |
| Correlation with true profit | 0.978 | 0.930 | 0.874 |
| Right sign of profit | 93.8% | 88.8% | 81.7% |

### Stage 6: decisions

46 campaigns are truly profitable, worth 1,313 per week if exactly those ran.

| Rule | Approved | Profitable | Loss-making | Missed | True margin captured |
|---|---|---|---|---|---|
| Bayesian, P(gain) >= 0.80 | 28 | 24 | 4 | 22 | 725 |
| Bayesian, expected gain > 0 | 47 | 39 | 8 | 7 | 1,013 |
| Ridge, expected gain > 0 | 53 | 36 | 17 | 10 | 430 |
| Poisson, expected gain > 0 | 4 | 3 | 1 | 43 | -40 |

* **Poisson** sees no halo or cannibalization, so it misses most profitable campaigns.
* **Ridge** approves many loss-makers. Its wrong-signed effects, which can make a loss look like a gain, are a likely cause.
* **The 0.80 threshold** trades profit for safety: fewer loss-makers, but less margin captured than the expected-gain rule. It is a business risk setting, not a statistical result.

### Scenario level

| Scenario | Campaign | Truth | Bayesian | Ridge | Poisson |
|---|---|---|---|---|---|
| Approve 1 | Green Valley Pretzels at 40% off | +112 | +163 | +183 | -34 |
| Approve 2 | Harbor Lane Pretzels at 40% off | +72 | +93 | +113 | -62 |
| Cannibal 1 | Harbor Lane Soda at 10% off | -156 | -168 | -170 | -65 |
| Cannibal 2 | Blue Mesa Domestic Lager at 10% off | -113 | -131 | -141 | -81 |
| Subsidy 1 | Red Fox Domestic Lager at 10% off | -115 | -112 | -104 | -86 |
| Subsidy 2 | Casa Verde Avocados at 10% off | -29 | -39 | -53 | -42 |
| Multi 1 | Harbor Lane Soda at 25% off + Northpeak Soda at 25% off | -740 | -698 | -703 | -305 |
| Multi 2 | Green Valley Pretzels at 25% off + Red Fox Domestic Lager at 25% off | -281 | -243 | -220 | -247 |

### What these results do not show

* The data is synthetic and its generator matches the model's structure, which favours the Bayesian model.
* Single cross effects are noisy. Read them with their intervals.
* Stockpiling, pull-forward, competitor prices, store differences and price endogeneity are not modelled.
* GPU is used but not needed at this size; no CPU/GPU speed comparison was made.

<!-- results:end -->

<!-- flows:start -->
## End-to-end flows

Generated by `python -m src.flow --update-readme`; the same numbers appear in the **End-to-End Flow** tab and in `outputs/metrics/flow_examples.json`. Margins are weekly, in currency units. Examples are chosen from model estimates only; ground truth is used afterwards to check each decision. The selection rules pick the clearest cases, so agreement on these examples is higher than across all promotions (see the last row of the overall table).

```mermaid
flowchart LR
  s1["1. Data"] --> s2["2. Dual graph"] --> s3["3. Bayesian model"] --> s4["4. Holdout forecast"] --> s5["5. Campaign simulation"] --> s6["6. Decision"]
```

### Overall metrics by stage

| Stage | Metric | Value |
|---|---|---|
| 1. Data | SKUs / weeks / receipts | 60 / 156 / 60,000 |
| 1. Data | Share of SKU-weeks on promotion | 19.3% |
| 2. Dual graph | Substitute edges: precision / recall | 100% / 92% |
| 2. Dual graph | Complement edges: precision / recall | 61% / 100% |
| 2. Dual graph | Max VIF, all promos then neighbours | 68.9 then 24.0 |
| 3. Bayesian model | Max R-hat / min ESS / divergences | 1.01 / 1145.0 / 0 |
| 3. Bayesian model | Price elasticity R² / RMSE | 0.79 / 0.205 |
| 3. Bayesian model | Substitute effects, sign accuracy: Bayesian / ridge | 92.3% / 76.9% |
| 3. Bayesian model | Substitute effects, RMSE: Bayesian / ridge | 0.059 / 0.103 |
| 3. Bayesian model | Complement effects, sign accuracy: Bayesian / ridge | 100.0% / 97.0% |
| 3. Bayesian model | Complement effects, RMSE: Bayesian / ridge | 0.049 / 0.068 |
| 4. Holdout forecast | Holdout RMSE, all weeks: Bayesian / ridge / Poisson | 29.79 / 31.85 / 39.78 |
| 4. Holdout forecast | Holdout RMSE, solo-promo: Bayesian / ridge / Poisson | 27.99 / 31.05 / 35.57 |
| 4. Holdout forecast | Holdout RMSE, co-promo: Bayesian / ridge / Poisson | 36.44 / 38.86 / 53.46 |
| 5. Campaign simulation | Single-SKU promotions simulated (best depth each) | 60 |
| 5. Campaign simulation | Expected net margin: MAE / correlation vs truth | 13.8 / 0.901 |
| 6. Decision | Approved / rejected for cannibalization / rejected for subsidy | 9 / 38 / 13 |
| 6. Decision | Approvals that are truly profitable | 8 of 9 |
| 6. Decision | Profitable promotions rejected | 6 of 14 |
| 6. Decision | Decisions that agree with ground truth | 88% |

### All examples

| Flow | Campaign | Expected net margin | P(>0) | Verdict | Truth | Agrees |
|---|---|---|---|---|---|---|
| Approved promotion | Green Valley Pretzels at 40% off | +162.7 | 1.00 | APPROVE | +112.3 | yes |
| Approved promotion | Harbor Lane Pretzels at 40% off | +92.6 | 0.99 | APPROVE | +71.7 | yes |
| Cannibalization trap | Harbor Lane Soda at 10% off | -168.4 | 0.00 | REJECT (CANNIBALIZATION TRAP) | -155.6 | yes |
| Cannibalization trap | Blue Mesa Domestic Lager at 10% off | -130.6 | 0.00 | REJECT (CANNIBALIZATION TRAP) | -113.3 | yes |
| Discount-subsidy rejection | Red Fox Domestic Lager at 10% off | -111.7 | 0.00 | REJECT (CANNIBALIZATION TRAP) | -115.1 | yes |
| Discount-subsidy rejection | Casa Verde Avocados at 10% off | -39.3 | 0.00 | REJECT (CANNIBALIZATION TRAP) | -29.1 | yes |
| Multi-SKU campaign | Harbor Lane Soda at 25% off + Northpeak Soda at 25% off | -698.1 | 0.00 | REJECT (CANNIBALIZATION TRAP) | -739.6 | yes |
| Multi-SKU campaign | Green Valley Pretzels at 25% off + Red Fox Domestic Lager at 25% off | -242.7 | 0.00 | REJECT (CANNIBALIZATION TRAP) | -281.0 | yes |

### Flow: approved promotion

Selection rule: the two highest risk-adjusted scores among approved single-SKU promotions.

#### Example 1: Green Valley Pretzels at 40% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>3 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 0 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Bayesian"]
  s5["5. Campaign simulation<br/>expected net margin +163 per week"]
  s6["6. Decision<br/>APPROVE"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 30 of 124 training weeks; mean units in promotion versus regular weeks were 97 vs 50.
2. **Graph:** 3 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -2.21 (-2.57 to -1.88) vs -2.18; cross-effect error on these links is 0.017.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 20.5 / 15.1 / 18.0%, against 20.8 / 15.3 / 18.2% for ridge.
5. **Simulation (weekly margin):** incremental +46.1, subsidy -76.9, cannibalization -22.3, halo +216.5; net +162.7 (+87.9 to +245.7).
6. **Decision:** approved (P(gain) = 1.00). Under the true parameters the net change is +112.3, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Green Valley Pretzels: regular price / unit cost | 3.95 / 1.92 |
| Green Valley Pretzels: promo weeks in training | 30 of 124 |
| Green Valley Pretzels: mean units, promo vs regular weeks | 97 vs 50 |
| Green Valley Pretzels: receipts containing it | 1,743 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Green Valley Pretzels: substitutes / complements | 2 / 1 |
| Green Valley Pretzels: SKUs it can affect | 3 |
| Green Valley Pretzels: neighbour precision / recall vs truth | 100% / 100% |
| Green Valley Pretzels: max VIF, all promos then neighbours | 68.9 then 5.1 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Green Valley Pretzels: price elasticity, estimate (90%) vs truth | -2.21 (-2.57 to -1.88) vs -2.18 |
| Green Valley Pretzels: mean cannibalization it causes, estimate vs truth (2 links) | -0.108 vs -0.126 |
| Green Valley Pretzels: mean halo it causes, estimate vs truth (1 links) | 0.199 vs 0.186 |
| Cross-effect MAE on these links | 0.017 |
| Wrong-sign links: Bayesian / ridge | 0 / 0 |
| Worst R-hat of these parameters | 1.00 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 4 |
| Bayesian: RMSE / MAE / WAPE | 20.5 / 15.1 / 18.0% |
| Ridge: RMSE / MAE / WAPE | 20.8 / 15.3 / 18.2% |
| Poisson: RMSE / MAE / WAPE | 23.1 / 17.5 / 20.8% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +46.1 |
| Margin: discount subsidy | -76.9 |
| Margin: cannibalization | -22.3 |
| Margin: halo | +216.5 |
| Margin: residual spillover | -0.8 |
| Net margin change per week (90%) | +162.7 (+87.9 to +245.7) |
| Promoted unit lift | 211% |
| Units: promoted / cannibalized / halo | +102 / -20 / +52 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 1.00 (threshold 0.80) |
| Verdict | APPROVE |
| Main reason if rejected | not applicable |
| Net margin change under ground truth | +112.3 |
| Decision agrees with ground truth | yes |

</details>

![Approve 1](outputs/screenshots/flow_approve_1.png)

#### Example 2: Harbor Lane Pretzels at 40% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>4 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 1 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Bayesian"]
  s5["5. Campaign simulation<br/>expected net margin +93 per week"]
  s6["6. Decision<br/>APPROVE"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 29 of 124 training weeks; mean units in promotion versus regular weeks were 86 vs 58.
2. **Graph:** 4 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -1.74 (-2.18 to -1.34) vs -1.78; cross-effect error on these links is 0.040.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 21.4 / 15.7 / 16.9%, against 23.3 / 16.6 / 17.9% for ridge.
5. **Simulation (weekly margin):** incremental +12.7, subsidy -65.7, cannibalization -33.1, halo +179.3; net +92.6 (+29.4 to +157.7).
6. **Decision:** approved (P(gain) = 0.99). Under the true parameters the net change is +71.7, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Harbor Lane Pretzels: regular price / unit cost | 3.02 / 1.65 |
| Harbor Lane Pretzels: promo weeks in training | 29 of 124 |
| Harbor Lane Pretzels: mean units, promo vs regular weeks | 86 vs 58 |
| Harbor Lane Pretzels: receipts containing it | 2,201 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Harbor Lane Pretzels: substitutes / complements | 2 / 2 |
| Harbor Lane Pretzels: SKUs it can affect | 4 |
| Harbor Lane Pretzels: neighbour precision / recall vs truth | 100% / 100% |
| Harbor Lane Pretzels: max VIF, all promos then neighbours | 68.9 then 5.0 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Harbor Lane Pretzels: price elasticity, estimate (90%) vs truth | -1.74 (-2.18 to -1.34) vs -1.78 |
| Harbor Lane Pretzels: mean cannibalization it causes, estimate vs truth (2 links) | -0.154 vs -0.200 |
| Harbor Lane Pretzels: mean halo it causes, estimate vs truth (2 links) | 0.148 vs 0.151 |
| Cross-effect MAE on these links | 0.040 |
| Wrong-sign links: Bayesian / ridge | 0 / 1 |
| Worst R-hat of these parameters | 1.00 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 5 |
| Bayesian: RMSE / MAE / WAPE | 21.4 / 15.7 / 16.9% |
| Ridge: RMSE / MAE / WAPE | 23.3 / 16.6 / 17.9% |
| Poisson: RMSE / MAE / WAPE | 25.0 / 17.7 / 19.2% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +12.7 |
| Margin: discount subsidy | -65.7 |
| Margin: cannibalization | -33.1 |
| Margin: halo | +179.3 |
| Margin: residual spillover | -0.7 |
| Net margin change per week (90%) | +92.6 (+29.4 to +157.7) |
| Promoted unit lift | 145% |
| Units: promoted / cannibalized / halo | +79 / -28 / +54 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 0.99 (threshold 0.80) |
| Verdict | APPROVE |
| Main reason if rejected | not applicable |
| Net margin change under ground truth | +71.7 |
| Decision agrees with ground truth | yes |

</details>

![Approve 2](outputs/screenshots/flow_approve_2.png)

### Flow: cannibalization trap

Selection rule: the two largest expected losses where cannibalization is the main driver.

#### Example 1: Harbor Lane Soda at 10% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>6 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 0 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Bayesian"]
  s5["5. Campaign simulation<br/>expected net margin -168 per week"]
  s6["6. Decision<br/>REJECT (CANNIBALIZATION TRAP), mainly cannibalization"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 16 of 124 training weeks; mean units in promotion versus regular weeks were 294 vs 176.
2. **Graph:** 6 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -1.86 (-2.13 to -1.56) vs -1.68; cross-effect error on these links is 0.069.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 38.4 / 28.8 / 17.7%, against 41.6 / 30.7 / 18.9% for ridge.
5. **Simulation (weekly margin):** incremental +94.8, subsidy -143.7, cannibalization -132.3, halo +12.7; net -168.4 (-208.4 to -130.2).
6. **Decision:** rejected, mainly because of the cannibalization (P(gain) = 0.00). Under the true parameters the net change is -155.6, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Harbor Lane Soda: regular price / unit cost | 7.96 / 4.74 |
| Harbor Lane Soda: promo weeks in training | 16 of 124 |
| Harbor Lane Soda: mean units, promo vs regular weeks | 294 vs 176 |
| Harbor Lane Soda: receipts containing it | 4,104 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Harbor Lane Soda: substitutes / complements | 5 / 1 |
| Harbor Lane Soda: SKUs it can affect | 6 |
| Harbor Lane Soda: neighbour precision / recall vs truth | 100% / 100% |
| Harbor Lane Soda: max VIF, all promos then neighbours | 68.9 then 5.0 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Harbor Lane Soda: price elasticity, estimate (90%) vs truth | -1.86 (-2.13 to -1.56) vs -1.68 |
| Harbor Lane Soda: mean cannibalization it causes, estimate vs truth (5 links) | -0.159 vs -0.125 |
| Harbor Lane Soda: mean halo it causes, estimate vs truth (1 links) | 0.122 vs 0.181 |
| Cross-effect MAE on these links | 0.069 |
| Wrong-sign links: Bayesian / ridge | 0 / 0 |
| Worst R-hat of these parameters | 1.00 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 7 |
| Bayesian: RMSE / MAE / WAPE | 38.4 / 28.8 / 17.7% |
| Ridge: RMSE / MAE / WAPE | 41.6 / 30.7 / 18.9% |
| Poisson: RMSE / MAE / WAPE | 44.9 / 33.6 / 20.7% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +94.8 |
| Margin: discount subsidy | -143.7 |
| Margin: cannibalization | -132.3 |
| Margin: halo | +12.7 |
| Margin: residual spillover | +0.3 |
| Net margin change per week (90%) | -168.4 (-208.4 to -130.2) |
| Promoted unit lift | 22% |
| Units: promoted / cannibalized / halo | +39 / -41 / +5 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 0.00 (threshold 0.80) |
| Verdict | REJECT (CANNIBALIZATION TRAP) |
| Main reason if rejected | cannibalization |
| Net margin change under ground truth | -155.6 |
| Decision agrees with ground truth | yes |

</details>

![Cannibal 1](outputs/screenshots/flow_cannibal_1.png)

#### Example 2: Blue Mesa Domestic Lager at 10% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>4 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 1 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Bayesian"]
  s5["5. Campaign simulation<br/>expected net margin -131 per week"]
  s6["6. Decision<br/>REJECT (CANNIBALIZATION TRAP), mainly cannibalization"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 29 of 124 training weeks; mean units in promotion versus regular weeks were 135 vs 93.
2. **Graph:** 4 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -1.40 (-1.74 to -1.10) vs -1.62; cross-effect error on these links is 0.017.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 25.3 / 19.0 / 16.7%, against 26.8 / 19.4 / 17.1% for ridge.
5. **Simulation (weekly margin):** incremental +33.3, subsidy -98.7, cannibalization -69.6, halo +4.1; net -130.6 (-162.8 to -99.3).
6. **Decision:** rejected, mainly because of the cannibalization (P(gain) = 0.00). Under the true parameters the net change is -113.3, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Blue Mesa Domestic Lager: regular price / unit cost | 11.07 / 7.62 |
| Blue Mesa Domestic Lager: promo weeks in training | 29 of 124 |
| Blue Mesa Domestic Lager: mean units, promo vs regular weeks | 135 vs 93 |
| Blue Mesa Domestic Lager: receipts containing it | 2,078 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Blue Mesa Domestic Lager: substitutes / complements | 3 / 1 |
| Blue Mesa Domestic Lager: SKUs it can affect | 4 |
| Blue Mesa Domestic Lager: neighbour precision / recall vs truth | 100% / 100% |
| Blue Mesa Domestic Lager: max VIF, all promos then neighbours | 68.9 then 4.0 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Blue Mesa Domestic Lager: price elasticity, estimate (90%) vs truth | -1.40 (-1.74 to -1.10) vs -1.62 |
| Blue Mesa Domestic Lager: mean cannibalization it causes, estimate vs truth (3 links) | -0.113 vs -0.119 |
| Blue Mesa Domestic Lager: mean halo it causes, estimate vs truth (1 links) | 0.135 vs 0.125 |
| Cross-effect MAE on these links | 0.017 |
| Wrong-sign links: Bayesian / ridge | 0 / 1 |
| Worst R-hat of these parameters | 1.01 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 5 |
| Bayesian: RMSE / MAE / WAPE | 25.3 / 19.0 / 16.7% |
| Ridge: RMSE / MAE / WAPE | 26.8 / 19.4 / 17.1% |
| Poisson: RMSE / MAE / WAPE | 29.8 / 22.6 / 19.8% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +33.3 |
| Margin: discount subsidy | -98.7 |
| Margin: cannibalization | -69.6 |
| Margin: halo | +4.1 |
| Margin: residual spillover | +0.3 |
| Net margin change per week (90%) | -130.6 (-162.8 to -99.3) |
| Promoted unit lift | 16% |
| Units: promoted / cannibalized / halo | +14 / -16 / +3 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 0.00 (threshold 0.80) |
| Verdict | REJECT (CANNIBALIZATION TRAP) |
| Main reason if rejected | cannibalization |
| Net margin change under ground truth | -113.3 |
| Decision agrees with ground truth | yes |

</details>

![Cannibal 2](outputs/screenshots/flow_cannibal_2.png)

### Flow: discount-subsidy rejection

Selection rule: the two largest expected losses where the discount subsidy is the main driver.

#### Example 1: Red Fox Domestic Lager at 10% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>4 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 0 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Bayesian"]
  s5["5. Campaign simulation<br/>expected net margin -112 per week"]
  s6["6. Decision<br/>REJECT (CANNIBALIZATION TRAP), mainly discount subsidy"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 15 of 124 training weeks; mean units in promotion versus regular weeks were 174 vs 140.
2. **Graph:** 4 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -0.90 (-1.25 to -0.54) vs -1.10; cross-effect error on these links is 0.035.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 24.7 / 18.4 / 16.4%, against 26.0 / 18.6 / 16.6% for ridge.
5. **Simulation (weekly margin):** incremental +45.3, subsidy -117.9, cannibalization -46.9, halo +7.5; net -111.7 (-145.5 to -80.4).
6. **Decision:** rejected, mainly because of the discount subsidy (P(gain) = 0.00). Under the true parameters the net change is -115.1, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Red Fox Domestic Lager: regular price / unit cost | 8.57 / 4.40 |
| Red Fox Domestic Lager: promo weeks in training | 15 of 124 |
| Red Fox Domestic Lager: mean units, promo vs regular weeks | 174 vs 140 |
| Red Fox Domestic Lager: receipts containing it | 3,098 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Red Fox Domestic Lager: substitutes / complements | 3 / 1 |
| Red Fox Domestic Lager: SKUs it can affect | 4 |
| Red Fox Domestic Lager: neighbour precision / recall vs truth | 100% / 100% |
| Red Fox Domestic Lager: max VIF, all promos then neighbours | 68.9 then 4.0 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Red Fox Domestic Lager: price elasticity, estimate (90%) vs truth | -0.90 (-1.25 to -0.54) vs -1.10 |
| Red Fox Domestic Lager: mean cannibalization it causes, estimate vs truth (3 links) | -0.100 vs -0.100 |
| Red Fox Domestic Lager: mean halo it causes, estimate vs truth (1 links) | 0.183 vs 0.219 |
| Cross-effect MAE on these links | 0.035 |
| Wrong-sign links: Bayesian / ridge | 0 / 0 |
| Worst R-hat of these parameters | 1.00 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 5 |
| Bayesian: RMSE / MAE / WAPE | 24.7 / 18.4 / 16.4% |
| Ridge: RMSE / MAE / WAPE | 26.0 / 18.6 / 16.6% |
| Poisson: RMSE / MAE / WAPE | 29.1 / 21.8 / 19.5% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +45.3 |
| Margin: discount subsidy | -117.9 |
| Margin: cannibalization | -46.9 |
| Margin: halo | +7.5 |
| Margin: residual spillover | +0.3 |
| Net margin change per week (90%) | -111.7 (-145.5 to -80.4) |
| Promoted unit lift | 10% |
| Units: promoted / cannibalized / halo | +14 / -13 / +4 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 0.00 (threshold 0.80) |
| Verdict | REJECT (CANNIBALIZATION TRAP) |
| Main reason if rejected | discount subsidy |
| Net margin change under ground truth | -115.1 |
| Decision agrees with ground truth | yes |

</details>

![Subsidy 1](outputs/screenshots/flow_subsidy_1.png)

#### Example 2: Casa Verde Avocados at 10% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>5 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 2 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Ridge"]
  s5["5. Campaign simulation<br/>expected net margin -39 per week"]
  s6["6. Decision<br/>REJECT (CANNIBALIZATION TRAP), mainly discount subsidy"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 27 of 124 training weeks; mean units in promotion versus regular weeks were 132 vs 113.
2. **Graph:** 5 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -0.87 (-1.23 to -0.55) vs -0.97; cross-effect error on these links is 0.031.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 24.5 / 17.0 / 19.3%, against 24.4 / 17.1 / 19.5% for ridge.
5. **Simulation (weekly margin):** incremental +12.4, subsidy -50.7, cannibalization -9.1, halo +8.6; net -39.3 (-49.7 to -28.4).
6. **Decision:** rejected, mainly because of the discount subsidy (P(gain) = 0.00). Under the true parameters the net change is -29.1, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Casa Verde Avocados: regular price / unit cost | 4.65 / 3.00 |
| Casa Verde Avocados: promo weeks in training | 27 of 124 |
| Casa Verde Avocados: mean units, promo vs regular weeks | 132 vs 113 |
| Casa Verde Avocados: receipts containing it | 3,102 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Casa Verde Avocados: substitutes / complements | 2 / 3 |
| Casa Verde Avocados: SKUs it can affect | 5 |
| Casa Verde Avocados: neighbour precision / recall vs truth | 60% / 100% |
| Casa Verde Avocados: max VIF, all promos then neighbours | 68.9 then 4.0 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Casa Verde Avocados: price elasticity, estimate (90%) vs truth | -0.87 (-1.23 to -0.55) vs -0.97 |
| Casa Verde Avocados: mean cannibalization it causes, estimate vs truth (2 links) | -0.139 vs -0.091 |
| Casa Verde Avocados: mean halo it causes, estimate vs truth (3 links) | 0.050 vs 0.031 |
| Cross-effect MAE on these links | 0.031 |
| Wrong-sign links: Bayesian / ridge | 0 / 2 |
| Worst R-hat of these parameters | 1.00 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 6 |
| Bayesian: RMSE / MAE / WAPE | 24.5 / 17.0 / 19.3% |
| Ridge: RMSE / MAE / WAPE | 24.4 / 17.1 / 19.5% |
| Poisson: RMSE / MAE / WAPE | 28.1 / 19.6 / 22.2% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +12.4 |
| Margin: discount subsidy | -50.7 |
| Margin: cannibalization | -9.1 |
| Margin: halo | +8.6 |
| Margin: residual spillover | -0.5 |
| Net margin change per week (90%) | -39.3 (-49.7 to -28.4) |
| Promoted unit lift | 10% |
| Units: promoted / cannibalized / halo | +10 / -6 / +6 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 0.00 (threshold 0.80) |
| Verdict | REJECT (CANNIBALIZATION TRAP) |
| Main reason if rejected | discount subsidy |
| Net margin change under ground truth | -29.1 |
| Decision agrees with ground truth | yes |

</details>

![Subsidy 2](outputs/screenshots/flow_subsidy_2.png)

### Flow: multi-sku campaign

Selection rule: rival brands promoted together, and a complement bundle, both at 25%.

#### Example 1: Harbor Lane Soda at 25% off + Northpeak Soda at 25% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>12 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 0 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Bayesian"]
  s5["5. Campaign simulation<br/>expected net margin -698 per week"]
  s6["6. Decision<br/>REJECT (CANNIBALIZATION TRAP), mainly discount subsidy"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 16 of 124 and 12 of 124 training weeks; mean units in promotion versus regular weeks were 294 vs 176 and 249 vs 116.
2. **Graph:** 6 and 6 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -1.86 (-2.13 to -1.56) vs -1.68 and -2.40 (-2.71 to -2.13) vs -2.02; cross-effect error on these links is 0.055.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 37.5 / 28.4 / 17.8%, against 40.8 / 30.4 / 19.1% for ridge.
5. **Simulation (weekly margin):** incremental +213.6, subsidy -596.1, cannibalization -380.3, halo +63.4; net -698.1 (-799.3 to -589.8).
6. **Decision:** rejected, mainly because of the discount subsidy (P(gain) = 0.00). Under the true parameters the net change is -739.6, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Harbor Lane Soda: regular price / unit cost | 7.96 / 4.74 |
| Harbor Lane Soda: promo weeks in training | 16 of 124 |
| Harbor Lane Soda: mean units, promo vs regular weeks | 294 vs 176 |
| Harbor Lane Soda: receipts containing it | 4,104 |
| Northpeak Soda: regular price / unit cost | 7.79 / 4.15 |
| Northpeak Soda: promo weeks in training | 12 of 124 |
| Northpeak Soda: mean units, promo vs regular weeks | 249 vs 116 |
| Northpeak Soda: receipts containing it | 2,883 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Harbor Lane Soda: substitutes / complements | 5 / 1 |
| Harbor Lane Soda: SKUs it can affect | 6 |
| Harbor Lane Soda: neighbour precision / recall vs truth | 100% / 100% |
| Harbor Lane Soda: max VIF, all promos then neighbours | 68.9 then 5.0 |
| Northpeak Soda: substitutes / complements | 5 / 1 |
| Northpeak Soda: SKUs it can affect | 6 |
| Northpeak Soda: neighbour precision / recall vs truth | 100% / 100% |
| Northpeak Soda: max VIF, all promos then neighbours | 68.9 then 5.0 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Harbor Lane Soda: price elasticity, estimate (90%) vs truth | -1.86 (-2.13 to -1.56) vs -1.68 |
| Harbor Lane Soda: mean cannibalization it causes, estimate vs truth (5 links) | -0.159 vs -0.125 |
| Harbor Lane Soda: mean halo it causes, estimate vs truth (1 links) | 0.122 vs 0.181 |
| Northpeak Soda: price elasticity, estimate (90%) vs truth | -2.40 (-2.71 to -2.13) vs -2.02 |
| Northpeak Soda: mean cannibalization it causes, estimate vs truth (5 links) | -0.125 vs -0.140 |
| Northpeak Soda: mean halo it causes, estimate vs truth (1 links) | 0.090 vs 0.126 |
| Cross-effect MAE on these links | 0.055 |
| Wrong-sign links: Bayesian / ridge | 0 / 0 |
| Worst R-hat of these parameters | 1.00 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 8 |
| Bayesian: RMSE / MAE / WAPE | 37.5 / 28.4 / 17.8% |
| Ridge: RMSE / MAE / WAPE | 40.8 / 30.4 / 19.1% |
| Poisson: RMSE / MAE / WAPE | 45.8 / 34.4 / 21.6% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +213.6 |
| Margin: discount subsidy | -596.1 |
| Margin: cannibalization | -380.3 |
| Margin: halo | +63.4 |
| Margin: residual spillover | +1.2 |
| Net margin change per week (90%) | -698.1 (-799.3 to -589.8) |
| Promoted unit lift | 48% |
| Units: promoted / cannibalized / halo | +146 / -127 / +27 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 0.00 (threshold 0.80) |
| Verdict | REJECT (CANNIBALIZATION TRAP) |
| Main reason if rejected | discount subsidy |
| Net margin change under ground truth | -739.6 |
| Decision agrees with ground truth | yes |

</details>

![Multi 1](outputs/screenshots/flow_multi_1.png)

#### Example 2: Green Valley Pretzels at 25% off + Red Fox Domestic Lager at 25% off

```mermaid
flowchart TD
  s1["1. Data<br/>124 weeks of POS history and receipt baskets"]
  s2["2. Dual graph<br/>7 SKU links can carry this campaign's spillover"]
  s3["3. Bayesian model<br/>sign-constrained posterior; ridge gets 0 of these signs wrong"]
  s4["4. Holdout forecast<br/>weeks 125 to 156, lowest RMSE: Bayesian"]
  s5["5. Campaign simulation<br/>expected net margin -243 per week"]
  s6["6. Decision<br/>REJECT (CANNIBALIZATION TRAP), mainly cannibalization"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

1. **Data:** promoted in 30 of 124 and 15 of 124 training weeks; mean units in promotion versus regular weeks were 97 vs 50 and 174 vs 140.
2. **Graph:** 3 and 4 linked SKUs can feel this campaign.
3. **Model:** price elasticity (estimate vs truth) is -2.21 (-2.57 to -1.88) vs -2.18 and -0.90 (-1.25 to -0.54) vs -1.10; cross-effect error on these links is 0.027.
4. **Forecast:** Bayesian RMSE / MAE / WAPE on the affected SKUs is 22.6 / 16.7 / 16.7%, against 23.9 / 17.3 / 17.2% for ridge.
5. **Simulation (weekly margin):** incremental +227.3, subsidy -342.8, cannibalization -127.5, halo +0.0; net -242.7 (-328.1 to -162.4).
6. **Decision:** rejected, mainly because of the cannibalization (P(gain) = 0.00). Under the true parameters the net change is -281.0, so the call is right.

<details><summary>Metrics at each stage</summary>

**Stage 1: Data**

| Metric | Value |
|---|---|
| Green Valley Pretzels: regular price / unit cost | 3.95 / 1.92 |
| Green Valley Pretzels: promo weeks in training | 30 of 124 |
| Green Valley Pretzels: mean units, promo vs regular weeks | 97 vs 50 |
| Green Valley Pretzels: receipts containing it | 1,743 |
| Red Fox Domestic Lager: regular price / unit cost | 8.57 / 4.40 |
| Red Fox Domestic Lager: promo weeks in training | 15 of 124 |
| Red Fox Domestic Lager: mean units, promo vs regular weeks | 174 vs 140 |
| Red Fox Domestic Lager: receipts containing it | 3,098 |

**Stage 2: Dual graph**

| Metric | Value |
|---|---|
| Green Valley Pretzels: substitutes / complements | 2 / 1 |
| Green Valley Pretzels: SKUs it can affect | 3 |
| Green Valley Pretzels: neighbour precision / recall vs truth | 100% / 100% |
| Green Valley Pretzels: max VIF, all promos then neighbours | 68.9 then 5.1 |
| Red Fox Domestic Lager: substitutes / complements | 3 / 1 |
| Red Fox Domestic Lager: SKUs it can affect | 4 |
| Red Fox Domestic Lager: neighbour precision / recall vs truth | 100% / 100% |
| Red Fox Domestic Lager: max VIF, all promos then neighbours | 68.9 then 4.0 |

**Stage 3: Bayesian model**

| Metric | Value |
|---|---|
| Green Valley Pretzels: price elasticity, estimate (90%) vs truth | -2.21 (-2.57 to -1.88) vs -2.18 |
| Green Valley Pretzels: mean cannibalization it causes, estimate vs truth (2 links) | -0.108 vs -0.126 |
| Green Valley Pretzels: mean halo it causes, estimate vs truth (1 links) | 0.199 vs 0.186 |
| Red Fox Domestic Lager: price elasticity, estimate (90%) vs truth | -0.90 (-1.25 to -0.54) vs -1.10 |
| Red Fox Domestic Lager: mean cannibalization it causes, estimate vs truth (3 links) | -0.100 vs -0.100 |
| Red Fox Domestic Lager: mean halo it causes, estimate vs truth (1 links) | 0.183 vs 0.219 |
| Cross-effect MAE on these links | 0.027 |
| Wrong-sign links: Bayesian / ridge | 0 / 0 |
| Worst R-hat of these parameters | 1.00 |

**Stage 4: Holdout forecast**

| Metric | Value |
|---|---|
| SKUs scored (promoted and affected) | 7 |
| Bayesian: RMSE / MAE / WAPE | 22.6 / 16.7 / 16.7% |
| Ridge: RMSE / MAE / WAPE | 23.9 / 17.3 / 17.2% |
| Poisson: RMSE / MAE / WAPE | 26.7 / 19.7 / 19.7% |

**Stage 5: Campaign simulation**

| Metric | Value |
|---|---|
| Margin: incremental units | +227.3 |
| Margin: discount subsidy | -342.8 |
| Margin: cannibalization | -127.5 |
| Margin: halo | +0.0 |
| Margin: residual spillover | +0.3 |
| Net margin change per week (90%) | -242.7 (-328.1 to -162.4) |
| Promoted unit lift | 76% |
| Units: promoted / cannibalized / halo | +142 / -43 / +0 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| P(net margin change > 0) | 0.00 (threshold 0.80) |
| Verdict | REJECT (CANNIBALIZATION TRAP) |
| Main reason if rejected | cannibalization |
| Net margin change under ground truth | -281.0 |
| Decision agrees with ground truth | yes |

</details>

![Multi 2](outputs/screenshots/flow_multi_2.png)

<!-- flows:end -->

## Setup, run and API

Linux or WSL2 with Python 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU (CUDA 13 driver) is used when
present; otherwise everything runs on CPU. Native Windows has no CUDA build of JAX, so use WSL2.

```bash
./run_e2e.sh
```

This creates `~/.venvs/crosspromo`, **deletes and regenerates `outputs/`**, trains, evaluates, runs the tests,
takes the screenshots and prints a summary. To serve after a run:

```bash
source ~/.venvs/crosspromo/bin/activate
python api/app.py                      # http://127.0.0.1:5065/apidocs/
streamlit run ui/streamlit_app.py --server.port 8609
```

Headless Chromium needs its system libraries (`python -m playwright install-deps chromium`).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, GPU device, model metadata |
| GET | `/api/v1/skus` | Catalog with elasticity, margin, top neighbours |
| GET | `/api/v1/sku/<sku_id>/graph` | Neighbourhoods with 90% posterior intervals, both directions |
| POST | `/api/v1/simulate` | 1 to 5 SKUs, depth 0.05 to 0.50, 1 to 12 weeks |
| POST | `/api/v1/optimize-calendar` | Ranked promotions by risk-adjusted net margin |

```bash
curl -s -X POST http://127.0.0.1:5065/api/v1/simulate -H 'Content-Type: application/json' \
  -d '{"promotions":[{"sku_id":"SKU000","discount_depth":0.25}],"duration_weeks":2}'
```

## Choices that refine the brief

* `Promo` is discount depth / 25%, so depth changes cross effects, not only own demand.
* Own price enters as `log(p / p_reg)`.
* Cross-effect sums in the margin formula run over SKUs whose neighbourhood *contains* the promoted SKU.
* R-hat and ESS are reported on `U Vᵀ`, because `U` and `V` alone are not identified.
* The ridge baseline uses the same neighbour columns as the Bayesian model.
* CUDA 13 wheels (`jax[cuda13]`) replace `cuda12` to match the driver; cosine and PMI use Torch, without FAISS/cuML.

## Layout

```text
configs/  src/ (data_generator, graph_builder, models/, optimizer, serving, evaluate, visualize, flow,
                model_comparison, summary)
api/      ui/   tests/   docs/   outputs/   run_e2e.sh
presentation/  slide deck and its build script (python presentation/build_deck.py)
```

## Screenshots

Regenerated by `tests/capture_screenshots.py`. The eight flow screenshots are shown with their examples above.

### Executive overview

![Executive overview](outputs/screenshots/tab1_executive_overview.png)

### Dual-graph explorer

![Dual-graph explorer](outputs/screenshots/tab2_dual_graph_explorer.png)

### Promotion simulator

![Promotion simulator](outputs/screenshots/tab3_promotion_simulator.png)

### Calendar optimizer

![Calendar optimizer](outputs/screenshots/tab4_calendar_optimizer.png)

### Model theory

![Model theory](outputs/screenshots/tab5_model_theory.png)

### End-to-end flow

![End-to-end flow](outputs/screenshots/tab6_end_to_end_flow.png)

### Swagger UI

![Swagger UI](outputs/screenshots/swagger_apidocs.png)

## Mathematical formulation

### A. Dual-graph neighbourhoods

**Substitution neighbourhood**

```math
\mathcal{S}_i = \left\{ j \neq i \;\middle|\; \text{Subcat}(i) = \text{Subcat}(j) \;\land\; \cos(\mathbf{e}_i, \mathbf{e}_j) > \tau_{\text{sub}} \;\land\; \text{PMI}(i, j) < \tau_{\text{co}} \right\}
```

keeping the top $K_{\text{sub}}$ by cosine similarity.

**Complement neighbourhood**

```math
\mathcal{C}_i = \left\{ k \;\middle|\; \text{Subcat}(i) \neq \text{Subcat}(k) \;\land\; \text{PMI}(i, k) > \tau_{\text{comp}} \;\land\; \text{Support}(i, k) \ge s_{\min} \right\}
```

keeping the top $K_{\text{comp}}$ by PMI, where

```math
\text{PMI}(i, k) = \log \frac{P(i \in B \land k \in B)}{P(i \in B)\,P(k \in B)}
```

### B. Negative Binomial cross-promotion demand

```math
y_{it} \sim \text{NegativeBinomial2}(\mu_{it}, \phi)
```

```math
\log\mu_{it} = \alpha_i + \beta_i \log\frac{p_{it}}{p_i^{\text{reg}}}
+ \underbrace{\sum_{j \in \mathcal{S}_i} \gamma_{ij}^{\text{sub}}\, \text{Promo}_{jt}}_{\text{cannibalization } (\gamma<0)}
+ \underbrace{\sum_{k \in \mathcal{C}_i} \gamma_{ik}^{\text{comp}}\, \text{Promo}_{kt}}_{\text{halo } (\gamma>0)}
+ \underbrace{\sum_{j} \left[\Gamma_{\text{low-rank}}\right]_{ij} \text{Promo}_{jt}}_{\text{residual spillover}}
+ \mathbf{X}_{t}\boldsymbol{\theta}
```

```math
\Gamma_{\text{low-rank}} = \left(U V^T\right) \odot \mathbf{M}_{\text{outside}}, \qquad \text{Promo}_{jt} = \frac{d_{jt}}{d_{\text{ref}}}
```

$d_{jt}$ is the discount depth and $d_{\text{ref}} = 0.25$, so each $\gamma$ is the log-demand effect of a 25% promotion.

### C. Sign-constrained hierarchical priors

```math
\gamma_{ij}^{\text{sub}} \sim -\text{HalfNormal}(\sigma_s), \qquad \gamma_{ik}^{\text{comp}} \sim +\text{HalfNormal}(\sigma_c), \qquad \sigma_s,\sigma_c \sim \text{HalfNormal}(0.25)
```

```math
\alpha_i \sim \mathcal{N}(\mu_\alpha, \sigma_\alpha^2), \quad \beta_i \sim \mathcal{N}(-1.5, 0.8^2), \quad U_{im}, V_{im} \sim \mathcal{N}(0, \sigma_r^2), \quad \boldsymbol{\theta} \sim \mathcal{N}(0, 0.5^2), \quad \phi \sim \text{Exponential}(1)
```

### D. Net category incrementality and decision rule

For one promoted SKU $a$, per posterior draw $s$:

```math
\Delta \Pi_{\text{net}}^{(s)}(a) = \underbrace{\left(\hat y_a^{\text{promo},(s)} - \hat y_a^{\text{base},(s)}\right)(p_a^{\text{promo}} - c_a) - \hat y_a^{\text{base},(s)}(p_a^{\text{reg}} - p_a^{\text{promo}})}_{\text{promoted SKU}}
+ \underbrace{\sum_{j:\, a \in \mathcal{S}_j} \Delta\hat y_j^{(s)} (p_j - c_j)}_{\text{cannibalization}}
+ \underbrace{\sum_{k:\, a \in \mathcal{C}_k} \Delta\hat y_k^{(s)} (p_k - c_k)}_{\text{halo}}
+ \underbrace{\sum_{l} \Delta\hat y_l^{\text{res},(s)} (p_l - c_l)}_{\text{residual}}
```

**Direction of the sums.** Promoting $a$ changes the demand of every SKU whose neighbourhood *contains* $a$.
Because top-K neighbourhoods are not symmetric, this is not the same set as $\mathcal{S}_a$ or $\mathcal{C}_a$.

**Exact split.** When one SKU $j$ receives several channels, with log-demand effects $s_j, c_j, l_j$,
its unit change is split with the logarithmic mean $L(y_1,y_0) = (y_1-y_0)/\log(y_1/y_0)$:

```math
\Delta\hat y_j = L\left(\hat y_j^{\text{promo}}, \hat y_j^{\text{base}}\right)(s_j + c_j + l_j)
```

so the three parts always add up to the total.

**Approve** promotion $a$ if and only if

```math
P\left(\Delta\Pi_{\text{net}}(a) > 0\right) = \frac{1}{S}\sum_{s=1}^{S} \mathbb{I}\left(\Delta\Pi_{\text{net}}^{(s)}(a) > 0\right) \ge \tau_{\text{prob}}, \qquad \tau_{\text{prob}} = 0.80
```

Calendar ranking uses the risk-adjusted score $E[\Delta\Pi] - \lambda\,\text{SD}[\Delta\Pi]$ with $\lambda = 0.5$.
A **False Winner** lifts its own units by at least 15% while $E[\Delta\Pi_{\text{net}}] < 0$.
Multi-week campaigns scale the weekly result; stockpiling and pull-forward are not modelled.

### Parameter glossary

| Symbol | Domain | Shape | Economic interpretation |
|---|---|---|---|
| $y_{it}$ | $\mathbb{N}_0$ | $T \times N$ | Units of SKU $i$ sold in week $t$ |
| $\mu_{it}$ | $\mathbb{R}_+$ | $T \times N$ | Expected units |
| $\phi$ | $\mathbb{R}_+$ | scalar | NB2 concentration; variance is $\mu + \mu^2/\phi$ |
| $\alpha_i$ | $\mathbb{R}$ | $N$ | Log baseline demand at regular price |
| $\mu_\alpha, \sigma_\alpha$ | $\mathbb{R}, \mathbb{R}_+$ | scalars | Hyperparameters pooling the intercepts |
| $\beta_i$ | $\mathbb{R}$ | $N$ | Own-price elasticity |
| $p_{it}$ | $\mathbb{R}_+$ | $T \times N$ | Shelf price |
| $\mathcal{S}_i$ | SKU set | $\le K_{\text{sub}}$ | SKUs whose promotion steals demand from $i$ |
| $\mathcal{C}_i$ | SKU set | $\le K_{\text{comp}}$ | SKUs whose promotion adds demand to $i$ |
| $\gamma_{ij}^{\text{sub}}$ | $\mathbb{R}_{\le 0}$ | $N \times K_{\text{sub}}$ | Cannibalization of $i$ by a promotion on $j$ |
| $\gamma_{ik}^{\text{comp}}$ | $\mathbb{R}_{\ge 0}$ | $N \times K_{\text{comp}}$ | Halo lift of $i$ from a promotion on $k$ |
| $\text{Promo}_{jt}$ | $\mathbb{R}_{\ge 0}$ | $T \times N$ | Discount depth relative to 25%; 0 if not promoted |
| $U, V$ | $\mathbb{R}$ | $N \times r$ | Latent factors for residual cross effects (identified only through $UV^T$) |
| $r$ | $\mathbb{N}$ | scalar | Rank of the latent factors, $r \ll N$ |
| $\mathbf{M}_{\text{outside}}$ | $\lbrace 0,1 \rbrace$ | $N \times N$ | 1 for pairs outside $\mathcal{S}_i \cup \mathcal{C}_i$, 0 on the diagonal |
| $\mathbf{X}_{t}$ | $\mathbb{R}$ | $T \times F$ | Controls: trend, annual sine and cosine, holiday flag |
| $\boldsymbol{\theta}$ | $\mathbb{R}$ | $F$ | Control coefficients shared across SKUs |
| $\sigma_s, \sigma_c$ | $\mathbb{R}_+$ | scalars | Scales of cannibalization and halo effects |
| $\sigma_r$ | $\mathbb{R}_+$ | scalar | Prior scale of $U, V$ |
| $\mathbf{e}_i$ | unit vector | $N \times D$ | SKU attribute and description embedding |
| $\tau_{\text{sub}}, \tau_{\text{co}}, \tau_{\text{comp}}, s_{\min}$ | $\mathbb{R}$ | scalars | Graph thresholds |
| $\Delta\Pi_{\text{net}}$ | $\mathbb{R}$ | $S$ | Change in total contribution margin |
| $c_a$ | $\mathbb{R}_+$ | $N$ | Unit cost of goods |
| $p_a^{\text{reg}}, p_a^{\text{promo}}$ | $\mathbb{R}_+$ | $N$ | Regular and promotional price |
| $S$ | $\mathbb{N}$ | scalar | Posterior draws used by the simulator |
| $\tau_{\text{prob}}$ | $[0,1]$ | scalar | Required probability of positive incrementality |
