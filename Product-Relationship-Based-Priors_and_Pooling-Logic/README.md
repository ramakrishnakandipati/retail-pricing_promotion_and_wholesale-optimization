# Graph-CAR retail price elasticity and pricing engine

Product relationships (text, baskets, attributes) form a graph, and the graph is the prior that pools
price elasticities across SKUs. A new SKU with no sales inherits an elasticity from its neighbours.
Prices are then optimized under margin and guardrail constraints.

**All data here is synthetic.** The numbers show that the method works on a simulator, not what it
would earn in a real store.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [The problem and the approach](#the-problem-and-the-approach)
3. [Architecture](#architecture)
4. [End-to-end flow, stage by stage](#end-to-end-flow-stage-by-stage)
5. [Models](#models)
6. [Example flows](#example-flows), [metrics](#metrics) and [model comparison](#model-comparison-in-numbers)
7. [Quick start](#quick-start)
8. [Mathematics](#mathematics)
9. [Visual tour](#visual-tour)
10. [Glossary](#glossary)
11. [Limitations](#limitations)

Also: [slide deck](presentation/) · [methodology](docs/METHODOLOGY.md) · [architecture notes](docs/ARCHITECTURE.md) ·
[API](docs/API_SPEC.md)

## Results at a glance

600 SKUs (60 held out as cold-start), 20 stores, 104 weeks, about 1.25M panel rows, RTX 3090.

| Metric | Graph-CAR | Taxonomy baseline |
|---|---|---|
| Cold-start elasticity MAE | **0.383** | 0.566 |
| Cold-start elasticity RMSE | **0.458** | 0.644 |
| Cold-start demand WAPE | **0.517** | 0.533 |
| Cold-start 90% interval coverage | 85.0% | 88.3% |
| Warm elasticity MAE | 0.083 | 0.085 |
| Warm out-of-sample WAPE / RMSE | 0.450 / 20.27 | 0.450 / 20.27 |
| Warm 90% interval coverage | 89.6% | 89.4% |
| Margin lift, model's own belief | 10.81% | 11.04% |
| Margin lift, true simulated demand | 10.61% | 10.50% |
| NUTS + SVI wall clock | 324 s | 335 s |

How to read this:

* **Graph-CAR helps where there is no history.** Cold-start elasticity error is about a third lower.
* **It makes no practical difference for warm SKUs.** Each has about 1,800 observations, which swamps
  either prior.
* **The advantage depends on how demand actually behaves.** The main simulator drives elasticity
  mostly from behavioural archetypes that cut across the taxonomy, which favours a similarity graph.
  In the sanity run where elasticity follows the taxonomy instead, **the baseline wins clearly**:

  | Cold-start elasticity MAE | Graph-CAR | Taxonomy baseline |
  |---|---|---|
  | archetype-driven (main) | **0.383** | 0.566 |
  | taxonomy-driven (sanity) | 0.328 | **0.151** |

  On real data, test both before choosing.
* **Margin lift is mostly set by the guardrail.** 411 of 600 Graph-CAR prices land at or near the
  ±20% bound, and 43 SKUs lose profit under the true demand curve. The two models' lifts differ by
  about 0.1 points (an oracle would reach 10.86%).
* **Endogeneity matters.** Pooled elasticity is -0.42 by naive OLS and -1.63 with the control
  function; the truth is -1.63.

## The problem and the approach

**Own-price elasticity** is the percentage change in units sold for a 1% change in price. At -2, a
1% price rise loses about 2% of units. A retailer needs it for every product to set prices, and it
is hard to get for two reasons:

| Difficulty | Why it happens | What this project does |
|---|---|---|
| New products have no history | There is nothing to regress on | Borrow from similar products through a graph prior |
| Prices react to demand | Stores raise prices when demand is strong, so price and sales rise together | Control function: predict price from cost-side variables and keep the residual as a control |
| Some products have little price variation | The estimate is noisy | Bayesian pooling shrinks noisy estimates toward relatives |
| A point estimate hides risk | Two products with the same estimate can have very different certainty | Keep the full posterior and optimise expected profit over it |

The approach in five sentences:

1. Describe every product by its text, its attributes and what it is bought with.
2. Turn those into one weighted similarity graph.
3. Remove the price-demand bias with a first-stage regression.
4. Fit one Bayesian demand model in which neighbouring products have similar elasticities.
5. Use the posterior to forecast demand, to price products that have never sold, and to recommend prices.

## Architecture

### System view

Three layers: an offline pipeline that learns, a set of files it writes, and a serving layer that
reads them.

```mermaid
flowchart LR
  subgraph inputs["Inputs (simulated)"]
    I1[Sales panel<br/>SKU x store x week]
    I2[Basket receipts]
    I3[Product text and attributes]
    I4[Cost and freight]
  end
  subgraph offline["Offline pipeline: run_e2e.sh"]
    G[Similarity graph]
    C[Control function]
    M[Graph-CAR]
    T[Taxonomy baseline]
    V[Evaluator]
  end
  subgraph files["outputs/"]
    A[(graph, models,<br/>metrics, plots)]
  end
  subgraph serving["Serving"]
    E[PricingEngine]
    API[Flask REST API]
    UI[Streamlit workbench]
  end
  I2 --> G
  I3 --> G
  I1 --> C
  I4 --> C
  G --> M
  C --> M
  C --> T
  M --> V
  T --> V
  G --> A
  M --> A
  T --> A
  V --> A
  A --> E
  E --> API
  E --> UI
  API --> U([Pricing systems])
  UI --> P([Category manager])
```

How it works, in steps:

1. **Learn offline.** Each stage is a separate Python process that reads and writes files under
   `outputs/`, so any stage can be rerun on its own.
2. **Persist results.** Posterior draws are saved as `.npz`, graphs as sparse matrices and metrics as
   JSON or CSV.
3. **Serve from files.** `PricingEngine` loads them once. It needs only NumPy and PyTorch, so the API
   and the workbench never start JAX.
4. **One inference path.** The evaluator, plots, API and UI all call the same `PricingEngine`, so a
   number shown on screen is computed the same way as the reported benchmark.

### Code layout

```mermaid
flowchart TB
  CFG[configs/config.yaml] --> DATA
  subgraph src["src/"]
    DATA[data/synthetic_retail_gen]
    GRAPH[graph/similarity_graph]
    ENDO[models/endogeneity]
    LIK[models/likelihood]
    INF[models/inference]
    CAR[models/graph_car_model]
    TAX[models/taxonomy_baseline]
    OPT[models/price_optimizer]
    SRV[serving]
    EVA[evaluation]
    FLOW[flow]
    VIS[visualization]
  end
  DATA --> GRAPH
  DATA --> ENDO
  ENDO --> LIK
  LIK --> CAR
  LIK --> TAX
  INF --> CAR
  INF --> TAX
  GRAPH --> CAR
  CAR --> SRV
  TAX --> SRV
  OPT --> SRV
  SRV --> EVA
  SRV --> FLOW
  SRV --> VIS
  SRV --> APP[api/app.py]
  SRV --> WB[ui/streamlit_app.py]
```

| Module | Responsibility |
|---|---|
| `data/synthetic_retail_gen.py` | catalogue, sales panel, baskets and the hidden truth |
| `graph/similarity_graph.py` | embeddings, basket PMI, attribute Jaccard, fusion, attaching new SKUs |
| `models/endogeneity.py` | first-stage regression and residuals |
| `models/likelihood.py` | demand likelihood and nuisance priors **shared by both models** |
| `models/inference.py` | SVI and NUTS runners, telemetry, convergence checks |
| `models/graph_car_model.py`, `taxonomy_baseline.py` | the two elasticity priors and their cold-start rules |
| `models/price_optimizer.py` | constrained profit search on the GPU |
| `serving.py` | the single inference path |
| `evaluation/`, `flow.py`, `visualization/` | benchmarks, stage metrics and charts |

### Where the GPU is used

| Work | Framework | Runs on |
|---|---|---|
| Text embeddings | PyTorch, sentence-transformers | GPU |
| Cosine, PMI, Jaccard, fusion | PyTorch | GPU |
| First stage and likelihood cross-products | PyTorch float64 | GPU |
| SVI and NUTS | JAX, NumPyro float64 | GPU |
| Price search and row predictions | PyTorch float32 | GPU |
| Data simulation, UMAP, charts | NumPy, umap-learn, Matplotlib | CPU |

### A request at serving time

What happens when someone asks about a product that does not exist yet:

```mermaid
sequenceDiagram
  participant U as User
  participant A as API or workbench
  participant E as PricingEngine
  participant F as Saved artifacts
  U->>A: description, brand, size, tier, tags, price, cost
  A->>E: cold_start(...)
  E->>F: load embeddings, graph settings, posterior draws
  E->>E: embed the text
  E->>E: attach to warm SKUs (text + attributes)
  E->>E: draw elasticity and base demand from neighbours
  E->>E: optimise price over the draws
  E-->>A: elasticity range, neighbours, suggested price
  A-->>U: result
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | GPU status, loaded checkpoints, artifact readiness |
| `GET /api/v1/sku/<id>/neighbors` | neighbours, their weights by signal, elasticity |
| `POST /api/v1/predict/demand` | weekly units with P10, P50, P90 |
| `POST /api/v1/cold-start/infer` | elasticity for a new product, optional price |
| `POST /api/v1/optimize/price` | best price under the constraints |

## End-to-end flow, stage by stage

Products follow one of two paths. A **warm** SKU has sales history. A **cold-start** SKU has only a
description and attributes.

```mermaid
flowchart TD
  S1[1. Data] --> Q{Sales history?}
  Q -- "yes (540 warm SKUs)" --> W2[2. Graph: text + basket + attributes]
  W2 --> W3[3. Control function]
  W3 --> W4[4. Joint Bayesian fit]
  W4 --> W5[5. Posterior from own data and neighbours]
  Q -- "no (60 cold-start SKUs)" --> C2[2. Attach: text + attributes only]
  C2 --> C5[5. Draw from the neighbours' posterior]
  W4 --> C5
  W5 --> S6[6. Evaluate]
  C5 --> S6
  W5 --> S7[7. Optimise price]
  C5 --> S7
```

Stage metrics for the whole catalogue are in [Overall metrics by stage](#overall-metrics-by-stage).

### Stage 1: data

```mermaid
flowchart LR
  A[8 hidden behaviour archetypes] --> B[600 SKUs with text, tags, tier, size]
  A --> C[True elasticity and base demand]
  H[6 departments, 18 categories, 36 subcategories] --> B
  B --> D[Price and units panel<br/>20 stores, 104 weeks]
  C --> D
  K[Cost, freight, promo, season,<br/>demand shock] --> D
  A --> E[200,000 baskets<br/>warm SKUs only]
  D --> F{Split}
  F --> F1[Train: warm, weeks 1-92<br/>993,600 rows]
  F --> F2[Holdout: warm, weeks 93-104<br/>129,600 rows]
  F --> F3[Cold start: 60 SKUs<br/>124,800 rows, never trained on]
```

1. Build the catalogue. Each SKU gets a hidden archetype that sets how price sensitive it is.
2. Leak the archetype only through noisy clues: a description phrase (right 75% of the time), dietary
   tags and which products share a basket.
3. Simulate weekly prices from cost, freight, promotions and a demand shock. The shock is what makes
   price endogenous.
4. Simulate units from the true elasticity.
5. Split, holding out the last 12 weeks and 60 complete products.

**Why simulate:** the true elasticity is known, so every estimate can be scored.

### Stage 2: similarity graph

```mermaid
flowchart TB
  T[Description] --> E[MiniLM embedding] --> C[Cosine, top 15]
  R[Baskets] --> P[Normalised positive PMI<br/>at least 5 shared baskets, top 15]
  AT[Brand, size, tier, tags] --> J[Jaccard overlap, top 15]
  C --> F[Weighted sum<br/>0.40 text, 0.35 basket, 0.25 attribute]
  P --> F
  J --> F
  F --> S[Symmetrize, zero the diagonal]
  S --> K[Guarantee at least 3 neighbours]
  K --> W[Warm graph W]
  W --> N[New SKU: attach with text and attributes,<br/>weights re-normalised]
```

1. Embed each description into 384 numbers and compare by cosine similarity.
2. Count co-purchases and score pairs bought together more often than chance.
3. Compare attribute sets.
4. Keep each signal's 15 strongest neighbours and add them with the weights above. If a SKU lacks a
   signal, the other weights are rescaled to sum to one.
5. Attach cold-start SKUs afterwards, so they cannot influence the fit.

**How it is judged:** edges, density, degree, and the share of weight on neighbours with the same
hidden archetype (shown per example below).

### Stage 3: control function

```mermaid
flowchart LR
  Z[Instruments<br/>cost, last week's price, freight] --> R1[First-stage regression<br/>log price]
  X[Controls<br/>season, holiday, promo, competitor price] --> R1
  FE[SKU and store effects] --> R1
  R1 --> V[Residual v-hat<br/>the part of price set in response to demand]
  V --> D[Demand model includes v-hat<br/>with coefficient delta]
  D --> B[Elasticity free of that bias]
```

1. Predict log price from variables that move price but do not move demand directly.
2. Keep what is left over, v-hat. It carries the demand shock the price setter reacted to.
3. Add v-hat to the demand equation, so the price coefficient no longer absorbs the shock.
4. Check instrument strength with the F statistic (above 10 is the usual rule; here it is 313,147
   because the data are simulated).

**Effect:** the pooled elasticity moves from -0.42 to -1.63, matching the truth.

### Stage 4: the two models and their training

```mermaid
flowchart TB
  Y[log units + 1] --> L[Shared likelihood<br/>SKU level, store effect, elasticity x log price,<br/>v-hat, controls]
  L --> A{Prior on elasticity}
  A --> G["Graph-CAR: neighbours are alike<br/>learns mu0, rho, tau"]
  A --> T["Taxonomy: subcategory members are alike<br/>learns group means and spreads"]
  G --> S[SVI, 6,000 steps<br/>fast approximation]
  T --> S
  S --> N[NUTS, 4 chains x 1,000 warm-up + 1,000 samples<br/>started at the SVI median]
  N --> C[Checks: R-hat, effective sample size, divergences]
  C --> O[(4,000 posterior draws per model)]
```

1. Compress the 993,600 training rows into cross-product matrices. The likelihood is exactly the same
   and each evaluation no longer depends on the row count.
2. Run SVI for a quick approximate posterior.
3. Start NUTS from that point and sample the full posterior.
4. Accept the fit only if R-hat is near 1, effective sample size is adequate and nothing diverged.

Only the prior on elasticity differs between the models, so any gap in results comes from how they
relate products.

### Stage 5: elasticity and cold start

```mermaid
flowchart TD
  P[(Posterior draws)] --> Q{Sales history?}
  Q -- yes --> W[Read the SKU's own draws]
  Q -- no --> N[Normalise similarity to warm neighbours]
  N --> M["mean = mu0 + rho x weighted (neighbour elasticity - mu0)"]
  M --> S["sd = tau / sqrt(total similarity)"]
  S --> B[Draw elasticity]
  N --> A[Draw base demand from neighbours' levels and spread]
  W --> R[Mean and 90% interval]
  B --> R
  A --> R
```

1. For a warm SKU, the posterior already combines its own sales with what its neighbours suggest.
2. For a new SKU, take a similarity-weighted average of its neighbours' elasticities, pulled toward
   the catalogue mean by the pooling strength rho.
3. Make the range narrower when the product has more and closer neighbours.
4. Also estimate base demand, because a price cannot be optimised without a volume level.

The baseline instead draws a new SKU from its subcategory.

### Stage 6: evaluation

```mermaid
flowchart LR
  P[(Posterior)] --> E1[Elasticity vs truth<br/>MAE, RMSE, coverage, interval width]
  P --> E2[Holdout forecast<br/>WAPE, RMSE]
  P --> E3[Optimised prices scored<br/>on true demand]
  H[Held-out weeks and SKUs] --> E2
  TR[Simulator truth] --> E1
  TR --> E3
  E1 --> OUT[(benchmark_summary.json)]
  E2 --> OUT
  E3 --> OUT
```

| Metric | Question it answers | Better |
|---|---|---|
| MAE, RMSE (elasticity) | How far are estimates from the truth? | lower |
| Coverage | How often does the 90% interval contain the truth? | close to 90% |
| Interval width | How certain does the model claim to be? | narrower, if coverage holds |
| WAPE | Forecast miss as a share of units sold | lower |
| RMSE (units) | Forecast miss, weighting large misses | lower |
| Margin lift, model belief | Profit gain the model expects | read with caution |
| Margin lift, true demand | Profit gain under the real demand curve | higher |

The evaluation also repeats the pipeline on a second dataset where elasticity follows the taxonomy,
to show when the graph prior does not help.

### Stage 7: price optimisation

```mermaid
flowchart TD
  I[Cost, current price, posterior draws] --> R[Allowed range: current price +/- 20%]
  R --> F{Any price with margin at least 15%?}
  F -- no --> K[Keep current price, mark infeasible]
  F -- yes --> G[Coarse grid of 401 prices<br/>expected profit averaged over draws]
  G --> Z[Fine search around the best point]
  Z --> O[Recommended price, units, profit, curve with 90% band]
```

1. Set the guardrails from business rules.
2. For each candidate price, average expected profit over 1,000 posterior draws, so uncertainty
   enters the decision.
3. Pick the best feasible price and refine it.
4. Report whether the price landed on the guardrail. If it did, the rule chose the price rather than
   the model.

## Models

| Model | Role | Pools information? | Works for new products? |
|---|---|---|---|
| MiniLM text encoder | text similarity (pretrained, not fine-tuned) | not applicable | yes |
| First-stage linear regression | price-bias residual | not applicable | not needed |
| Per-SKU OLS | reference showing the bias | no | no |
| Per-SKU control function | reference showing the value of pooling | no | no |
| Catalogue or department mean | simplest cold-start reference | completely | yes |
| Taxonomy hierarchical Bayes | benchmark | within subcategory | yes |
| **Graph-CAR** | proposed model | across the similarity graph | yes |
| Price optimiser | decision rule over a model's posterior | not applicable | yes |

### Graph-CAR against the taxonomy baseline

| Aspect | Graph-CAR | Taxonomy baseline |
|---|---|---|
| Assumption | products with similar text, baskets and attributes respond alike | products in the same subcategory respond alike |
| Can link across departments | yes | no |
| Needs | a similarity graph | a maintained product hierarchy |
| Hyperparameters | mu0, rho, tau | mu0 and four spreads (department, category, subcategory, SKU) |
| New SKU | weighted neighbours, shrunk by rho | subcategory mean and spread |
| Explaining a result | "these neighbours, with these weights" | "this subcategory" |
| Cost of fitting | similar | similar |
| Scaling limit | the CAR eigenvalue step is dense | scales easily |

**When to prefer which**

* **Graph-CAR:** frequent launches, behaviour that crosses category lines, and good product text or
  basket data.
* **Taxonomy:** the hierarchy already captures price sensitivity, or product data are thin.
* **Either:** established products with long price histories, where both give the same answer.
* **Before deciding:** replay past launches on real data and compare cold-start error.

### Shared priors

| Parameter | Prior | Meaning |
|---|---|---|
| mu_alpha, sigma_alpha | Normal(3, 2), HalfNormal(1.5) | average base demand and its spread |
| gamma | Normal(0, 0.5), sum to zero | store effects |
| delta | Normal(0, 2) | weight on the price residual |
| theta | Normal(0, 0.5) | weights on season, holiday, promo, competitor price |
| sigma | HalfNormal(1) | week-to-week noise |

<!-- flows:start -->
## Example flows

Generated by `python -m src.flow --update-readme` from the saved artifacts, as are the metric and model comparison tables that follow. Warm examples sit at the 10th and 90th percentile of estimated elasticity, cold-start examples at the 25th and 75th, so none was picked for how well it turned out.

![Flow overview](outputs/screenshots/tab6_end_to_end_flow.png)

### Warm example 1: Basics Co Pasta (large) (SKU0041, Pantry)

```mermaid
flowchart TD
  s0["1. Data<br/>1,840 training rows, mean 44.7 units per store-week"]
  s1["2. Similarity graph<br/>68 neighbours, degree 8.22"]
  s2["3. Control function<br/>elasticity OLS -1.14, corrected -2.58"]
  s3["4. Elasticity posterior<br/>Graph-CAR -2.48, taxonomy -2.47, true -2.47"]
  s4["5. Holdout forecast (last 12 weeks)<br/>WAPE 0.462, taxonomy 0.462"]
  s5["6. Price optimisation<br/>5.67 to 5.43 (-4%), true profit +0.3%"]
  s0 --> s1 --> s2 --> s3 --> s4 --> s5
```

* **Sensitivity:** demand is elastic. A 10% price rise changes units by about -21% (true curve: -21%).
* **Models:** both are about equally close to the truth (absolute error 0.01 and 0.00).
* **Bias correction:** the naive estimate was -1.14, the corrected one -2.58.
* **Price:** -4.3% (it lies inside the limits); true profit changes by +0.3%.

<details><summary>Metrics at each stage</summary>

| Stage | Metric | Value |
|---|---|---|
| Data | Training rows | 1,840 |
| Data | Holdout rows | 240 |
| Data | Mean weekly units per store | 44.7 |
| Data | Mean price | 4.90 |
| Data | Price variation (CV) | 10.6% |
| Similarity graph | Neighbours | 68 |
| Similarity graph | Weighted degree | 8.22 |
| Similarity graph | Weight in own department | 49% |
| Similarity graph | Weight on same hidden archetype | 43% |
| Control function | OLS elasticity (biased) | -1.14 |
| Control function | With control function | -2.58 |
| Control function | True elasticity | -2.47 |
| Control function | Residual sd | 0.072 |
| Elasticity posterior | Graph-CAR mean | -2.48 |
| Elasticity posterior | Graph-CAR 90% HDI | -2.67 to -2.29 |
| Elasticity posterior | Taxonomy mean | -2.47 |
| Elasticity posterior | Taxonomy 90% HDI | -2.66 to -2.29 |
| Elasticity posterior | True elasticity | -2.47 |
| Elasticity posterior | Graph-CAR abs. error | 0.01 |
| Elasticity posterior | Taxonomy abs. error | 0.00 |
| Holdout forecast (last 12 weeks) | Mean actual units | 38.5 |
| Holdout forecast (last 12 weeks) | Graph-CAR WAPE | 0.462 |
| Holdout forecast (last 12 weeks) | Graph-CAR RMSE | 29.58 |
| Holdout forecast (last 12 weeks) | Taxonomy WAPE | 0.462 |
| Holdout forecast (last 12 weeks) | Taxonomy RMSE | 29.58 |
| Price optimisation | Unit cost | 3.31 |
| Price optimisation | Current price | 5.67 |
| Price optimisation | Optimal price | 5.43 |
| Price optimisation | Price change | -4.3% |
| Price optimisation | Weekly units | 560 to 627 |
| Price optimisation | Profit lift, model belief | +0.4% |
| Price optimisation | Profit lift, true demand | +0.3% |
| Price optimisation | At guardrail | no |

![Warm example 1](outputs/screenshots/flow_warm_1.png)

</details>

### Warm example 2: Atelier Nine Cereal (large) (SKU0216, Pantry)

```mermaid
flowchart TD
  s0["1. Data<br/>1,840 training rows, mean 25.6 units per store-week"]
  s1["2. Similarity graph<br/>50 neighbours, degree 6.70"]
  s2["3. Control function<br/>elasticity OLS 0.07, corrected -0.82"]
  s3["4. Elasticity posterior<br/>Graph-CAR -0.86, taxonomy -0.86, true -0.91"]
  s4["5. Holdout forecast (last 12 weeks)<br/>WAPE 0.427, taxonomy 0.427"]
  s5["6. Price optimisation<br/>8.40 to 10.08 (+20%), true profit +26.4%"]
  s0 --> s1 --> s2 --> s3 --> s4 --> s5
```

* **Sensitivity:** demand is inelastic. A 10% price rise changes units by about -8% (true curve: -8%).
* **Models:** both are about equally close to the truth (absolute error 0.06 and 0.06).
* **Bias correction:** the naive estimate was 0.07, the corrected one -0.82.
* **Price:** +20.0% (the price limit decided it); true profit changes by +26.4%.

<details><summary>Metrics at each stage</summary>

| Stage | Metric | Value |
|---|---|---|
| Data | Training rows | 1,840 |
| Data | Holdout rows | 240 |
| Data | Mean weekly units per store | 25.6 |
| Data | Mean price | 9.73 |
| Data | Price variation (CV) | 16.1% |
| Similarity graph | Neighbours | 50 |
| Similarity graph | Weighted degree | 6.70 |
| Similarity graph | Weight in own department | 48% |
| Similarity graph | Weight on same hidden archetype | 35% |
| Control function | OLS elasticity (biased) | 0.07 |
| Control function | With control function | -0.82 |
| Control function | True elasticity | -0.91 |
| Control function | Residual sd | 0.081 |
| Elasticity posterior | Graph-CAR mean | -0.86 |
| Elasticity posterior | Graph-CAR 90% HDI | -1.00 to -0.73 |
| Elasticity posterior | Taxonomy mean | -0.86 |
| Elasticity posterior | Taxonomy 90% HDI | -0.99 to -0.72 |
| Elasticity posterior | True elasticity | -0.91 |
| Elasticity posterior | Graph-CAR abs. error | 0.06 |
| Elasticity posterior | Taxonomy abs. error | 0.06 |
| Holdout forecast (last 12 weeks) | Mean actual units | 28.2 |
| Holdout forecast (last 12 weeks) | Graph-CAR WAPE | 0.427 |
| Holdout forecast (last 12 weeks) | Graph-CAR RMSE | 16.11 |
| Holdout forecast (last 12 weeks) | Taxonomy WAPE | 0.427 |
| Holdout forecast (last 12 weeks) | Taxonomy RMSE | 16.11 |
| Price optimisation | Unit cost | 5.06 |
| Price optimisation | Current price | 8.40 |
| Price optimisation | Optimal price | 10.08 |
| Price optimisation | Price change | +20.0% |
| Price optimisation | Weekly units | 562 to 478 |
| Price optimisation | Profit lift, model belief | +27.7% |
| Price optimisation | Profit lift, true demand | +26.4% |
| Price optimisation | At guardrail | yes |

![Warm example 2](outputs/screenshots/flow_warm_2.png)

</details>

### Cold-start example 1: ThriftLine Orange Juice (large) (SKU0082, Beverages)

```mermaid
flowchart TD
  s0["1. Data<br/>no sales history, description and attributes only"]
  s1["2. Similarity graph<br/>28 neighbours, degree 10.52"]
  s2["3. Control function<br/>not applicable, no observed prices"]
  s3["4. Elasticity posterior<br/>Graph-CAR -1.96, taxonomy -1.58, true -2.29"]
  s4["5. Holdout forecast (last 12 weeks)<br/>WAPE 0.461, taxonomy 0.495"]
  s5["6. Price optimisation<br/>2.83 to 3.40 (+20%), true profit +6.5%"]
  s0 --> s1 --> s2 --> s3 --> s4 --> s5
```

* **Sensitivity:** demand is elastic. A 10% price rise changes units by about -17% (true curve: -20%).
* **Models:** Graph-CAR is closer to the truth (absolute error: Graph-CAR 0.33, taxonomy 0.71).
* **Evidence:** nothing was learned from this product's own sales, so the interval is wide (-2.63 to -1.30).
* **Price:** +20.0% (the price limit decided it); true profit changes by +6.5%.

<details><summary>Metrics at each stage</summary>

| Stage | Metric | Value |
|---|---|---|
| Data | Training rows | 0 |
| Data | Holdout rows | 240 |
| Data | List price | 2.83 |
| Similarity graph | Neighbours | 28 |
| Similarity graph | Weighted degree | 10.52 |
| Similarity graph | Weight in own department | 57% |
| Similarity graph | Weight on same hidden archetype | 28% |
| Control function | First-stage residuals | none |
| Elasticity posterior | Graph-CAR mean | -1.96 |
| Elasticity posterior | Graph-CAR 90% HDI | -2.63 to -1.30 |
| Elasticity posterior | Taxonomy mean | -1.58 |
| Elasticity posterior | Taxonomy 90% HDI | -2.60 to -0.61 |
| Elasticity posterior | True elasticity | -2.29 |
| Elasticity posterior | Graph-CAR abs. error | 0.33 |
| Elasticity posterior | Taxonomy abs. error | 0.71 |
| Holdout forecast (last 12 weeks) | Mean actual units | 49.3 |
| Holdout forecast (last 12 weeks) | Graph-CAR WAPE | 0.461 |
| Holdout forecast (last 12 weeks) | Graph-CAR RMSE | 32.69 |
| Holdout forecast (last 12 weeks) | Taxonomy WAPE | 0.495 |
| Holdout forecast (last 12 weeks) | Taxonomy RMSE | 36.67 |
| Price optimisation | Unit cost | 1.95 |
| Price optimisation | Current price | 2.83 |
| Price optimisation | Optimal price | 3.40 |
| Price optimisation | Price change | +20.0% |
| Price optimisation | Weekly units | 582 to 401 |
| Price optimisation | Profit lift, model belief | +13.4% |
| Price optimisation | Profit lift, true demand | +6.5% |
| Price optimisation | At guardrail | yes |

![Cold-start example 1](outputs/screenshots/flow_cold_1.png)

</details>

### Cold-start example 2: Orchard Reserve Cola (regular) (SKU0225, Beverages)

```mermaid
flowchart TD
  s0["1. Data<br/>no sales history, description and attributes only"]
  s1["2. Similarity graph<br/>29 neighbours, degree 10.65"]
  s2["3. Control function<br/>not applicable, no observed prices"]
  s3["4. Elasticity posterior<br/>Graph-CAR -1.48, taxonomy -1.55, true -1.00"]
  s4["5. Holdout forecast (last 12 weeks)<br/>WAPE 0.479, taxonomy 0.476"]
  s5["6. Price optimisation<br/>5.17 to 6.20 (+20%), true profit +26.8%"]
  s0 --> s1 --> s2 --> s3 --> s4 --> s5
```

* **Sensitivity:** demand is elastic. A 10% price rise changes units by about -13% (true curve: -9%).
* **Models:** Graph-CAR is closer to the truth (absolute error: Graph-CAR 0.48, taxonomy 0.55).
* **Evidence:** nothing was learned from this product's own sales, so the interval is wide (-2.20 to -0.88).
* **Price:** +20.0% (the price limit decided it); true profit changes by +26.8%.

<details><summary>Metrics at each stage</summary>

| Stage | Metric | Value |
|---|---|---|
| Data | Training rows | 0 |
| Data | Holdout rows | 240 |
| Data | List price | 5.17 |
| Similarity graph | Neighbours | 29 |
| Similarity graph | Weighted degree | 10.65 |
| Similarity graph | Weight in own department | 41% |
| Similarity graph | Weight on same hidden archetype | 24% |
| Control function | First-stage residuals | none |
| Elasticity posterior | Graph-CAR mean | -1.48 |
| Elasticity posterior | Graph-CAR 90% HDI | -2.20 to -0.88 |
| Elasticity posterior | Taxonomy mean | -1.55 |
| Elasticity posterior | Taxonomy 90% HDI | -2.54 to -0.60 |
| Elasticity posterior | True elasticity | -1.00 |
| Elasticity posterior | Graph-CAR abs. error | 0.48 |
| Elasticity posterior | Taxonomy abs. error | 0.55 |
| Holdout forecast (last 12 weeks) | Mean actual units | 26.3 |
| Holdout forecast (last 12 weeks) | Graph-CAR WAPE | 0.479 |
| Holdout forecast (last 12 weeks) | Graph-CAR RMSE | 17.26 |
| Holdout forecast (last 12 weeks) | Taxonomy WAPE | 0.476 |
| Holdout forecast (last 12 weeks) | Taxonomy RMSE | 17.32 |
| Price optimisation | Unit cost | 3.23 |
| Price optimisation | Current price | 5.17 |
| Price optimisation | Optimal price | 6.20 |
| Price optimisation | Price change | +20.0% |
| Price optimisation | Weekly units | 494 to 372 |
| Price optimisation | Profit lift, model belief | +15.4% |
| Price optimisation | Profit lift, true demand | +26.8% |
| Price optimisation | At guardrail | yes |

![Cold-start example 2](outputs/screenshots/flow_cold_2.png)

</details>

## Metrics

### Overall metrics by stage

| Stage | Metric | Graph-CAR | Taxonomy |
|---|---|---|---|
| 1 Data | SKUs (cold-start) | 600 (60) | 600 (60) |
| 2 Graph | Edges / density | 13,142 / 9.0% | not used |
| 2 Graph | Mean weighted degree | 7.68 | not used |
| 3 Control function | Instrument F statistic | 313,147 | 313,147 |
| 3 Control function | Pooled elasticity: OLS / corrected / true | -0.42 / -1.63 / -1.63 | -0.42 / -1.63 / -1.63 |
| 4 Training | Max R-hat | 1.007 | 1.006 |
| 4 Training | Min bulk ESS | 1793 | 612 |
| 4 Training | Divergences | 0 | 0 |
| 4 Training | GPU seconds | 324 | 335 |
| 5 Elasticity | Warm MAE | 0.083 | 0.085 |
| 5 Elasticity | Cold-start MAE | 0.383 | 0.566 |
| 5 Elasticity | Cold-start RMSE | 0.458 | 0.644 |
| 5 Elasticity | Warm 90% coverage | 89.6% | 89.4% |
| 5 Elasticity | Cold-start 90% coverage | 85.0% | 88.3% |
| 6 Forecast | Warm holdout WAPE | 0.450 | 0.450 |
| 6 Forecast | Warm holdout RMSE | 20.27 | 20.27 |
| 6 Forecast | Cold-start WAPE | 0.517 | 0.533 |
| 7 Pricing | Margin lift, model belief | 10.81% | 11.04% |
| 7 Pricing | Margin lift, true demand | 10.61% | 10.50% |
| 7 Pricing | Oracle margin lift | 10.86% | 10.86% |
| 7 Pricing | Prices at the guardrail | 411 | 423 |
| 7 Pricing | SKUs losing true profit | 43 | 45 |
| 7 Pricing | Infeasible SKUs | 0 | 0 |
| 8 Sanity check | Cold-start MAE when elasticity follows the taxonomy | 0.328 | 0.151 |

### Flow level: existing products against new products

| Metric | Warm: Graph-CAR | Warm: Taxonomy | Cold: Graph-CAR | Cold: Taxonomy |
|---|---|---|---|---|
| SKUs | 540 | 540 | 60 | 60 |
| Elasticity MAE | 0.083 | 0.085 | 0.383 | 0.566 |
| Elasticity RMSE | 0.106 | 0.109 | 0.458 | 0.644 |
| 90% interval coverage | 89.6% | 89.4% | 85.0% | 88.3% |
| Mean interval width | 0.35 | 0.35 | 1.38 | 1.98 |
| Forecast WAPE | 0.450 | 0.450 | 0.517 | 0.533 |
| Forecast RMSE (units) | 20.27 | 20.27 | 23.25 | 24.12 |
| Average price change | +14.3% | +14.3% | +17.6% | +19.8% |
| Share of prices at the guardrail | 67% | 68% | 78% | 97% |
| Share losing true profit | 5% | 5% | 28% | 32% |

## Model comparison in numbers

Error of each estimator's elasticity against the simulator truth. MAE is the average miss; RMSE penalises large misses more. Lower is better for both.

### Existing products (with sales history)

| Estimator | What it does | MAE | RMSE |
|---|---|---|---|
| Per-SKU OLS (no correction) | One regression per product; price is treated as if set at random | 1.377 | 1.427 |
| Per-SKU control function (no pooling) | Same, plus the price residual; no sharing between products | 0.164 | 0.220 |
| Taxonomy baseline (SVI) | Hierarchical prior, fast variational approximation | 0.085 | 0.108 |
| Taxonomy baseline (NUTS) | Hierarchical prior, full sampling | 0.085 | 0.109 |
| Graph-CAR (SVI) | Graph prior, fast variational approximation | 0.084 | 0.107 |
| Graph-CAR (NUTS) | Graph prior, full sampling | 0.083 | 0.106 |

Reading the table from top to bottom shows what each ingredient adds:

1. **Bias correction** takes the per-product error from 1.377 to 0.164.
2. **Pooling** (sharing information between products) takes it from 0.164 to about 0.083.
3. **The choice of pooling prior** hardly matters here: 0.083 for Graph-CAR and 0.085 for the taxonomy. A product's own data dominates.
4. **SVI and NUTS** give nearly the same point estimates (0.084 and 0.083 for Graph-CAR).

### New products (no sales history)

| Estimator | What it does | MAE | RMSE |
|---|---|---|---|
| Catalogue mean of warm SKUs | Give every new product the same average | 0.571 | 0.651 |
| Department mean | Give a new product its department's average | 0.560 | 0.637 |
| Taxonomy baseline | Draw from the product's subcategory | 0.566 | 0.644 |
| Graph-CAR | Draw from the product's graph neighbours | 0.383 | 0.458 |

Per-product regressions are missing because a new product has no rows to fit.

* The department average (0.560) and the taxonomy hierarchy (0.566) sit close to the catalogue average (0.571): in this scenario the hierarchy says little about price sensitivity.
* Graph-CAR (0.383) finds relatives across departments, which the hierarchy cannot.
<!-- flows:end -->

## Quick start

Linux or WSL2, NVIDIA GPU with a CUDA 13 driver. JAX has no GPU support on native Windows.

```bash
./run_e2e.sh
```

It creates `~/.venvs/graphcar` with `uv`, **deletes and regenerates `outputs/`**, runs both scenarios,
the tests and the browser checks. The run above took about 30 minutes, mostly NUTS.

```mermaid
flowchart LR
  A[GPU audit] --> B[Data] --> C[Graph] --> D[First stage<br/>and charts] --> E[Train both models]
  E --> F[Plots and evaluation] --> G[Taxonomy sanity run] --> H[Example flows<br/>and README] --> I[Tests, servers,<br/>screenshots]
```

If headless Chromium reports missing libraries: `sudo ~/.venvs/graphcar/bin/playwright install-deps chromium`.

```bash
source ~/.venvs/graphcar/bin/activate
python api/app.py                       # http://127.0.0.1:5055/apidocs
streamlit run ui/streamlit_app.py --server.port 8599
```

CPU is used only when `CUDA_VISIBLE_DEVICES=""`. The unit and API tests pass that way; full training
on CPU has not been tried.

## Mathematics

Full derivations and implementation notes: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

### 1. Similarity matrix

$$W_{ij}=\sum_{m\in\mathcal M_i}\tilde\alpha_mW^{(m)}_{ij},\quad\tilde\alpha_m=\frac{\alpha_m}{\sum_{r\in\mathcal M_i}\alpha_r},\quad W\leftarrow\tfrac12(W+W^\top),\ W_{ii}=0,\quad\tilde W=D^{-1}W$$

| Symbol | Domain | Role |
|---|---|---|
| $W^{emb}$ | $[0,1]$ | top-15 cosine similarity of text embeddings |
| $W^{pmi}$ | $[0,1]$ | top-15 normalised positive PMI, support $\ge5$ baskets |
| $W^{attr}$ | $[0,1]$ | top-15 Jaccard overlap of brand, size, tier, tags |
| $\alpha_m$ | 0.40, 0.35, 0.25 | base weights |
| $\mathcal M_i$ | set | signals available for SKU $i$ |
| $D=\mathrm{diag}(d_i)$ | $d_i>0$ | weighted degrees |

### 2. Control function and demand

$$\hat v_{ist}=\log P_{ist}-\widehat{\log P}_{ist}(Z,X),\qquad\log(Q_{ist}+1)\sim\mathcal N\big(\alpha_i+\gamma_s+\beta_i\log(P_{ist}/P^0_i)+\delta\hat v_{ist}+X_{ist}\theta,\ \sigma^2\big)$$

| Symbol | Role |
|---|---|
| $Q,P,P^0$ | units, shelf price, list price |
| $Z,X$ | instruments (cost, lagged price, freight) and demand controls |
| $\alpha_i,\gamma_s$ | SKU and store effects |
| $\beta_i$ | own-price elasticity |
| $\delta,\theta,\sigma$ | control-function coefficient, control weights, residual sd |

### 3. CAR prior

$$\boldsymbol\beta\sim\mathcal N\big(\mu_0\mathbf 1,\ \tau^2(D-\rho W)^{-1}\big),\quad\mu_0\sim\mathcal N(-1.5,1),\ \rho\sim U(0,0.99),\ \tau\sim\text{HalfNormal}(0.5)$$

| Symbol | Role | Posterior mean |
|---|---|---|
| $\mu_0$ | catalogue mean elasticity | -1.63 |
| $\rho$ | pooling strength | 0.98 |
| $\tau$ | conditional dispersion; node variance $\tau^2/d_i$ | 1.32 |

### 4. Cold start

$$\beta_u\sim\mathcal N\Big(\mu_0+\rho\sum_j\tilde W_{uj}(\beta_j-\mu_0),\ \tau^2/d_u\Big),\quad\tilde W_{uj}=W_{uj}/d_u$$

| Symbol | Role |
|---|---|
| $\beta_u$ | elasticity of an unseen SKU |
| $\tilde W_{uj}$ | similarity to warm SKU $j$, from text and attributes only |
| $d_u$ | total similarity, sets predictive variance |

### 5. Price optimization

$$P_i^*=\arg\max_{P\in[P^{min},P^{max}]}\frac1S\sum_{s=1}^S(P-c_i)\,\mathbb E[Q_i(P)\mid\theta^{(s)}]\quad\text{s.t.}\quad\frac{P-c_i}{P}\ge m_i^{min}$$

| Symbol | Role |
|---|---|
| $c_i$ | unit cost |
| $[P^{min},P^{max}]$ | current price ±20% |
| $m^{min}$ | margin floor, 15% |
| $S$ | posterior draws |

## Visual tour

| | |
|---|---|
| ![UMAP](outputs/feature_visualizations/umap_product_graph_clusters.png) | ![Modalities](outputs/feature_visualizations/modality_similarity_distributions.png) |
| ![Degrees](outputs/feature_visualizations/node_degree_and_sparsity.png) | ![EDA](outputs/feature_visualizations/price_volume_eda_and_endogeneity.png) |
| ![Cold start](outputs/plots/cold_start_recovery_scatter.png) | ![Forest](outputs/plots/elasticity_forest_comparison.png) |
| ![MCMC](outputs/plots/mcmc_trace_and_hyperpriors.png) | ![Profit curves](outputs/plots/price_optimization_profit_curves.png) |

### Workbench and API

| | |
|---|---|
| ![Swagger](outputs/screenshots/swagger_apidocs.png) | ![Overview](outputs/screenshots/tab1_overview.png) |
| ![Graph explorer](outputs/screenshots/tab2_graph_explorer.png) | ![Diagnostics](outputs/screenshots/tab3_elasticity_diagnostics.png) |
| ![Cold start](outputs/screenshots/tab4_cold_start_simulator.png) | ![Optimizer](outputs/screenshots/tab5_price_optimizer.png) |

The sixth tab, End-to-End Flow, is shown under [Example flows](#example-flows).

## Glossary

| Term | Meaning |
|---|---|
| SKU | one distinct sellable item |
| Elasticity | percentage change in units for a 1% change in price |
| Cold start | estimating for a product with no sales history |
| Endogeneity | price reacting to demand, which biases simple estimates |
| Instrument | a variable that moves price but not demand directly |
| CAR | Conditional Autoregressive: each value is pulled toward its neighbours' values |
| Posterior | what is believed about a quantity after seeing the data |
| HDI | Highest Density Interval, the range holding the value with stated probability |
| PMI | Pointwise Mutual Information: how much more often two items are bought together than by chance |
| SVI, NUTS | fast approximate inference, and full Markov chain sampling |
| R-hat, ESS | chain agreement and effective sample size, the convergence checks |
| WAPE | Weighted Absolute Percentage Error |

The [slide deck](presentation/) has a longer glossary and abbreviation list.

## Limitations

* Synthetic data, and the simulator satisfies the instrument assumptions by construction.
* Text embeddings only; there is no image signal.
* First-stage uncertainty is not propagated, and weekly shocks shared across stores are treated as
  independent, so intervals are somewhat narrow.
* Own-price only: no cross-price effects, cannibalisation or promotion dynamics.
* NumPyro's CAR computes eigenvalues densely, so very large catalogues need a different solver.
* The API has no authentication and binds to localhost.
