# Complex Conditional Offer Redemption Modeling

Predicts who redeems **multi-tier spend**, **category basket** and **fixed-price bundle** offers, what each offer
adds in margin, and which threshold and reward to run. A two-part hurdle network with threshold bunching covers the
spend and unit hurdles; a nested logit covers bundle choice. Everything runs on synthetic grocery data
(50,000 shoppers, 1,500 SKUs, 250,000 trips over six months), so model estimates can be checked against the truth.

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

The slide deck in [presentation/](presentation/README.md) walks through every stage.

**Contents:** [Architecture](#architecture) · [Stage by stage](#the-flow-stage-by-stage) · [Run it](#run-it) · [Caveats](#read-this-before-trusting-the-numbers) · [Metrics](#metrics-explained) · [Results](#results) · [Model comparison](#model-comparison) · [End-to-end examples](#end-to-end-flows) · [Screenshots](#workbench-screenshots) · [Formulas](#mathematical-formulation)

<!-- architecture:start -->
## Architecture

The project is a batch training pipeline that writes artifacts, plus a thin serving layer that reads them. No model logic lives in the API or the app.

### System context

```mermaid
flowchart LR
  analyst([Pricing analyst]) --> ui[Streamlit workbench<br/>port 8502]
  client([Other systems]) --> api[Flask REST API<br/>port 5001, Swagger]
  ui --> svc[Service<br/>src/serving.py]
  api --> svc
  svc --> art[(Artifacts<br/>outputs/models, outputs/data)]
  pipe[Training pipeline<br/>scripts/run_e2e.sh] --> art
  pipe --> rep[(Reports<br/>metrics, plots, screenshots, docs)]
  cfgf[config/config.yaml] --> pipe
  cfgf --> svc
```

### Layers

Each layer only calls the one below it, so a change to the economics or the features reaches training, the API and the app at the same time.

```mermaid
flowchart TB
  subgraph interface [Interface layer]
    direction TB
    UI[ui/streamlit_app.py]
    API[api/app.py]
  end
  subgraph service [Service layer]
    direction TB
    SV[serving.py]
    FL[flow.py]
  end
  subgraph model [Model layer]
    direction TB
    BE[baseline_estimator.py]
    HB[hurdle_bunching_net.py]
    NL[nested_logit_bundle.py]
    OP[offer_optimizer.py]
  end
  subgraph base [Data and feature layer]
    direction TB
    SG[synthetic_generator.py]
    OD[offer_decomposer.py]
    UT[utils: config, device, logger]
  end
  interface --> service
  service --> model
  model --> base
```

| Layer | Responsibility | Rule it follows |
|---|---|---|
| Interface | Validate requests, draw screens | No model arithmetic |
| Service | Load artifacts once, answer questions about offers | Same code path for API, app and examples |
| Model | Fit and score | Tensors in, tensors out; GPU when present |
| Data and features | Generate data, turn an offer into numbers | One definition of every feature |

### Training pipeline and artifacts

```mermaid
flowchart TD
  S1[1 synthetic_generator] -->|trips, shoppers| S2[2 baseline_estimator]
  S1 -->|trips| S3[3 hurdle_bunching_net]
  S2 -->|baselines, residuals| S3
  S1 -->|bundle events| S4[4 nested_logit_bundle]
  S3 -->|hurdle_bunching.pt| S5[5 evaluation and optimizer]
  S4 -->|nested_logit.pt| S5
  S5 -->|evaluation and optimizer JSON| S6[6 visualizer, flow, model_comparison]
  S6 -->|plots, flow and comparison JSON| S7[7 build_docs, screenshots, tests]
```

1. **Generate** shoppers, trips with randomized offers, receipts and bundle choice occasions.
2. **Fit the baseline** on control trips and score every trip.
3. **Fit the hurdle network** on exposed trips before the holdout start day.
4. **Fit the nested logit** on the first 80% of bundle occasions.
5. **Evaluate** on the holdout against the synthetic truth, and search for the best offers.
6. **Explain**: plots, six worked examples, and each model against simpler alternatives.
7. **Publish**: fill the documents, capture screenshots from the running app, run the tests.

### A request, step by step

```mermaid
sequenceDiagram
  participant C as Client or app
  participant A as API
  participant S as Service
  participant M as Hurdle net
  participant E as Economics
  C->>A: POST /api/v1/predict-hurdle (offer, shopper)
  A->>A: validate body (400 on error)
  A->>S: predict_hurdle(offer, shopper)
  S->>S: pick shoppers and their baselines
  S->>E: evaluate_ladder(thresholds, rewards)
  E->>M: features with and without stretch anchor
  M-->>E: qualification logit, bunching parameters
  E-->>S: tier probabilities, extra spend, reward, margin
  S-->>A: result
  A-->>C: JSON
```

The app calls the same `Service` methods directly, without going through HTTP. Bundle requests take the same route to the nested logit, and optimize requests evaluate thousands of candidate ladders in batches.
<!-- architecture:end -->

<!-- stages:start -->
## The flow, stage by stage

Stages 1 to 3 prepare facts and features, stage 4 predicts behaviour, stages 5 and 6 turn predictions into a decision. Spend and basket offers go through 4a; bundles go through 4b.

### Stage 1: offers and shoppers

**Question:** Who was offered what, and what did they do?

```mermaid
flowchart LR
  A[Segments and<br/>category settings] --> B[Shoppers<br/>spend level, affinity, history]
  B --> C[Trips<br/>random offer or control]
  C --> D[Response rule<br/>stretch, then bunch or overshoot]
  D --> E[(trips)]
  B --> F[Bundle occasions<br/>prices, choice]
  F --> G[(bundle events)]
```

**Steps**

1. Draw shoppers in four segments, each with a latent spend level that models never see.
2. Give models only eight noisy pre-period trips of history.
3. Assign each trip a control flag (20%) or a random multi-tier, spend or unit offer.
4. Draw what the shopper would have done without the offer, then decide whether they stretch to a tier.
5. A stretching shopper either stops just above the threshold or overshoots.
6. Draw bundle choices from a nested logit with known parameters.

| Input | Output | Code |
|---|---|---|
| `config/config.yaml` | Parquet tables and bundle catalog | `src/data/synthetic_generator.py` |

**Measured in this run**

| Metric | Value |
|---|---|
| Shoppers / SKUs | 50,000 / 1,500 |
| Trips / bundle occasions | 250,000 / 150,000 |
| Days, holdout starts at | 180, 150 |

The stored no-offer outcome is used only to check estimates, never to fit them.

### Stage 2: baseline

**Question:** What would this shopper buy with no offer?

```mermaid
flowchart LR
  A[Control trips only] --> B[Features<br/>history, segment, day]
  B --> C[5-fold XGBoost]
  C --> D[Out-of-fold predictions<br/>for control trips]
  B --> E[Final XGBoost]
  E --> F[Scores for exposed trips]
  D --> G[Residual ratios<br/>no-offer spread]
  F --> H[(baseline_scores)]
  D --> H
```

**Steps**

1. Keep only control trips, so no offer effect can leak into the baseline.
2. Fit one model for basket spend and one for category units.
3. Score control trips out of fold and exposed trips with the final model.
4. Keep the spread of actual over predicted spend. It gives the chance of clearing a threshold with no offer.
5. For units, use a Poisson distribution around the predicted count.

| Input | Output | Code |
|---|---|---|
| Trips, shoppers | Baseline per trip, residuals | `src/models/baseline_estimator.py` |

**Measured in this run**

| Metric | Value |
|---|---|
| R², spend / units | 0.822 / 0.660 |
| MAE, spend / units | \$10.80 / 1.32 units |
| Control trips used | 50,022 |

A single trip is noisy, so later stages treat a threshold as cleared with some probability, not yes or no.

### Stage 3: offer decomposition

**Question:** How hard is this offer for this shopper, and how rich?

```mermaid
flowchart LR
  A[Offer terms] --> C[Schema check]
  B[Baseline] --> D[Threshold distance]
  C --> D
  D --> E[Marginal discount rate]
  C --> F[Friction score]
  C --> G[Bundle price advantage]
  D --> H[Feature vector]
  E --> H
  F --> H
```

**Steps**

1. Validate the offer: tiers must rise, prices must be positive.
2. Threshold distance: how much more than the baseline the tier needs.
3. Marginal rate: reward divided by that extra amount.
4. Friction: several categories, exact items and unit count make an offer harder.
5. For bundles: list saving scaled by how often the items are bought together.

| Input | Output | Code |
|---|---|---|
| Offer, baseline | Features shared by training, API, app and optimizer | `src/features/offer_decomposer.py` |

An offer a shopper already clears has distance zero and a huge marginal rate: they are paid for nothing new.

### Stage 4a: hurdle and bunching (spend and basket)

**Question:** Will the shopper reach the tier, and how far past it?

```mermaid
flowchart LR
  X[Features] --> Q[Monotone network<br/>plus shopper effect]
  P0[No-offer chance<br/>from residuals] --> C[Combine]
  Q --> C
  C --> P[Chance of qualifying]
  X --> M[Mixture network]
  M --> S[Spike just above threshold]
  M --> T[Gamma tail]
  P --> R[Tier probabilities<br/>and excess]
  S --> R
  T --> R
```

**Steps**

1. Part one is a network whose output can only rise with a richer reward and only fall with a longer stretch or more friction.
2. A shopper-level effect is added and shrunk strongly towards the segment, as each shopper has few trips.
3. For spend offers the no-offer chance is a floor: an offer cannot make a shopper less likely to clear.
4. Part two predicts the amount above the threshold as a narrow spike plus a long tail.
5. Both parts are trained together on exposed trips before the holdout.

| Input | Output | Code |
|---|---|---|
| Features, outcomes | Probability and excess per tier | `src/models/hurdle_bunching_net.py` |

**Measured in this run**

| Metric | Value |
|---|---|
| Qualification AUC / Brier | 0.941 / 0.095 |
| Bunching calibration error | 0.63% |
| Share just above threshold, predicted / observed | 8.9% / 8.5% |
| Training rows | 332,899 |

![Threshold bunching](outputs/plots/threshold_bunching_histogram.png)

### Stage 4b: nested logit (bundles)

**Question:** Buy nothing, buy items separately, or take the bundle?

```mermaid
flowchart TD
  R[Shopper at the shelf] --> N[No purchase]
  R --> A[Nest A: separate items]
  R --> B[Nest B: bundles]
  A --> A1[item 1]
  A --> A2[item 2]
  A --> A3[item 3]
  A --> A4[all three]
  B --> B1[duo]
  B --> B2[trio]
```

**Steps**

1. Give each option a utility from item taste, price, a combination bonus and a penalty for unwanted items.
2. Group the options into nests, because two bundles are closer substitutes than a bundle and nothing.
3. Fit by maximum likelihood: AdamW first, then L-BFGS.
4. Score each occasion twice, with and without the bundle on the shelf.

| Input | Output | Code |
|---|---|---|
| Bundle occasions | Seven choice probabilities | `src/models/nested_logit_bundle.py` |

**Measured in this run**

| Metric | Value |
|---|---|
| Holdout negative log likelihood | 1.2066 |
| Nest parameters, fitted (truth) | 0.701 / 0.499 (0.7 / 0.5) |
| Mean absolute parameter error | 0.011 |
| Bundle share, predicted / observed | 23.1% / 23.4% |

![Substitution](outputs/plots/nested_logit_substitution.png)

### Stage 5: incrementality and guardrails

**Question:** How much margin did the offer cause?

```mermaid
flowchart LR
  P[With-offer probabilities] --> Q[Shoppers moved by the offer]
  O[No-offer probabilities] --> Q
  Q --> L[Extra spend]
  L --> M[times gross margin]
  M --> G[Net margin]
  P --> W[Reward paid]
  W --> G
  W --> S[Organic subsidy rate]
  O --> S
```

**Steps**

1. Turn tier probabilities into the chance that each tier is the highest one reached; only that reward is paid.
2. Extra spend counts shoppers the offer moves, less what those same shoppers would have spent anyway.
3. Net margin is extra spend times margin share, minus reward.
4. Organic subsidy rate is the share of reward paid to shoppers whose baseline already cleared the tier.
5. For bundles, margin and separate-item units are compared with and without the bundle.

| Input | Output | Code |
|---|---|---|
| Predictions, costs | Net margin, subsidy rate, cannibalization | `src/models/offer_optimizer.py`, `src/evaluation/metrics.py` |

**Measured in this run**

| Metric | Value |
|---|---|
| Extra spend per trip, model / truth | \$3.36 / \$2.41 |
| Net margin per trip, model / truth | -\$1.17 / -\$1.52 |
| Subsidy rate, indicator / probabilistic / truth | 51.0% / 63.0% / 69.9% |
| Cannibalization ratio, model / truth | 0.395 / 0.396 |

Extra spend of movers cannot be observed directly. This is the weakest step, and the table shows its error.

### Stage 6: decision and optimizer

**Question:** Launch, reject, or redesign?

```mermaid
flowchart LR
  A[Candidate thresholds and rewards] --> B[Score in GPU batches]
  B --> C{Subsidy and redemption<br/>within limits?}
  C -- no --> X[Discard]
  C -- yes --> D[Highest net margin]
  D --> E[Fine search around it]
  E --> F{Margin above zero?}
  F -- yes --> L[Launch, then test]
  F -- no --> R[Do not promote]
```

**Steps**

1. Build a grid of thresholds in [25, 180] and reward rates from 2% to 20%.
2. Score every candidate on a sample of the target shoppers.
3. Drop candidates with subsidy rate above 45% or redemption below 10%.
4. Refine around the best spend ladder with a finer grid.
5. For a given offer: launch if margin is positive and the guardrails pass; bundles also need a cannibalization ratio below 0.65.

| Input | Output | Code |
|---|---|---|
| Economics, guardrails | Verdict or best ladder | `src/models/offer_optimizer.py`, `src/flow.py` |

![Frontier](outputs/plots/margin_vs_osr_frontier.png)
<!-- stages:end -->

## Run it

Linux or WSL2 with [uv](https://docs.astral.sh/uv/). An NVIDIA GPU (CUDA 13 driver) is used when present;
otherwise everything runs on CPU.

```bash
bash scripts/run_e2e.sh          # from this folder; deletes and regenerates outputs/
```

From Windows: `wsl -d Ubuntu-24.04 -- bash scripts/run_e2e.sh`.

Afterwards, to use the services (with the environment the script created):

```bash
source ~/.venvs/offerredemption/bin/activate
export PYTHONPATH="$PWD"
python -m src.api.app                                                   # http://127.0.0.1:5001/apidocs
streamlit run src/ui/streamlit_app.py --server.port 8502                # http://127.0.0.1:8502
python -m pytest -q tests
```

## Read this before trusting the numbers

- **Incremental spend is overstated**, most for Organic Heavy Buyers and multi-tier offers. The results table shows
  model and truth side by side. Use the optimizer to rank designs, then confirm with a holdout test.
- **Mid-range probabilities run high** on the holdout (predicted about 0.65, observed about 0.5). See the calibration
  plot before using a single shopper's probability.
- **Single-tier optimizer rewards sit near the 2% floor.** The synthetic shoppers respond to almost any visible
  reward, so the best design is the smallest one the search allows. Real data should decide that floor.
- **A small positive margin is not evidence.** In the end-to-end examples, the spend and category offers the model
  approves lose a little in truth. Require a margin well above zero, or test first.
- **The bundle price advantage can exceed the bundle price** when items are strongly co-purchased, because the
  specified formula multiplies savings by (1 + PMI). It is a descriptive feature; the choice model does not use it.
- **Two models used here are not the most accurate.** Boosted trees and logistic regression predict
  qualification better than the hurdle network, and spend minus baseline is closer to the true total extra spend
  than the mover-based estimate. See [Model comparison](#model-comparison).
- **The specified OSR formula understates subsidy** because it treats the baseline as certain. A probabilistic
  version is reported beside it; `guardrails.osr_constraint` in the config chooses which one the optimizer obeys.
- **Some optimizer ladders are not sensible to run.** A very low first tier (e.g. spend $25) that nearly everyone
  clears can score well, because the OSR limit is reward-weighted across tiers. Review ladders before launch.
- The data is synthetic. The generator's behavioural assumptions are the model's ceiling.

## Departures from the specification

| Specification | What was built | Why |
|---|---|---|
| BCR = ΔQ_b / (ΔQ_b + ΔQ_a) | BCR = −ΔQ_a / ΔQ_b | The original divides by zero under pure cannibalization |
| Two nests only | Two nests plus no purchase | A bundle could never grow the category otherwise |
| α per shopper and item | Item intercept, segment offset, category affinity | Not identifiable from the data |
| P = σ(f) | P = 1 − (1 − P⁰)(1 − σ(f)) for spend hurdles | The pure sigmoid was miscalibrated |
| One baseline | Spend and unit baselines | Hurdles come in both |
| XGBoost or LightGBM | XGBoost | One GPU-capable library is enough |

<!-- metrics:start -->
## Metrics explained

All on the holdout. Group-level detail is under [Results](#results).

| Stage | Metric | This run | What it measures | Good is |
|---|---|---|---|---|
| 2 | R² of baseline spend | 0.822 | Share of variation explained | Higher |
| 2 | MAE of baseline spend | \$10.80 | Typical miss on one trip | Lower |
| 4a | AUC | 0.941 | Ranks qualifiers above non-qualifiers | Higher, 1 is perfect |
| 4a | Brier score | 0.095 | Squared error of the probability | Lower |
| 4a | Bunching calibration error | 0.63% | Gap in the share landing just above the line | Lower |
| 4b | Negative log likelihood | 1.2066 | Fit of choice probabilities | Lower |
| 5 | Extra spend per trip | \$3.36 (truth \$2.41) | Spend the offer caused | Close to truth |
| 5 | Net margin per trip | -\$1.17 (truth -\$1.52) | Margin after reward | Above zero |
| 5 | Organic subsidy rate | 51.0% (truth 69.9%) | Reward money paid for nothing new | Below 45% |
| 5 | Cannibalization ratio | 0.395 (truth 0.396) | Separate units lost per bundle unit | Below 0.65 |

**How to read this run**

- **Prediction is good.** An AUC of 0.941 means the model orders shoppers well.
- **The offers as run lose money.** Net margin is -\$1.17 per exposed trip and 51% of reward money is subsidy, above the 45% limit.
- **The model is optimistic.** Extra spend is 40% above the truth, so margins look better than they are.
- **Bundles are well measured.** The cannibalization ratio is within 0.001 of the truth.
<!-- metrics:end -->

## Results

<!-- results:start -->
Time-based holdout (days 150 onward), device `cuda`.

| KPI | Value |
|---|---|
| Qualification AUC / Brier | 0.941 / 0.095 |
| Bunching calibration error (per tier, weighted) | 0.63% |
| Organic subsidy rate: indicator / probabilistic / truth | 51.0% / 63.0% / 69.9% |
| Incremental margin per exposed trip: model / truth | -\$1.17 / -\$1.52 |
| Bundle cannibalization ratio: model / truth | 0.395 / 0.396 |
| Mover position kappa (spend / units) | 0.33 / 0.66 |

**Incrementality against the synthetic truth** (per exposed trip)

| Group | Redemption | Extra spend, model | Extra spend, truth | Margin, model | Margin, truth | OSR, truth |
|---|---|---|---|---|---|---|
| Budget Stretchers | 41.0% | \$4.29 | \$3.42 | -\$0.38 | -\$0.76 | 51% |
| Organic Heavy Buyers | 77.4% | \$3.77 | \$1.85 | -\$4.34 | -\$4.92 | 90% |
| Promo Cherry-Pickers | 33.9% | \$3.06 | \$2.34 | -\$0.34 | -\$0.65 | 51% |
| Convenience Combo Buyers | 26.7% | \$1.71 | \$1.28 | -\$0.45 | -\$0.58 | 63% |
| multi_tier | 54.4% | \$5.55 | \$3.88 | -\$1.21 | -\$1.87 | 70% |
| spend | 34.6% | \$2.02 | \$1.75 | -\$1.63 | -\$1.76 | 65% |
| units | 31.3% | \$0.48 | \$0.29 | -\$0.73 | -\$0.71 | 81% |

**Nested logit parameter recovery**

| Parameter | True | Estimated |
|---|---|---|
| lambda_a | 0.70 | 0.701 |
| lambda_b | 0.50 | 0.499 |
| gamma_friction | 0.80 | 0.826 |
| affinity_weight | 0.80 | 0.802 |
| beta[Budget Stretchers] | 0.85 | 0.850 |
| delta[Budget Stretchers] | 0.20 | 0.192 |
| beta[Organic Heavy Buyers] | 0.40 | 0.412 |
| delta[Organic Heavy Buyers] | 0.05 | 0.028 |
| beta[Promo Cherry-Pickers] | 0.90 | 0.909 |
| delta[Promo Cherry-Pickers] | 0.15 | 0.120 |
| beta[Convenience Combo Buyers] | 0.55 | 0.547 |
| delta[Convenience Combo Buyers] | 0.90 | 0.913 |

**Optimizer, single-tier spend offers** (model estimates)

| Segment | Threshold | Reward | Margin per shopper | OSR | Advice |
|---|---|---|---|---|---|
| All shoppers | \$124.36 | \$16.29 | -\$0.97 | 45% | do not promote: every feasible offer loses margin |
| Budget Stretchers | \$62.47 | \$1.25 | \$0.93 | 27% | launch |
| Organic Heavy Buyers | \$180.00 | \$3.60 | \$0.52 | 40% | launch |
| Promo Cherry-Pickers | \$56.23 | \$1.12 | \$0.66 | 32% | launch |
| Convenience Combo Buyers | \$55.09 | \$1.10 | \$0.32 | 35% | launch |
<!-- results:end -->

![Threshold bunching](outputs/plots/threshold_bunching_histogram.png)
![Calibration](outputs/plots/hurdle_calibration_curve.png)
![Substitution](outputs/plots/nested_logit_substitution.png)
![Frontier](outputs/plots/margin_vs_osr_frontier.png)

<!-- comparison:start -->
## Model comparison

Each modelled stage is compared with simpler alternatives on holdout data (`python -m src.model_comparison`). **Bold** marks what the project uses.
```mermaid
flowchart LR
  B[2 Baseline<br/>3 models] --> Q[4 Qualification<br/>5 models]
  Q --> E[4 Excess amount<br/>3 models]
  E --> C[4 Bundle choice<br/>3 models and truth]
  C --> I[5 Extra spend<br/>4 estimators]
  I --> D[6 Decision<br/>5 rules]
```

### Stage 2: baseline spend

Alternatives: the segment average, and each shopper's own historical average.

| Model | MAE | RMSE | R² | Bias |
|---|---|---|---|---|
| Segment average | \$17.51 | \$26.41 | 0.548 | -\$0.13 |
| Shopper historical mean | \$10.76 | \$16.45 | 0.825 | -\$2.09 |
| **XGBoost** | \$10.75 | \$16.39 | 0.826 | -\$0.06 |

XGBoost barely improves the error over a shopper's own average (\$10.75 against \$10.76). Its real gain is bias (-\$0.06 against -\$2.09), which matters because extra spend is measured against this number. One caveat: XGBoost is scored out of fold over all days, while the two averages use only days before the holdout.

### Stage 4: tier qualification

*Reward violations* is the share of rows where doubling the reward **lowers** the predicted probability. An optimizer that searches over rewards needs this to be zero.

| Model | AUC | Brier | Log loss | Calibration error | Reward violations |
|---|---|---|---|---|---|
| No-offer floor only | 0.945 | 0.104 | 0.370 | 8.9% | 0.0% |
| Logistic regression | 0.948 | 0.085 | 0.274 | 1.1% | 0.4% |
| XGBoost classifier | 0.951 | 0.083 | 0.264 | 0.3% | 15.1% |
| Hurdle net, pure sigmoid (spec) | 0.932 | 0.100 | 0.358 | 5.1% | 0.0% |
| **Hurdle net with floor** | 0.941 | 0.095 | 0.317 | 4.9% | 0.0% |

**The model used is not the most accurate.** The XGBoost classifier has a Brier score of 0.083 against 0.095, and is far better calibrated (0.3% against 4.9%). It is not used because in 15% of rows a richer reward lowers its prediction. The no-offer floor added to the network improves the Brier score from 0.100 to 0.095. Monotone boosted trees are the obvious next candidate and have not been tried.

### Stage 4: amount above a spend threshold

*Excess MAE* is the error in dollars above the threshold. *Just above* is the share of trips in the 5% window over it.

| Model | Excess MAE | Just above, predicted | Observed |
|---|---|---|---|
| Segment empirical average | \$21.38 | 8.0% | 8.0% |
| Single Gamma | \$27.04 | 6.5% | 8.0% |
| **HalfNormal + Gamma mixture** | \$17.25 | 8.6% | 8.0% |

The mixture is best on the amount (\$17.25). A segment average matches the overall share just above the line more closely, but cannot say how it changes with the offer.

### Stage 4: bundle choice

A plain multinomial logit treats every option as equally substitutable. The synthetic truth row is the best score any model could reach.

| Model | Neg. log likelihood | Bundle share | Observed | Cannibalization | Margin per shopper |
|---|---|---|---|---|---|
| Segment x family shares | 1.3418 | 23.1% | 23.4% | - | - |
| Multinomial logit | 1.2167 | 23.2% | 23.4% | 0.403 | \$0.0189 |
| **Nested logit** | 1.2066 | 23.1% | 23.4% | 0.395 | \$0.0231 |
| Synthetic truth | 1.2063 | 23.4% | 23.4% | 0.396 | \$0.0233 |

The nested logit improves on the plain logit (1.2066 against 1.2167) and is within 0.0002 of the true model.

### Stage 5: extra spend caused by the offer

Spend-threshold offers only, so the truth here differs from the all-offer figure above.

| Estimator | Estimate | Truth | Error |
|---|---|---|---|
| Credit redeemers' spend above baseline | \$4.61 | \$3.23 | \$1.38 |
| Exposed spend minus model baseline | \$3.16 | \$3.23 | -\$0.08 |
| **Mover-based estimator** | \$4.48 | \$3.23 | \$1.25 |
| Randomized control difference | \$2.92 | \$3.23 | -\$0.31 |

**The estimator used is not the closest in total.** Exposed spend minus baseline misses by \$0.08, the mover-based estimate by \$1.25. The mover-based method is used because it can score an offer that has never run; the simpler one needs observed spend under that offer. Crediting everything redeemers spend above baseline overstates the effect, because it counts people who would have spent it anyway.

### Stage 6: decision rules

92 offer and segment pairs, each scored with its true margin.

| Rule | Launched | Right calls | Launches that gain | True margin captured |
|---|---|---|---|---|
| Launch everything | 92 | 41% | 41% | -\$39.90 |
| Launch if uptake ≥ 25% | 51 | 29% | 24% | -\$41.55 |
| Launch if model margin > 0 | 51 | 86% | 75% | \$5.40 |
| **Model margin > 0 and guardrails** | 46 | 85% | 76% | \$5.59 |
| Perfect foresight | 38 | 100% | 100% | \$6.64 |

Judging by redemption rate is harmful: it captures -\$41.55, against -\$39.90 for launching everything. The rule used captures \$5.59 of a possible \$6.64.

### Summary

| Stage | Used | Best on accuracy | Verdict on the choice |
|---|---|---|---|
| Baseline | XGBoost | XGBoost, narrowly | Keep |
| Qualification | Monotone network with floor | XGBoost classifier | Kept for monotonicity; gap open |
| Excess amount | Mixture | Mixture on amount | Keep |
| Bundle choice | Nested logit | Nested logit | Keep |
| Extra spend | Mover-based | Exposed minus baseline | Needs improvement |
| Decision | Margin and guardrails | Margin alone, slightly, on right calls | Keep: more launches gain, more margin |
<!-- comparison:end -->

## End-to-end flows

<!-- flows:start -->
Generated by `python -m src.flow` and `python scripts/build_docs.py`; the same numbers appear in the **End-to-End Flow** tab and in `outputs/metrics/flow_examples.json`. Margins are per exposed shopper.
Each offer type has two examples, chosen from a fixed candidate list by model estimates only: the best margin that passes the guardrails, and the worst. The synthetic truth then checks each decision.

```mermaid
flowchart LR
  s1["1. Offer and shoppers"] --> s2["2. Baseline"] --> s3["3. Offer decomposition"] --> s4["4. Response model"] --> s5["5. Incrementality and guardrails"] --> s6["6. Decision"]
```

### Overall metrics by stage

| Stage | Metric | Value |
|---|---|---|
| 1 Offer and shoppers | Trips / shoppers / bundle occasions | 250,000 / 50,000 / 150,000 |
| 2 Baseline | R² on control trips, spend / units | 0.822 / 0.660 |
| 2 Baseline | MAE on control trips, spend / units | \$10.80 / 1.32 units |
| 3 Offer decomposition | Exposed trips by type: multi-tier / spend / units | 100,003 / 44,863 / 55,112 |
| 4 Response model | Hurdle holdout AUC / Brier | 0.941 / 0.095 |
| 4 Response model | Bunching calibration error | 0.63% |
| 4 Response model | Nested logit holdout NLL | 1.2066 |
| 4 Response model | Nested logit mean absolute parameter error | 0.011 |
| 5 Incrementality | Extra spend per trip, model / truth | \$3.36 / \$2.41 |
| 5 Incrementality | Net margin per trip, model / truth | -\$1.17 / -\$1.52 |
| 5 Incrementality | Organic subsidy rate, indicator / probabilistic / truth | 51.0% / 63.0% / 69.9% |
| 5 Incrementality | Bundle cannibalization ratio, model / truth | 0.395 / 0.396 |
| 6 Decision | Examples whose margin sign matches truth | 4 of 6 |

### All examples

| Example | Verdict | Model margin | True margin | Sign matches |
|---|---|---|---|---|
| Multi-tier spend offer 1: Budget Stretchers: spend \$40 get \$1.5, spend \$70 get \$4, spend \$100 get \$8 | LAUNCH | \$1.05 | -\$0.01 | **no** |
| Multi-tier spend offer 2: Organic Heavy Buyers: spend \$60 get \$9 | REJECT | -\$8.45 | -\$8.47 | yes |
| Category basket offer 1: Budget Stretchers: buy 4 Household items, get 2% off | LAUNCH | \$0.08 | -\$0.03 | **no** |
| Category basket offer 2: Organic Heavy Buyers: buy 3 Household items, get 25% off | REJECT | -\$2.77 | -\$2.75 | yes |
| Fixed-price bundle 1: Organic Heavy Buyers: Clean Home bundle | LAUNCH | \$0.50 | \$0.51 | yes |
| Fixed-price bundle 2: Organic Heavy Buyers: Pasta Dinner bundle | REJECT | -\$0.14 | -\$0.14 | yes |

### Multi-tier spend offer 1: Budget Stretchers: spend \$40 get \$1.5, spend \$70 get \$4, spend \$100 get \$8

```mermaid
flowchart TD
  s1["1. Offer and shoppers<br/>Budget Stretchers: spend USD 40 get USD 1.5, spend USD 70 get USD 4, spend USD 100 get USD 8"]
  s2["2. Baseline<br/>unpromoted baseline USD 44.69"]
  s3["3. Offer decomposition<br/>tier 1 needs USD 2.86 more on average"]
  s4["4. Response model<br/>qualify 76% with offer, 54% without"]
  s5["5. Incrementality and guardrails<br/>net margin USD 1.05 per shopper"]
  s6["6. Decision<br/>LAUNCH"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

**What happens, step by step**

1. **Offer:** spend \$40 get \$1.5, spend \$70 get \$4, spend \$100 get \$8, shown to Budget Stretchers.
2. **Without the offer:** the average shopper would buy \$44.69.
3. **The stretch:** tier 1 needs \$2.86 more on average; 59.4% already qualify.
4. **Response:** tier 1 qualification with / without the offer is 76.4% / 54.3%.
5. **Economics:** margin on extra spend \$3.06 minus reward \$2.01 gives \$1.05 per shopper.
6. **Decision:** LAUNCH: positive margin within guardrails. The true margin is -\$0.011, so the call is **wrong**.

**Stage 1: Offer and shoppers**

| Metric | Value |
|---|---|
| Offer | spend \$40 get \$1.5, spend \$70 get \$4, spend \$100 get \$8 |
| Segment | Budget Stretchers |
| Shoppers scored | 4,000 |
| Gross margin share | 38% |

**Stage 2: Baseline**

| Metric | Value |
|---|---|
| Mean predicted baseline | \$44.69 |
| Segment MAE on control trips | \$8.60 |
| Segment bias (predicted minus observed) | -\$0.04 |
| Model R² on control trips | 0.822 |

**Stage 3: Offer decomposition**

| Metric | Value |
|---|---|
| Tier 1: threshold distance ΔB | \$2.86 |
| Tier 1: median marginal rate r_marg | 150.000 |
| Tier 1: already qualify on baseline | 59.4% |
| Tier 2: threshold distance ΔB | \$25.79 |
| Tier 2: median marginal rate r_marg | 0.145 |
| Tier 2: already qualify on baseline | 4.1% |
| Tier 3: threshold distance ΔB | \$55.37 |
| Tier 3: median marginal rate r_marg | 0.139 |
| Tier 3: already qualify on baseline | 0.4% |
| Hurdle complexity H | 0.00 |

**Stage 4: Response model**

| Metric | Value |
|---|---|
| Tier 1: P(qualify), with offer / without | 76.4% / 54.3% |
| Tier 1: bunching probability / expected excess | 27.3% / \$14.92 |
| Tier 2: P(qualify), with offer / without | 23.6% / 8.1% |
| Tier 2: bunching probability / expected excess | 48.4% / \$10.12 |
| Tier 3: P(qualify), with offer / without | 6.9% / 1.0% |
| Tier 3: bunching probability / expected excess | 55.4% / \$11.08 |
| Holdout AUC / Brier, this offer type | 0.949 / 0.090 |
| Holdout share just above threshold, predicted / observed | 8.7% / 7.9% |

**Stage 5: Incrementality and guardrails**

| Metric | Value |
|---|---|
| Extra dollars per shopper | \$8.06 |
| Margin on extra spend | \$3.06 |
| Expected reward cost | \$2.01 |
| Net incremental margin ΔGM | \$1.05 |
| Organic subsidy rate, indicator / probabilistic | 30.4% / 44.0% |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| Verdict | LAUNCH |
| Reason | positive margin within guardrails |
| Guardrail: Organic subsidy rate | 30.4% (limit 45%) |
| True net incremental margin | -\$0.01 |
| True extra dollars per shopper | \$5.14 |
| True organic subsidy rate | 54.6% |
| True tier 1 qualification | 71.5% |
| Model margin has the same sign as truth | no |

![Multi-tier 1](outputs/screenshots/flow_multi_tier_1.png)

### Multi-tier spend offer 2: Organic Heavy Buyers: spend \$60 get \$9

```mermaid
flowchart TD
  s1["1. Offer and shoppers<br/>Organic Heavy Buyers: spend USD 60 get USD 9"]
  s2["2. Baseline<br/>unpromoted baseline USD 111.51"]
  s3["3. Offer decomposition<br/>tier 1 needs USD 0.18 more on average"]
  s4["4. Response model<br/>qualify 97% with offer, 92% without"]
  s5["5. Incrementality and guardrails<br/>net margin -USD 8.45 per shopper"]
  s6["6. Decision<br/>REJECT: loses margin"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

**What happens, step by step**

1. **Offer:** spend \$60 get \$9, shown to Organic Heavy Buyers.
2. **Without the offer:** the average shopper would buy \$111.51.
3. **The stretch:** tier 1 needs \$0.18 more on average; 97.5% already qualify.
4. **Response:** tier 1 qualification with / without the offer is 96.5% / 92.1%.
5. **Economics:** margin on extra spend \$0.24 minus reward \$8.69 gives -\$8.45 per shopper.
6. **Decision:** REJECT: loses margin, organic subsidy above limit. The true margin is -\$8.474, so the call is right.

**Stage 1: Offer and shoppers**

| Metric | Value |
|---|---|
| Offer | spend \$60 get \$9 |
| Segment | Organic Heavy Buyers |
| Shoppers scored | 4,000 |
| Gross margin share | 38% |

**Stage 2: Baseline**

| Metric | Value |
|---|---|
| Mean predicted baseline | \$111.51 |
| Segment MAE on control trips | \$21.82 |
| Segment bias (predicted minus observed) | -\$0.02 |
| Model R² on control trips | 0.822 |

**Stage 3: Offer decomposition**

| Metric | Value |
|---|---|
| Tier 1: threshold distance ΔB | \$0.18 |
| Tier 1: median marginal rate r_marg | 900.000 |
| Tier 1: already qualify on baseline | 97.5% |
| Hurdle complexity H | 0.00 |

**Stage 4: Response model**

| Metric | Value |
|---|---|
| Tier 1: P(qualify), with offer / without | 96.5% / 92.1% |
| Tier 1: bunching probability / expected excess | 2.6% / \$54.35 |
| Holdout AUC / Brier, this offer type | 0.949 / 0.090 |
| Holdout share just above threshold, predicted / observed | 8.7% / 7.9% |

**Stage 5: Incrementality and guardrails**

| Metric | Value |
|---|---|
| Extra dollars per shopper | \$0.62 |
| Margin on extra spend | \$0.24 |
| Expected reward cost | \$8.69 |
| Net incremental margin ΔGM | -\$8.45 |
| Organic subsidy rate, indicator / probabilistic | 98.8% / 95.5% |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| Verdict | REJECT |
| Reason | loses margin, organic subsidy above limit |
| Guardrail: Organic subsidy rate | 98.8% (limit 45%) |
| True net incremental margin | -\$8.47 |
| True extra dollars per shopper | \$0.36 |
| True organic subsidy rate | 96.5% |
| True tier 1 qualification | 95.7% |
| Model margin has the same sign as truth | yes |

![Multi-tier 2](outputs/screenshots/flow_multi_tier_2.png)

### Category basket offer 1: Budget Stretchers: buy 4 Household items, get 2% off

```mermaid
flowchart TD
  s1["1. Offer and shoppers<br/>Budget Stretchers: buy 4 Household items, get 2% off"]
  s2["2. Baseline<br/>unpromoted baseline 2.18 units"]
  s3["3. Offer decomposition<br/>tier 1 needs 1.99 units more on average"]
  s4["4. Response model<br/>qualify 26% with offer, 22% without"]
  s5["5. Incrementality and guardrails<br/>net margin USD 0.08 per shopper"]
  s6["6. Decision<br/>LAUNCH"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

**What happens, step by step**

1. **Offer:** buy 4 Household items, get 2% off, shown to Budget Stretchers.
2. **Without the offer:** the average shopper would buy 2.18 units.
3. **The stretch:** tier 1 needs 1.99 units more on average; 11.9% already qualify.
4. **Response:** tier 1 qualification with / without the offer is 26.5% / 21.7%.
5. **Economics:** margin on extra spend \$0.19 minus reward \$0.11 gives \$0.08 per shopper.
6. **Decision:** LAUNCH: positive margin within guardrails. The true margin is -\$0.033, so the call is **wrong**.

**Stage 1: Offer and shoppers**

| Metric | Value |
|---|---|
| Offer | buy 4 Household items, get 2% off |
| Segment | Budget Stretchers |
| Shoppers scored | 4,000 |
| Gross margin share | 44% |

**Stage 2: Baseline**

| Metric | Value |
|---|---|
| Mean predicted baseline | 2.18 units |
| Segment MAE on control trips | 1.18 units |
| Segment bias (predicted minus observed) | -0.01 units |
| Model R² on control trips | 0.660 |

**Stage 3: Offer decomposition**

| Metric | Value |
|---|---|
| Tier 1: threshold distance ΔB | 1.99 units |
| Tier 1: median marginal rate r_marg | 0.036 |
| Tier 1: already qualify on baseline | 11.9% |
| Hurdle complexity H | 0.48 |

**Stage 4: Response model**

| Metric | Value |
|---|---|
| Tier 1: P(qualify), with offer / without | 26.5% / 21.7% |
| Tier 1: bunching probability / expected excess | 39.4% / 1.24 units |
| Holdout AUC / Brier, this offer type | 0.880 / 0.129 |
| Holdout share just above threshold, predicted / observed | 10.6% / 11.2% |

**Stage 5: Incrementality and guardrails**

| Metric | Value |
|---|---|
| Extra units per shopper | 0.08 units |
| Margin on extra spend | \$0.19 |
| Expected reward cost | \$0.11 |
| Net incremental margin ΔGM | \$0.08 |
| Organic subsidy rate, indicator / probabilistic | 35.0% / 81.9% |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| Verdict | LAUNCH |
| Reason | positive margin within guardrails |
| Guardrail: Organic subsidy rate | 35.0% (limit 45%) |
| True net incremental margin | -\$0.03 |
| True extra units per shopper | 0.03 units |
| True organic subsidy rate | 91.7% |
| True tier 1 qualification | 22.9% |
| Model margin has the same sign as truth | no |

![Basket 1](outputs/screenshots/flow_basket_1.png)

### Category basket offer 2: Organic Heavy Buyers: buy 3 Household items, get 25% off

```mermaid
flowchart TD
  s1["1. Offer and shoppers<br/>Organic Heavy Buyers: buy 3 Household items, get 25% off"]
  s2["2. Baseline<br/>unpromoted baseline 5.35 units"]
  s3["3. Offer decomposition<br/>tier 1 needs 0.37 units more on average"]
  s4["4. Response model<br/>qualify 77% with offer, 70% without"]
  s5["5. Incrementality and guardrails<br/>net margin -USD 2.77 per shopper"]
  s6["6. Decision<br/>REJECT: loses margin"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

**What happens, step by step**

1. **Offer:** buy 3 Household items, get 25% off, shown to Organic Heavy Buyers.
2. **Without the offer:** the average shopper would buy 5.35 units.
3. **The stretch:** tier 1 needs 0.37 units more on average; 69.1% already qualify.
4. **Response:** tier 1 qualification with / without the offer is 77.0% / 69.6%.
5. **Economics:** margin on extra spend \$0.33 minus reward \$3.10 gives -\$2.77 per shopper.
6. **Decision:** REJECT: loses margin, organic subsidy above limit. The true margin is -\$2.747, so the call is right.

**Stage 1: Offer and shoppers**

| Metric | Value |
|---|---|
| Offer | buy 3 Household items, get 25% off |
| Segment | Organic Heavy Buyers |
| Shoppers scored | 4,000 |
| Gross margin share | 44% |

**Stage 2: Baseline**

| Metric | Value |
|---|---|
| Mean predicted baseline | 5.35 units |
| Segment MAE on control trips | 2.01 units |
| Segment bias (predicted minus observed) | -0.02 units |
| Model R² on control trips | 0.660 |

**Stage 3: Offer decomposition**

| Metric | Value |
|---|---|
| Tier 1: threshold distance ΔB | 0.37 units |
| Tier 1: median marginal rate r_marg | 402.927 |
| Tier 1: already qualify on baseline | 69.1% |
| Hurdle complexity H | 0.42 |

**Stage 4: Response model**

| Metric | Value |
|---|---|
| Tier 1: P(qualify), with offer / without | 77.0% / 69.6% |
| Tier 1: bunching probability / expected excess | 11.5% / 4.13 units |
| Holdout AUC / Brier, this offer type | 0.880 / 0.129 |
| Holdout share just above threshold, predicted / observed | 10.6% / 11.2% |

**Stage 5: Incrementality and guardrails**

| Metric | Value |
|---|---|
| Extra units per shopper | 0.14 units |
| Margin on extra spend | \$0.33 |
| Expected reward cost | \$3.10 |
| Net incremental margin ΔGM | -\$2.77 |
| Organic subsidy rate, indicator / probabilistic | 84.3% / 90.5% |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| Verdict | REJECT |
| Reason | loses margin, organic subsidy above limit |
| Guardrail: Organic subsidy rate | 84.3% (limit 45%) |
| True net incremental margin | -\$2.75 |
| True extra units per shopper | 0.02 units |
| True organic subsidy rate | 98.8% |
| True tier 1 qualification | 69.1% |
| Model margin has the same sign as truth | yes |

![Basket 2](outputs/screenshots/flow_basket_2.png)

### Fixed-price bundle 1: Organic Heavy Buyers: Clean Home bundle

```mermaid
flowchart TD
  s1["1. Offer and shoppers<br/>Organic Heavy Buyers: Clean Home bundle"]
  s2["2. Baseline<br/>without bundle: 51% buy something"]
  s3["3. Offer decomposition<br/>affinity-adjusted saving USD 20.79"]
  s4["4. Response model<br/>23% choose a bundle"]
  s5["5. Incrementality and guardrails<br/>net margin USD 0.500 per shopper"]
  s6["6. Decision<br/>LAUNCH"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

**What happens, step by step**

1. **Offer:** Clean Home trio at \$14.46 (separately \$17.63), shown to Organic Heavy Buyers.
2. **Without the bundle:** 51.0% buy something and 2.0% buy all three separately.
3. **The deal:** saves \$3.17 against buying separately.
4. **Response:** duo / trio chosen by 16.4% / 6.1%.
5. **Economics:** 0.513 bundle units per shopper, -0.145 separate units, ratio 0.282, net margin \$0.500.
6. **Decision:** LAUNCH: positive margin within guardrails. The true margin is \$0.512, so the call is right.

**Stage 1: Offer and shoppers**

| Metric | Value |
|---|---|
| Offer | Clean Home trio at \$14.46 (separately \$17.63) |
| Segment | Organic Heavy Buyers |
| Shoppers scored | 4,000 |
| Component prices | \$5.83, \$4.95, \$6.85 |
| Duo / trio price | \$9.49 / \$14.46 |

**Stage 2: Baseline**

| Metric | Value |
|---|---|
| Buy nothing | 49.0% |
| Buy a la carte | 51.0% |
| Buy all three separately | 2.0% |

**Stage 3: Offer decomposition**

| Metric | Value |
|---|---|
| List savings | \$3.17 |
| PMI of the components | 5.56 |
| Bundle price advantage ΔP_B | \$20.79 |

**Stage 4: Response model**

| Metric | Value |
|---|---|
| P(bundle), duo / trio | 16.4% / 6.1% |
| P(a la carte) with bundle | 38.1% |
| Inclusive value, nest A / nest B | 0.07 / -1.41 |
| Fitted λ_A / λ_B (truth) | 0.701 / 0.499 (0.7 / 0.5) |
| Fitted price sensitivity β (truth) | 0.412 (0.4) |
| Holdout negative log likelihood | 1.2066 |

**Stage 5: Incrementality and guardrails**

| Metric | Value |
|---|---|
| Units sold through bundles per shopper | 0.513 |
| Change in a la carte units | -0.145 |
| Cannibalization ratio BCR | 0.282 |
| Net incremental margin ΔGM | \$0.500 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| Verdict | LAUNCH |
| Reason | positive margin within guardrails |
| Guardrail: Cannibalization ratio | 0.28 (limit 0.65) |
| True net incremental margin | \$0.512 |
| True cannibalization ratio | 0.286 |
| True P(bundle) | 23.4% |
| Model margin has the same sign as truth | yes |

![Bundle 1](outputs/screenshots/flow_bundle_1.png)

### Fixed-price bundle 2: Organic Heavy Buyers: Pasta Dinner bundle

```mermaid
flowchart TD
  s1["1. Offer and shoppers<br/>Organic Heavy Buyers: Pasta Dinner bundle"]
  s2["2. Baseline<br/>without bundle: 84% buy something"]
  s3["3. Offer decomposition<br/>affinity-adjusted saving USD 11.34"]
  s4["4. Response model<br/>45% choose a bundle"]
  s5["5. Incrementality and guardrails<br/>net margin -USD 0.142 per shopper"]
  s6["6. Decision<br/>REJECT: loses margin"]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6
```

**What happens, step by step**

1. **Offer:** Pasta Dinner trio at \$7.04 (separately \$8.58), shown to Organic Heavy Buyers.
2. **Without the bundle:** 83.9% buy something and 36.4% buy all three separately.
3. **The deal:** saves \$1.54 against buying separately.
4. **Response:** duo / trio chosen by 16.5% / 28.5%.
5. **Economics:** 1.185 bundle units per shopper, -0.733 separate units, ratio 0.618, net margin -\$0.142.
6. **Decision:** REJECT: loses margin. The true margin is -\$0.140, so the call is right.

**Stage 1: Offer and shoppers**

| Metric | Value |
|---|---|
| Offer | Pasta Dinner trio at \$7.04 (separately \$8.58) |
| Segment | Organic Heavy Buyers |
| Shoppers scored | 4,000 |
| Component prices | \$2.10, \$2.93, \$3.55 |
| Duo / trio price | \$4.43 / \$7.04 |

**Stage 2: Baseline**

| Metric | Value |
|---|---|
| Buy nothing | 16.1% |
| Buy a la carte | 83.9% |
| Buy all three separately | 36.4% |

**Stage 3: Offer decomposition**

| Metric | Value |
|---|---|
| List savings | \$1.54 |
| PMI of the components | 6.36 |
| Bundle price advantage ΔP_B | \$11.34 |

**Stage 4: Response model**

| Metric | Value |
|---|---|
| P(bundle), duo / trio | 16.5% / 28.5% |
| P(a la carte) with bundle | 45.6% |
| Inclusive value, nest A / nest B | 2.45 / 3.35 |
| Fitted λ_A / λ_B (truth) | 0.701 / 0.499 (0.7 / 0.5) |
| Fitted price sensitivity β (truth) | 0.412 (0.4) |
| Holdout negative log likelihood | 1.2066 |

**Stage 5: Incrementality and guardrails**

| Metric | Value |
|---|---|
| Units sold through bundles per shopper | 1.185 |
| Change in a la carte units | -0.733 |
| Cannibalization ratio BCR | 0.618 |
| Net incremental margin ΔGM | -\$0.142 |

**Stage 6: Decision**

| Metric | Value |
|---|---|
| Verdict | REJECT |
| Reason | loses margin |
| Guardrail: Cannibalization ratio | 0.62 (limit 0.65) |
| True net incremental margin | -\$0.140 |
| True cannibalization ratio | 0.616 |
| True P(bundle) | 45.2% |
| Model margin has the same sign as truth | yes |

![Bundle 2](outputs/screenshots/flow_bundle_2.png)
<!-- flows:end -->

## Workbench screenshots

Regenerated by `scripts/capture_screenshots.py`. The six flow screenshots appear with their flows above.

| Tab | Screenshot |
|---|---|
| Executive Overview | ![Executive Overview](outputs/screenshots/tab1_executive_overview.png) |
| Offer Decomposer | ![Offer Decomposer](outputs/screenshots/tab2_offer_decomposer.png) |
| Bunching Simulator | ![Bunching Simulator](outputs/screenshots/tab3_bunching_simulator.png) |
| Bundle Lab | ![Bundle Lab](outputs/screenshots/tab4_bundle_lab.png) |
| Offer Optimizer | ![Offer Optimizer](outputs/screenshots/tab5_offer_optimizer.png) |
| End-to-End Flow | ![End-to-End Flow](outputs/screenshots/tab6_end_to_end_flow.png) |
| Swagger API docs | ![Swagger](outputs/screenshots/swagger_apidocs.png) |

## Layout

```text
config/config.yaml          hyperparameters, GPU switch, economics, guardrails
src/utils/                  config, device detection, logging
src/data/                   synthetic generator
src/features/               offer schemas and structural features (shared by every consumer)
src/models/                 baseline (XGBoost), hurdle + bunching, nested logit, optimizer
src/evaluation/             metrics and plots
src/serving.py              loads artifacts; used by the API and the UI
src/flow.py                 end-to-end examples with metrics per stage (UI tab and this README)
src/model_comparison.py     each model against simpler alternatives, per stage
presentation/               slide deck and its build script
src/formulas.py             equations and parameter tables (source for the UI and these docs)
src/api/app.py              Flask API with Swagger
src/ui/streamlit_app.py     six-tab workbench
scripts/                    run_e2e.sh, capture_screenshots.py, build_docs.py
tests/                      unit and API tests
outputs/                    models, plots, feature_visualizations, screenshots, metrics, logs
```

System design and API reference: [ARCHITECTURE.md](ARCHITECTURE.md).

## Mathematical formulation

<!-- formulas:start -->
### 1. Structural offer decomposition

#### Threshold distance

```math
\Delta B_{u,m} = \max\left(0,\; T_m - \hat{B}^0_{u,t}\right)
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`\Delta B_{u,m}`$ | $`[0,\infty)`$, $ or units | Stretch needed to unlock tier $`m`$; 0 marks an organic qualifier |
| $`T_m`$ | $`(0,\infty)`$, $ or units | Threshold of tier $`m`$ |
| $`\hat{B}^0_{u,t}`$ | $`[0,\infty)`$, $ or units | Predicted unpromoted basket spend or category quantity on trip $`t`$ |

#### Marginal discount rate

```math
r_{marg,u,m} = \frac{R_m}{\Delta B_{u,m} + \epsilon}
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`r_{marg,u,m}`$ | $`(0,\infty)`$, dollars per dollar | Savings rate earned on the stretch alone |
| $`R_m`$ | $`(0,\infty)`$, $ | Reward at tier $`m`$; a $`d_m`$ percent-off offer has $`R_m = d_m T_m`$ (times unit price for unit hurdles) |
| $`\epsilon`$ | $`10^{-2}`$ | Floor that keeps organic qualifiers finite |

For unit hurdles $`\Delta B`$ is multiplied by the category unit price, so the rate stays dollars per dollar.
The network receives $`\ln(1 + r_{marg})`$ because the raw value reaches $`R_m/\epsilon`$.

#### Hurdle complexity score

```math
H_m = w_1 I(\text{MultiCategory}_m) + w_2 I(\text{ExactSKU}_m) + w_3 \ln(1 + T_{m,units})
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`H_m`$ | $`[0,\infty)`$ | Search and attention friction of qualifying |
| $`I(\cdot)`$ | $`\{0,1\}`$ | 1 when the condition holds |
| $`T_{m,units}`$ | units | Distinct unit count required (0 for spend hurdles) |
| $`w_1, w_2, w_3`$ | $`0.5, 1.0, 0.3`$ | Friction weights |

#### Bundle price advantage

```math
\Delta P_B = \left(\sum_{k \in B} P_k - P_{bundle}\right)\left(1 + PMI(B)\right), \qquad PMI(B) = \ln\frac{P(B)}{\prod_{k \in B} P(k)}
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`\Delta P_B`$ | $ | Affinity-adjusted saving of the bundle over its components |
| $`P_k`$ | $ | Regular price of component $`k`$ |
| $`P_{bundle}`$ | $ | Fixed bundle price |
| $`P(B), P(k)`$ | $`[0,1]`$ | Share of receipts holding all of $`B`$, or item $`k`$ |
| $`PMI(B)`$ | nats | Natural co-purchase affinity of the components |

### 2. Two-part hurdle and threshold bunching

#### Part 1: tier qualification

```math
P(B_{u,t} \ge T_m \mid x_{u,t}, Offer_m) = 1 - (1 - P^0_{u,m})\left(1 - \sigma\left(f_\theta\left(\hat{B}^0_{u,t}, \Delta B_{u,m}, r_{marg,u,m}, H_m, \eta_u\right)\right)\right), \quad \sigma(z) = \frac{1}{1+e^{-z}}
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`B_{u,t}`$ | $ or units | Realized basket of shopper $`u`$ on trip $`t`$ |
| $`P^0_{u,m}`$ | $`[0,1]`$ | Chance of clearing $`T_m`$ with no offer, from control-trip residuals; set to 0 for unit hurdles, where a Poisson floor was too coarse |
| $`f_\theta`$ | $`\mathbb{R}`$ | Network, non-decreasing in $`r_{marg}`$, non-increasing in $`\Delta B`$ and $`H`$ |
| $`\eta_u`$ | $`\mathbb{R}`$ | Shopper promotion-sensitivity embedding (segment prior plus shrunk shopper offset) |
| $`\sigma`$ | $`(0,1)`$ | Logistic link; $`\sigma(f_\theta)`$ is the chance the offer moves a shopper who would have fallen short |

**Departure from the original specification**, which set $`P = \sigma(f_\theta)`$. That form let offer features push
the probability of clearing a threshold through ordinary variation towards zero, and was miscalibrated.

#### Part 2: excess spend above the threshold, $`E_{u,t} = B_{u,t} - T_m \ge 0`$

```math
p(E \mid B \ge T_m) = \pi_{bunch}(z)\,\mathrm{HalfNormal}(E;\sigma_0) + \left(1-\pi_{bunch}(z)\right)\mathrm{Gamma}(E;\alpha(z),\beta(z))
```

```math
E[E \mid B \ge T_m] = \pi_{bunch}(z)\sqrt{\frac{2}{\pi}}\,\sigma_0 + \left(1-\pi_{bunch}(z)\right)\frac{\alpha(z)}{\beta(z)}
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`E_{u,t}`$ | $`[0,\infty)`$ | Spend or units beyond the threshold |
| $`\pi_{bunch}(z)`$ | $`(0,1)`$ | Chance a qualifier adds filler only and lands just above $`T_m`$ |
| $`\sigma_0`$ | $`[0.5, 2.0]`$ | Width of the bunching spike (learned, one per hurdle type) |
| $`\alpha(z), \beta(z)`$ | $`\alpha \ge 1`$, $`\beta > 0`$ | Gamma shape and rate of organic overspend |
| $`z_{u,t}`$ | vector | Baseline state and decomposed offer features |

Unit excess is dequantized with uniform noise during fitting and shifted back by 0.5 on output.

### 3. Nested logit bundle choice

Nest $`A`$ holds individual items (and all of them bought separately), nest $`B`$ the duo and trio bundles.

#### Bundle utility

```math
V_{u,B} = \sum_{k \in B}\alpha_{u,k} + \delta_{synergy} - \beta_{u,p}P_{bundle} - \gamma_{friction}I(\text{Unwanted}_u \in B)
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`V_{u,B}`$ | utils | Deterministic utility of bundle $`B`$ |
| $`\alpha_{u,k}`$ | $`\mathbb{R}`$ | Intrinsic utility of item $`k`$: item intercept, segment offset and category affinity |
| $`\delta_{synergy}`$ | $`\mathbb{R}`$ | Value of buying a named combo (one per segment) |
| $`\beta_{u,p}`$ | $`>0`$, utils per $ | Price sensitivity |
| $`\gamma_{friction}`$ | $`\ge 0`$ | Penalty when the bundle forces an item with affinity below $`\tau_{min}`$ |

#### Inclusive value and choice probability

```math
I_{u,N} = \ln\sum_{j \in N}\exp\left(\frac{V_{u,j}}{\lambda_N}\right), \quad N \in \{A,B\}
```

```math
P_u(\text{Bundle } B) = \frac{\exp(V_{u,B}/\lambda_B)}{\exp(I_{u,B})} \cdot \frac{\exp(\lambda_B I_{u,B})}{1 + \exp(\lambda_A I_{u,A}) + \exp(\lambda_B I_{u,B})}
```

| Symbol | Domain / units | Economic meaning |
|---|---|---|
| $`I_{u,N}`$ | utils | Expected maximum utility of nest $`N`$ |
| $`\lambda_N`$ | $`(0,1]`$ | Dissimilarity; near 0 means close substitutes within the nest |
| $`P_u`$ | $`(0,1)`$ | Probability the shopper picks the bundle |
| $`1`$ in the denominator | | No-purchase option with utility 0. **Added to the original specification**: without it total demand is fixed and a bundle cannot grow the category |

### 4. Incrementality and guardrails

#### Bunching calibration error

```math
BCE = \left|\hat{P}\left(B_{u,t} \in [T_m, 1.05\,T_m]\right) - P_{obs}\left(B_{u,t} \in [T_m, 1.05\,T_m]\right)\right|
```

| Symbol | Domain | Meaning |
|---|---|---|
| $`\hat{P}`$ | $`[0,1]`$ | Model mass in the 5% window above $`T_m`$ (at least one unit for unit hurdles) |
| $`P_{obs}`$ | $`[0,1]`$ | Observed share of holdout trips in that window |

#### Organic subsidy rate

```math
OSR = \frac{\sum_{u,t} I(\hat{B}^0_{u,t} \ge T_m)\,P_{qual,u,m}\,R_m}{\sum_{u,t} P_{qual,u,m}\,R_m}
```

| Symbol | Domain | Meaning |
|---|---|---|
| $`OSR`$ | $`[0,1]`$ | Share of reward dollars paid to shoppers whose baseline already cleared $`T_m`$ |
| $`P_{qual,u,m}`$ | $`[0,1]`$ | Probability of being paid tier $`m`$ |

This indicator form treats the baseline as certain and so **understates** subsidy: many shoppers clear the
threshold through ordinary trip-to-trip variation. `osr_probabilistic` replaces
$`I(\cdot)P_{qual}`$ with the probability of qualifying without the offer and is reported beside it.

#### Expected incremental gross margin

```math
\Delta GM_{u,m} = E\left[\left(B_{u,t} - \hat{B}^0_{u,t}\right)\bar{m}_{cat}\right] - P_{qual,u,m}R_m
```

The expectation is estimated from the shoppers the offer moves:

```math
E[B - B^0] = \sum_m (q_m - o_m)(T_m + \bar{E}^{move}_m) - (P_1 - P^0_1)\left[a + \kappa (T_1 - a)\right]
```

| Symbol | Domain / units | Meaning |
|---|---|---|
| $`\Delta GM_{u,m}`$ | $ | Net expected margin per exposed shopper |
| $`\bar{m}_{cat}`$ | $`(0,1)`$ | Gross margin share (0.38 store-wide) |
| $`q_m, o_m`$ | $`[0,1]`$ | Chance that tier $`m`$ is the highest reached, with and without the offer |
| $`\bar{E}^{move}_m`$ | $`\ge 0`$ | Excess above $`T_m`$ of a shopper who had to stretch |
| $`P_1, P^0_1`$ | $`[0,1]`$ | Chance of reaching the first tier with and without the offer |
| $`a`$ | $ or units | $`E[Y \mid Y < T_1]`$, mean no-offer outcome below the threshold |
| $`\kappa`$ | $`[0,1]`$ | How close to the threshold moved shoppers already were, fitted on training outcomes |

#### Bundle cannibalization ratio

```math
BCR = \frac{-\Delta Q_{a\,la\,carte}}{\Delta Q_{bundle}}
```

| Symbol | Domain / units | Meaning |
|---|---|---|
| $`\Delta Q_{bundle}`$ | $`>0`$, units | Units sold through bundles |
| $`\Delta Q_{a\,la\,carte}`$ | $`\le 0`$, units | Change in standalone component units |
| $`BCR`$ | $`[0,1]`$ | 1 = pure cannibalization, 0 = fully incremental, below 0.65 = strong expansion |

**Correction to the original specification.** It wrote $`\Delta Q_b / (\Delta Q_b + \Delta Q_a)`$, which divides
by zero under pure cannibalization instead of giving 1. The ratio above matches the stated reading.
<!-- formulas:end -->
