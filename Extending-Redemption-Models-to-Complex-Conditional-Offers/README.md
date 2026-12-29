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

Every model against simpler alternatives on the same holdout (`python -m src.model_comparison`).

### Stage 2: baseline spend on control trips

| model | mae | rmse | r2 | bias |
|---|---|---|---|---|
| Segment average | 17.51 | 26.41 | 0.5476 | -0.1264 |
| Shopper historical mean | 10.76 | 16.45 | 0.8245 | -2.085 |
| XGBoost (used) | 10.75 | 16.39 | 0.8258 | -0.05646 |

### Stage 4: tier qualification

| model | auc | brier | log loss | calibration error | reward violations |
|---|---|---|---|---|---|
| No-offer floor only | 0.9447 | 0.1043 | 0.3698 | 0.08898 | 0 |
| Logistic regression | 0.9483 | 0.08489 | 0.2736 | 0.01072 | 0.004084 |
| XGBoost classifier | 0.951 | 0.08321 | 0.264 | 0.003218 | 0.1509 |
| Hurdle net, pure sigmoid (spec) | 0.9317 | 0.09983 | 0.3584 | 0.05109 | 0 |
| Hurdle net with floor (used) | 0.9408 | 0.09522 | 0.3169 | 0.04944 | 0 |

### Stage 4: amount above a spend threshold

| model | excess mae | window predicted | window observed | window error |
|---|---|---|---|---|
| Segment empirical average | 21.38 | 0.08013 | 0.08015 | 2.332e-05 |
| Single Gamma | 27.04 | 0.06484 | 0.08015 | 0.01531 |
| HalfNormal + Gamma mixture (used) | 17.25 | 0.08646 | 0.08015 | 0.006308 |

### Stage 4: bundle choice

| model | nll | bundle share predicted | bcr | delta gm | bundle share observed |
|---|---|---|---|---|---|
| Segment x family shares | 1.342 | 0.2307 | - | - | 0.234 |
| Multinomial logit | 1.217 | 0.2317 | 0.4026 | 0.01892 | 0.234 |
| Nested logit (used) | 1.207 | 0.2314 | 0.3951 | 0.02312 | 0.234 |
| Synthetic truth | 1.206 | 0.234 | 0.3956 | 0.02333 | 0.234 |

### Stage 5: extra spend per exposed spend-offer trip

| model | estimate | truth | error |
|---|---|---|---|
| Credit redeemers' spend above baseline | 4.612 | 3.235 | 1.377 |
| Exposed spend minus model baseline | 3.159 | 3.235 | -0.07506 |
| Mover-based estimator (used) | 4.481 | 3.235 | 1.247 |
| Randomized control difference | 2.924 | 3.235 | -0.3101 |

### Stage 6: decision rules over every candidate offer and segment

| model | cases | launched | accuracy | precision | true margin |
|---|---|---|---|---|---|
| Launch everything | 92 | 92 | 0.413 | 0.413 | -39.9 |
| Launch if uptake >= 25% | 92 | 51 | 0.2935 | 0.2353 | -41.55 |
| Launch if model margin > 0 | 92 | 51 | 0.8587 | 0.7451 | 5.395 |
| Model margin > 0 and guardrails (used) | 92 | 46 | 0.8478 | 0.7609 | 5.592 |
| Perfect foresight | 92 | 38 | 1 | 1 | 6.642 |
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
src/model_comparison.py      each model against simpler alternatives, per stage
presentation/                slide deck and its build script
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
