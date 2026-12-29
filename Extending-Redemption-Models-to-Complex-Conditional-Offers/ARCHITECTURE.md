# Architecture

## Data flow

```mermaid
flowchart LR
  G[synthetic_generator] --> D[(trips, shoppers, receipts, bundle events)]
  D --> B[XGBoost baseline<br/>control trips only]
  B --> H[hurdle + bunching net]
  F[offer_decomposer] --> H
  D --> N[nested logit MLE]
  H --> O[offer optimizer]
  H --> E[metrics + plots]
  N --> E
  H --> S[serving.Service]
  N --> S
  O --> S
  S --> A[Flask API]
  S --> U[Streamlit]
  S --> W[flow.py<br/>stage-by-stage examples]
  W --> K[model_comparison.py<br/>per-stage alternatives]
  W --> U
```

## Design decisions

**No leakage into the baseline.** It is fitted on randomized control trips. Control trips get out-of-fold
predictions; exposed trips are scored by a model that never saw them. Its only shopper information is
pre-period history.

**One feature definition.** `hurdle_features` is a torch function used by training, evaluation, serving and the
optimizer, so they cannot drift apart.

**Monotonicity by construction.** The qualification network multiplies monotone inputs by `softplus` weights and
uses `tanh` activations. Context (hurdle type, threshold size, segment) enters as an unconstrained bias. The same
network cannot say that a bigger reward lowers redemption.

**Multi-tier ladders.** Tiers are cumulative. Probabilities are made non-increasing across tiers, and a shopper is
paid only the highest tier reached: `q_m = P_m - P_{m+1}`.

**Incrementality.** The offer's lift is computed from the shoppers it moves. Their no-offer spend is not observed,
so one parameter per hurdle type (`kappa`) places them between the average below-threshold shopper and the
threshold. It is fitted on training outcomes and control-trip residuals, never on the synthetic truth. This is the
weakest link in the economics; the results table measures the error.

**Optimizer.** A coarse grid over thresholds and reward rates (ladders for 2 or 3 tiers), then a fine grid around
the best point for spend offers. Candidates are evaluated in batches on the GPU. It searches only the thresholds and
reward rates present in training, requires a minimum redemption rate, and applies the OSR limit. Because the
objective is piecewise and noisy, this is a search, not a proof of optimality.

## GPU use

| Component | GPU path | Fallback |
|---|---|---|
| Baseline | XGBoost `tree_method="hist", device="cuda"` | retries on CPU if CUDA fails |
| Hurdle network, nested logit | PyTorch tensors on CUDA | CPU when unavailable |
| Optimizer | batched candidate x shopper x tier tensors | CPU |

Set `gpu.use_gpu: false` or `CUDA_VISIBLE_DEVICES=""` to force CPU. Seeds are fixed at 42 for `random`, NumPy and
torch; GPU kernels can still differ slightly between runs.

## API

Base URL `http://127.0.0.1:5001`, interactive documentation at `/apidocs`. It binds to localhost and has no
authentication: add both a reverse proxy and authentication before exposing it.

| Method and path | Body | Returns |
|---|---|---|
| `GET /health` | none | status, CUDA availability, GPU name, artifact versions |
| `POST /api/v1/decompose-offer` | `offer`, `shopper` | ΔB, r_marg, H per tier, or ΔP_B for bundles |
| `POST /api/v1/predict-hurdle` | `offer`, `shopper` | P_qual, π_bunch, expected excess and incremental spend, OSR, ΔGM |
| `POST /api/v1/predict-bundle` | `family_id`, optional prices, `delta_synergy`, `lambda_a`, `lambda_b` | shares with and without the bundle, I_A, I_B, BCR, ΔGM |
| `POST /api/v1/optimize-offer` | `offer_type`, `segment`, `category`, `n_tiers`, `tau_osr`, `margin` | best ladder, frontier, advice |

### Offer schemas

```json
{"type": "multi_tier", "tiers": [{"threshold": 60, "reward": 3}], "multi_category": false, "exact_sku": false}
{"type": "basket", "category": "Snacks", "min_units": 4, "discount_pct": 0.2}
{"type": "bundle", "family_id": 0, "variant": "trio", "bundle_price": 8.5}
```

A bundle may instead give `component_prices` and `bundle_price`, with `component_probs` and `joint_prob` for PMI.

### Shopper state

`shopper_id`, or `segment` with `baseline_spend` / `baseline_units`, or a segment alone (a sample of that segment),
or nothing (a sample of all shoppers).

### Errors

Invalid input returns HTTP 400 with `{"error": ..., "details": [...]}`. Unknown fields are rejected. Unexpected
failures return 500 with a generic message; the trace goes to `outputs/logs/api.log`.

## Logging

Console lines are human-readable. `outputs/logs/pipeline.log` and `api.log` hold one JSON object per line.

## Mathematical derivations

The nested logit probability factorizes as P(j) = P(j | N) · P(N). Within nest N the choice is a logit on
V_j / λ_N, whose log-sum is I_N. The nest choice is a logit on λ_N I_N against the no-purchase option (value 0).
At λ_N = 1 the model collapses to a multinomial logit.

The mixture mean follows from E[HalfNormal(σ)] = σ·√(2/π) and E[Gamma(α, β)] = α/β.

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

## Latest results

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
