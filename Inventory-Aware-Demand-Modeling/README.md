# Inventory-Aware Demand Modeling and Scarcity-Constrained Price Optimization

When a product stocks out, point-of-sale data records what was on the shelf, not what customers wanted.
A model trained on raw sales then learns that promotions lift demand less than they do, gets price
elasticity wrong and misprices scarce stock. This project treats stockout days as **right-censored**
observations, recovers latent demand, and prices limited inventory with an explicit shadow price.

Everything runs on synthetic data with known ground truth, on an NVIDIA GPU when one is present and on CPU otherwise.

## Quick start

```bash
bash run_e2e.sh                      # install, train, serve, test, screenshot (Git Bash or Linux)
IAP_SKIP_INSTALL=1 bash run_e2e.sh   # rerun without reinstalling
```

Python 3.10 or newer is required. The script creates `.venv` with `--system-site-packages`, so an interpreter that
already has CUDA PyTorch avoids a large download: `IAP_PYTHON=/path/to/python bash run_e2e.sh`.
Individual pieces:

```bash
python -m src.pipeline.train_and_evaluate    # data, training, optimization, plots, metrics
python -m src.pipeline.flow                  # end-to-end flow examples and stage metrics
python -m api.app                            # http://127.0.0.1:5000/apidocs/
streamlit run ui/streamlit_app.py            # http://127.0.0.1:8501
python -m pytest -q tests
```

## Architecture

```mermaid
flowchart LR
    S[Simulator<br/>NegBin demand, promos, replenishment] --> F[Feature engineering]
    F --> C[Censored Poisson and NegBin<br/>PyTorch]
    F --> B[XGBoost Naive and Drop-OOS<br/>plus uncensored Poisson]
    C --> P[Lagrangian pricer<br/>batched bisection]
    B --> P
    P --> E[Evaluation in the true simulator]
    E --> O[(outputs/)]
    O --> A[Flask API] --> U[Streamlit UI]
```

```text
configs/config.yaml        all hyperparameters, regimes, price bounds, paths
src/data/                  simulator and features
src/models/                censored likelihood models and baselines
src/optimization/          shadow-price solver
src/evaluation/            metrics and figures
src/pipeline/              training pipeline, end-to-end flows, online inference, README updater
api/app.py                 REST API with Swagger docs
ui/streamlit_app.py        six-tab workbench
tests/                     pytest suite and Playwright screenshot capture
outputs/                   models, plots, feature_visualizations, screenshots, metrics, logs
```

## Mathematical formulation

### A. Data generating and right-censoring process

```math
y_{i,t}=\min\left(D_{i,t},\,I^{\text{start}}_{i,t}\right),\qquad s_{i,t}=\mathbb{I}\left(I^{\text{end}}_{i,t}=0\;\lor\;y_{i,t}\ge I^{\text{start}}_{i,t}\right)
```

| Symbol | Domain | Units | Business meaning |
|---|---|---|---|
| $y_{i,t}$ | $\mathbb{Z}_{\ge0}$ | units | Observed POS units sold for SKU $i$ on day $t$ |
| $D_{i,t}$ | $\mathbb{Z}_{\ge0}$ | units | True latent customer demand, never observed directly |
| $I^{\text{start}}_{i,t}, I^{\text{end}}_{i,t}$ | $\mathbb{Z}_{\ge0}$ | units | On-hand inventory at the start and end of the day |
| $s_{i,t}$ | $\{0,1\}$ | flag | 1 when the day is right-censored (demand may have exceeded sales) |

Demand is drawn from a Negative Binomial around the structural mean below. Stock follows a weekly
order-up-to policy sized on non-promotional demand, calibrated so that 10%, 25% or 40% of SKU-days are censored.

### B. Structural demand and censored likelihood

```math
\mu_{i,t}=\exp\left(\alpha_i+\beta_i\ln p_{i,t}+\boldsymbol{\gamma}^\top\mathbf{x}_{i,t}\right),\qquad \beta_i=-\mathrm{softplus}(\tilde\beta_i)<0
```

```math
\ln\mathcal{L}(\theta)=\sum_{s_{i,t}=0}\ln P(D_{i,t}=y_{i,t}\mid\mu_{i,t},\phi)+\sum_{s_{i,t}=1}\ln P(D_{i,t}\ge y_{i,t}\mid\mu_{i,t},\phi)
```

```math
P_{\text{Pois}}(D\ge y\mid\mu)=\frac{\gamma(y,\mu)}{\Gamma(y)}=\mathrm{gammainc}(y,\mu),\qquad P_{\text{NB}}(D\ge y\mid\mu,\phi)=I_{\frac{\mu}{\mu+\phi}}(y,\phi)
```

| Symbol | Domain | Units | Business meaning |
|---|---|---|---|
| $\mu_{i,t}$ | $>0$ | units/day | Expected unconstrained demand rate |
| $\alpha_i$ | $\mathbb{R}$ | log units | SKU baseline log-demand intercept |
| $\beta_i$ | $<0$ | none | SKU own-price elasticity, negative by construction |
| $p_{i,t}$ | $>0$ | USD/unit | Retail selling price |
| $\mathbf{x}_{i,t}$ | $\mathbb{R}^K$ | mixed | Promo depth, display, feature, weekend, annual and weekly seasonality |
| $\boldsymbol{\gamma}$ | $\mathbb{R}^K$ | log units | Covariate effects |
| $\phi$ | $>0$ | none | NB dispersion, $\mathrm{Var}(D)=\mu+\mu^2/\phi$ |
| $\theta$ | | | All learnable parameters $\{\boldsymbol{\alpha},\tilde{\boldsymbol{\beta}},\boldsymbol{\gamma},\phi\}$ |
| $\gamma(y,\mu), \Gamma(y)$ | $>0$ | none | Lower incomplete and complete gamma functions |
| $I_x(a,b)$ | $[0,1]$ | none | Regularized incomplete beta function |

Implementation notes:

* **Which incomplete gamma.** $P(D\ge y)$ is the *lower* regularized gamma, `torch.special.gammainc`.
  `gammaincc` is its complement, $P(D<y)$. The tests check the survival probability against direct summation.
* **Incomplete beta.** PyTorch has none, so `censored_demand.py` evaluates a vectorized continued fraction with a
  custom `autograd.Function`: analytic gradient in $\mu$, central difference in $\phi$.
* **Deep tail.** When $y\gg\mu$ the Poisson survival underflows, and a log-space series takes over.
* **Pooling.** SKU intercepts and elasticities are shrunk toward their population means.
* **Precision.** The linear predictor runs under mixed precision; the likelihood is evaluated in float64.

### C. Scarcity-constrained price optimization

```math
\max_{\{p_t\}}\sum_{t=1}^{T}(p_t-c)\,\hat D_t(p_t)\quad\text{s.t.}\quad\sum_{t=1}^{T}\hat D_t(p_t)\le I_{\text{total}},\quad p_t\in[p_{\min},p_{\max}]
```

```math
\mathcal{L}(p_{1:T},\lambda_{\text{inv}})=\sum_{t=1}^{T}\left(p_t-(c+\lambda_{\text{inv}})\right)\hat D_t(p_t)+\lambda_{\text{inv}}I_{\text{total}},\qquad\lambda_{\text{inv}}\ge0
```

```math
\lambda_{\text{inv}}^*\left(\sum_{t=1}^{T}\hat D_t(p_t^*(\lambda_{\text{inv}}^*))-I_{\text{total}}\right)=0
```

```math
p_t^*(\lambda)=\mathrm{clip}\left(\frac{\beta(c+\lambda)}{1+\beta},\,p_{\min},\,p_{\max}\right)\ (\beta<-1),\qquad p_t^*=p_{\max}\ (\beta\ge-1)
```

| Symbol | Domain | Units | Business meaning |
|---|---|---|---|
| $T$ | $\mathbb{Z}_{>0}$ | days | Selling horizon before the next replenishment or markdown |
| $p_t$ | $[p_{\min},p_{\max}]$ | USD/unit | Decision price on horizon day $t$ |
| $c$ | $\ge0$ | USD/unit | Unit landed cost of goods |
| $\hat D_t(p)$ | $>0$ | units/day | Unconstrained expected demand at price $p$ |
| $I_{\text{total}}$ | $\ge0$ | units | Stock allocatable across the whole horizon |
| $\lambda_{\text{inv}}$ | $\ge0$ | USD/unit | Shadow price of scarce stock, an opportunity cost added to $c$ |

How to read the solution:

* $\lambda=0$: stock is not binding and the usual markup price applies.
* $\lambda>0$: price as if each unit cost $c+\lambda$, so that expected demand equals the stock.
* **Rationed**: demand exceeds stock even at $p_{\max}$. Price cannot ration it, so $p=p_{\max}$,
  $\lambda=p_{\max}-c$ and complementary slackness does not apply.
* The stock is one pool for the horizon (there is no per-day $I_t$).
* With constant elasticity and a shared pool the optimal price is **the same on every day**. Demand
  varies by day; the price does not.

The solver bisects $\lambda$ for all SKUs at once on the GPU. XGBoost policies use the same bisection over a price grid.

## Evaluation design

| Model | Sees stockouts as | Purpose |
|---|---|---|
| Naive XGBoost | ordinary sales | what many pipelines do |
| Drop-OOS XGBoost | deleted rows | the common patch |
| Uncensored Poisson | ordinary sales | same structure as the censored model, isolates the likelihood |
| Censored Poisson and NegBin | right-censored | proposed |
| Oracle | true demand parameters | ceiling |

* Time-based split: 75% train, 10% validation, 15% test.
* Every policy prices the same 14-day problem at three stock levels and is replayed against true demand
  with common random numbers.
* XGBoost is constrained to be non-increasing in price. Price bounds (0.75 to 1.35 times reference) stay inside
  the observed range: with wider bounds the trees are flat beyond their data and always pick the maximum price,
  which would overstate the advantage of the structural models.

## Results

<!-- results:start -->
Measured on `cuda` (NVIDIA GeForce RTX 3090); pipeline runtime 275 s.

| Censored days | Model | Elasticity MAPE % | OOS-day WAPE % | Gross margin $ | Lift vs naive % | Stockout rate % |
|---|---|---|---|---|---|---|
| 10% | Naive XGBoost | 32.7 | 50.4 | 530.9 | +0.0 | 3.6 |
| 10% | Drop-OOS XGBoost | 22.0 | 44.6 | 537.3 | +1.2 | 4.4 |
| 10% | Uncensored Poisson | 35.8 | 47.4 | 526.9 | -0.7 | 3.2 |
| 10% | Censored Poisson | 5.1 | 34.1 | 557.2 | +5.0 | 6.2 |
| 10% | Censored NegBin | 4.5 | 32.3 | 556.1 | +4.7 | 6.7 |
| 10% | Oracle | 0.0 | 32.3 | 558.1 | +5.1 | 6.2 |
| 25% | Naive XGBoost | 54.6 | 57.5 | 522.9 | +0.0 | 3.3 |
| 25% | Drop-OOS XGBoost | 23.6 | 44.7 | 537.4 | +2.8 | 4.5 |
| 25% | Uncensored Poisson | 61.6 | 60.6 | 506.6 | -3.1 | 3.0 |
| 25% | Censored Poisson | 6.0 | 36.0 | 557.1 | +6.5 | 6.1 |
| 25% | Censored NegBin | 5.4 | 34.2 | 555.9 | +6.3 | 6.6 |
| 25% | Oracle | 0.0 | 33.8 | 558.1 | +6.7 | 6.2 |
| 40% | Naive XGBoost | 70.1 | 65.4 | 509.7 | +0.0 | 3.2 |
| 40% | Drop-OOS XGBoost | 24.4 | 45.8 | 532.7 | +4.5 | 4.6 |
| 40% | Uncensored Poisson | 76.4 | 70.8 | 506.6 | -0.6 | 3.0 |
| 40% | Censored Poisson | 7.8 | 36.7 | 556.5 | +9.2 | 6.1 |
| 40% | Censored NegBin | 6.1 | 34.8 | 555.5 | +9.0 | 6.5 |
| 40% | Oracle | 0.0 | 34.4 | 558.1 | +9.5 | 6.2 |
<!-- results:end -->

Metric definitions:

```math
\text{MAPE}_\beta=\frac{100}{N}\sum_{i=1}^{N}\frac{\lvert\hat\beta_i-\beta_i\rvert}{\lvert\beta_i\rvert},\qquad
\text{WAPE}_{\text{OOS}}=100\,\frac{\sum_{s=1}\lvert\hat D-D\rvert}{\sum_{s=1}D}
```

| Symbol | Meaning |
|---|---|
| $N$ | Number of SKUs |
| $\hat\beta_i,\beta_i$ | Estimated and true elasticity |
| $\hat D, D$ | Forecast and true demand on censored test days |

Stockout days are selected for high demand, so even the oracle has a large WAPE there; read each model against it.

### Figures

![Demand recovery](outputs/plots/demand_censorship_recovery.png)
![Elasticity recovery](outputs/plots/elasticity_recovery_comparison.png)
![Shadow price frontier](outputs/plots/shadow_price_efficient_frontier.png)
![Margin and stockouts by regime](outputs/plots/margin_lift_by_oos_regime.png)
![Censorship heatmap](outputs/feature_visualizations/stockout_censorship_heatmap.png)
![Demand drivers](outputs/feature_visualizations/feature_importance_and_drivers.png)

## End-to-end flows

<!-- flows:start -->
All numbers below come from `outputs/metrics/flow_examples.json` (25% censored regime, 14-day horizon) and match the **End-to-End Flow** tab.

```mermaid
flowchart LR
    S1[1. Sales and stock history] --> S2[2. Demand recovery] --> S3[3. Horizon forecast] --> S4[4. Shadow price] --> S5[5. Price decision] --> S6[6. Ground-truth check]
```

### Overall metrics by stage

| Stage | Metric | Value |
|---|---|---|
| 1. Sales and stock history | SKUs / training SKU-days | 200 / 109,400 |
| 1. Sales and stock history | Censored share of training days | 26.2% |
| 2. Demand recovery | Elasticity MAPE, censored / naive | 5.4% / 54.6% |
| 2. Demand recovery | Demand error on censored test days, censored / naive | 34.2% / 57.5% |
| 2. Demand recovery | Demand bias on censored test days, censored / naive | -0.8% / -47.3% |
| 3. Horizon forecast | Horizon demand error at reference price, censored / naive | 2.3% / 12.4% |
| 3. Horizon forecast | Horizon demand bias, censored / naive | -0.5% / -3.5% |
| 4. Shadow price | Decisions (SKUs x stock levels) | 600 at stock = 0.5x, 0.9x, 1.6x of true reference demand |
| 4. Shadow price | Unconstrained / scarce / rationed | 35% / 50% / 15% |
| 4. Shadow price | Mean shadow price where binding | <span>$</span>2.10 |
| 4. Shadow price | Largest slackness residual | 4.8e-13 |
| 5. Price decision | Mean price / reference price: censored | 1.145 |
| 5. Price decision | Mean price / reference price: naive | 1.263 |
| 5. Price decision | Mean price / reference price: oracle | 1.153 |
| 6. Ground-truth check | Realized margin per SKU-horizon: censored / naive / oracle | <span>$</span>555.9 / <span>$</span>522.9 / <span>$</span>558.1 |
| 6. Ground-truth check | Margin lift vs naive: censored / oracle | +6.3% / +6.7% |
| 6. Ground-truth check | Stockout days: censored / naive / oracle | 6.6% / 3.3% / 6.2% |

### Example decisions

Two SKUs per solver outcome. Among eligible SKUs, example 1 has the most censored training days and example 2 the fewest; ground truth plays no part in the choice.

| Flow | SKU | Stock | Shadow price | Margin: scarcity-aware | ignores stock | naive | oracle |
|---|---|---|---|---|---|---|---|
| ample 1 | SKU0085 | 869 | <span>$</span>0.00 | <span>$</span>1,340 | <span>$</span>1,340 | <span>$</span>989 | <span>$</span>1,345 |
| ample 2 | SKU0006 | 201 | <span>$</span>0.00 | <span>$</span>787 | <span>$</span>787 | <span>$</span>758 | <span>$</span>787 |
| scarce 1 | SKU0193 | 214 | <span>$</span>0.94 | <span>$</span>648 | <span>$</span>389 | <span>$</span>530 | <span>$</span>645 |
| scarce 2 | SKU0139 | 103 | <span>$</span>1.68 | <span>$</span>592 | <span>$</span>361 | <span>$</span>561 | <span>$</span>591 |
| rationed 1 | SKU0178 | 41 | <span>$</span>5.44 | <span>$</span>223 | <span>$</span>86 | <span>$</span>223 | <span>$</span>223 |
| rationed 2 | SKU0035 | 57 | <span>$</span>8.23 | <span>$</span>469 | <span>$</span>243 | <span>$</span>469 | <span>$</span>469 |

### Ample stock: inventory does not bind, example 1: SKU0085

| Stage | Metric | Value |
|---|---|---|
| 1. Sales and stock history | Category / reference price / unit cost | Beverages / <span>$</span>10.33 / <span>$</span>5.68 |
| 1. Sales and stock history | Training days (censored) | 547 (193) |
| 1. Sales and stock history | Mean sales, in-stock vs censored days | 22.3 vs 15.3 units |
| 1. Sales and stock history | Observed price range | <span>$</span>5.48 to <span>$</span>14.28 |
| 1. Sales and stock history | Days on a promotion | 13% |
| 2. Demand recovery | Elasticity: true | -3.06 |
| 2. Demand recovery | Elasticity: censored NegBin / Drop-OOS / naive | -3.30 / -1.94 / -0.97 |
| 2. Demand recovery | Test-window censored days | 32 of 110 |
| 2. Demand recovery | Demand error on those days (WAPE), censored / naive / true mean | 26.6% / 57.6% / 27.3% |
| 2. Demand recovery | Demand error on all test days, censored / naive / true mean | 31.4% / 47.5% / 31.0% |
| 3. Horizon forecast | 14-day demand at reference price: censored / naive / true | 265 / 162 / 263 |
| 3. Horizon forecast | Forecast error, censored / naive | +0.8% / -38.3% |
| 3. Horizon forecast | Price bounds | <span>$</span>7.75 to <span>$</span>13.95 |
| 3. Horizon forecast | Forecast demand at inventory-blind / maximum price | 579 / 99 |
| 4. Shadow price | Stock for the horizon | 869 units = 1.5 x forecast demand at the inventory-blind price |
| 4. Shadow price | Demand if stock is ignored | 579 units |
| 4. Shadow price | Shadow price λ* | <span>$</span>0.000 per unit |
| 4. Shadow price | Status | unconstrained |
| 4. Shadow price | Expected demand at the chosen price | 579.4 units |
| 4. Shadow price | Slackness residual λ*(demand − stock) | -0.00e+00 |
| 5. Price decision | Scarcity-aware price | <span>$</span>8.15 |
| 5. Price decision | Price ignoring stock | <span>$</span>8.15 |
| 5. Price decision | Naive XGBoost price (day average) | <span>$</span>12.60 |
| 5. Price decision | Oracle price | <span>$</span>8.44 |
| 5. Price decision | Expected margin, scarcity-aware / ignoring stock | <span>$</span>1,432 / <span>$</span>1,432 |
| 6. Ground-truth check | Censored NegBin, scarcity-aware | margin <span>$</span>1,340, stockout days 0.0%, stock sold 62% |
| 6. Ground-truth check | Censored NegBin, ignores stock | margin <span>$</span>1,340, stockout days 0.0%, stock sold 62% |
| 6. Ground-truth check | Naive XGBoost, scarcity-aware | margin <span>$</span>989, stockout days 0.0%, stock sold 17% |
| 6. Ground-truth check | Oracle (true demand) | margin <span>$</span>1,345, stockout days 0.0%, stock sold 56% |

![ample 1 flow](outputs/screenshots/flow_ample_1.png)

### Ample stock: inventory does not bind, example 2: SKU0006

| Stage | Metric | Value |
|---|---|---|
| 1. Sales and stock history | Category / reference price / unit cost | Snacks / <span>$</span>7.81 / <span>$</span>4.30 |
| 1. Sales and stock history | Training days (censored) | 547 (105) |
| 1. Sales and stock history | Mean sales, in-stock vs censored days | 17.3 vs 6.3 units |
| 1. Sales and stock history | Observed price range | <span>$</span>3.98 to <span>$</span>11.92 |
| 1. Sales and stock history | Days on a promotion | 12% |
| 2. Demand recovery | Elasticity: true | -1.49 |
| 2. Demand recovery | Elasticity: censored NegBin / Drop-OOS / naive | -1.31 / -1.91 / -1.05 |
| 2. Demand recovery | Test-window censored days | 19 of 110 |
| 2. Demand recovery | Demand error on those days (WAPE), censored / naive / true mean | 42.8% / 50.6% / 42.8% |
| 2. Demand recovery | Demand error on all test days, censored / naive / true mean | 39.3% / 42.3% / 40.1% |
| 3. Horizon forecast | 14-day demand at reference price: censored / naive / true | 199 / 192 / 196 |
| 3. Horizon forecast | Forecast error, censored / naive | +1.3% / -2.3% |
| 3. Horizon forecast | Price bounds | <span>$</span>5.86 to <span>$</span>10.54 |
| 3. Horizon forecast | Forecast demand at inventory-blind / maximum price | 134 / 134 |
| 4. Shadow price | Stock for the horizon | 201 units = 1.5 x forecast demand at the inventory-blind price |
| 4. Shadow price | Demand if stock is ignored | 134 units |
| 4. Shadow price | Shadow price λ* | <span>$</span>0.000 per unit |
| 4. Shadow price | Status | unconstrained |
| 4. Shadow price | Expected demand at the chosen price | 134.3 units |
| 4. Shadow price | Slackness residual λ*(demand − stock) | -0.00e+00 |
| 5. Price decision | Scarcity-aware price | <span>$</span>10.54 |
| 5. Price decision | Price ignoring stock | <span>$</span>10.54 |
| 5. Price decision | Naive XGBoost price (day average) | <span>$</span>9.45 |
| 5. Price decision | Oracle price | <span>$</span>10.54 |
| 5. Price decision | Expected margin, scarcity-aware / ignoring stock | <span>$</span>838 / <span>$</span>838 |
| 6. Ground-truth check | Censored NegBin, scarcity-aware | margin <span>$</span>787, stockout days 0.0%, stock sold 63% |
| 6. Ground-truth check | Censored NegBin, ignores stock | margin <span>$</span>787, stockout days 0.0%, stock sold 63% |
| 6. Ground-truth check | Naive XGBoost, scarcity-aware | margin <span>$</span>758, stockout days 0.1%, stock sold 75% |
| 6. Ground-truth check | Oracle (true demand) | margin <span>$</span>787, stockout days 0.0%, stock sold 63% |

![ample 2 flow](outputs/screenshots/flow_ample_2.png)

### Scarce stock: price rations demand, example 1: SKU0193

| Stage | Metric | Value |
|---|---|---|
| 1. Sales and stock history | Category / reference price / unit cost | Household / <span>$</span>6.59 / <span>$</span>3.62 |
| 1. Sales and stock history | Training days (censored) | 547 (208) |
| 1. Sales and stock history | Mean sales, in-stock vs censored days | 24.4 vs 13.7 units |
| 1. Sales and stock history | Observed price range | <span>$</span>2.63 to <span>$</span>8.79 |
| 1. Sales and stock history | Days on a promotion | 15% |
| 2. Demand recovery | Elasticity: true | -2.99 |
| 2. Demand recovery | Elasticity: censored NegBin / Drop-OOS / naive | -2.99 / -1.95 / -0.87 |
| 2. Demand recovery | Test-window censored days | 8 of 110 |
| 2. Demand recovery | Demand error on those days (WAPE), censored / naive / true mean | 98.3% / 82.7% / 98.7% |
| 2. Demand recovery | Demand error on all test days, censored / naive / true mean | 53.3% / 64.5% / 52.9% |
| 3. Horizon forecast | 14-day demand at reference price: censored / naive / true | 241 / 93 / 233 |
| 3. Horizon forecast | Forecast error, censored / naive | +3.4% / -60.0% |
| 3. Horizon forecast | Price bounds | <span>$</span>4.94 to <span>$</span>8.90 |
| 3. Horizon forecast | Forecast demand at inventory-blind / maximum price | 428 / 98 |
| 4. Shadow price | Stock for the horizon | 214 units = 0.5 x forecast demand at the inventory-blind price |
| 4. Shadow price | Demand if stock is ignored | 428 units |
| 4. Shadow price | Shadow price λ* | <span>$</span>0.943 per unit |
| 4. Shadow price | Status | scarce |
| 4. Shadow price | Expected demand at the chosen price | 214.0 units |
| 4. Shadow price | Slackness residual λ*(demand − stock) | -2.68e-14 |
| 5. Price decision | Scarcity-aware price | <span>$</span>6.86 |
| 5. Price decision | Price ignoring stock | <span>$</span>5.44 |
| 5. Price decision | Naive XGBoost price (day average) | <span>$</span>8.60 |
| 5. Price decision | Oracle price | <span>$</span>6.78 |
| 5. Price decision | Expected margin, scarcity-aware / ignoring stock | <span>$</span>692 / <span>$</span>389 |
| 6. Ground-truth check | Censored NegBin, scarcity-aware | margin <span>$</span>648, stockout days 4.7%, stock sold 94% |
| 6. Ground-truth check | Censored NegBin, ignores stock | margin <span>$</span>389, stockout days 51.9%, stock sold 100% |
| 6. Ground-truth check | Naive XGBoost, scarcity-aware | margin <span>$</span>530, stockout days 0.0%, stock sold 50% |
| 6. Ground-truth check | Oracle (true demand) | margin <span>$</span>645, stockout days 6.6%, stock sold 95% |

![scarce 1 flow](outputs/screenshots/flow_scarce_1.png)

### Scarce stock: price rations demand, example 2: SKU0139

| Stage | Metric | Value |
|---|---|---|
| 1. Sales and stock history | Category / reference price / unit cost | PersonalCare / <span>$</span>9.83 / <span>$</span>5.41 |
| 1. Sales and stock history | Training days (censored) | 547 (108) |
| 1. Sales and stock history | Mean sales, in-stock vs censored days | 14.8 vs 7.1 units |
| 1. Sales and stock history | Observed price range | <span>$</span>5.09 to <span>$</span>15.07 |
| 1. Sales and stock history | Days on a promotion | 10% |
| 2. Demand recovery | Elasticity: true | -2.62 |
| 2. Demand recovery | Elasticity: censored NegBin / Drop-OOS / naive | -2.54 / -1.94 / -1.09 |
| 2. Demand recovery | Test-window censored days | 25 of 110 |
| 2. Demand recovery | Demand error on those days (WAPE), censored / naive / true mean | 39.1% / 63.7% / 38.5% |
| 2. Demand recovery | Demand error on all test days, censored / naive / true mean | 40.8% / 53.5% / 41.1% |
| 3. Horizon forecast | 14-day demand at reference price: censored / naive / true | 160 / 173 / 160 |
| 3. Horizon forecast | Forecast error, censored / naive | -0.0% / +8.4% |
| 3. Horizon forecast | Price bounds | <span>$</span>7.37 to <span>$</span>13.27 |
| 3. Horizon forecast | Forecast demand at inventory-blind / maximum price | 205 / 74 |
| 4. Shadow price | Stock for the horizon | 103 units = 0.5 x forecast demand at the inventory-blind price |
| 4. Shadow price | Demand if stock is ignored | 205 units |
| 4. Shadow price | Shadow price λ* | <span>$</span>1.680 per unit |
| 4. Shadow price | Status | scarce |
| 4. Shadow price | Expected demand at the chosen price | 103.0 units |
| 4. Shadow price | Slackness residual λ*(demand − stock) | -9.55e-14 |
| 5. Price decision | Scarcity-aware price | <span>$</span>11.68 |
| 5. Price decision | Price ignoring stock | <span>$</span>8.91 |
| 5. Price decision | Naive XGBoost price (day average) | <span>$</span>13.13 |
| 5. Price decision | Oracle price | <span>$</span>11.62 |
| 5. Price decision | Expected margin, scarcity-aware / ignoring stock | <span>$</span>646 / <span>$</span>361 |
| 6. Ground-truth check | Censored NegBin, scarcity-aware | margin <span>$</span>592, stockout days 4.8%, stock sold 92% |
| 6. Ground-truth check | Censored NegBin, ignores stock | margin <span>$</span>361, stockout days 51.7%, stock sold 100% |
| 6. Ground-truth check | Naive XGBoost, scarcity-aware | margin <span>$</span>561, stockout days 0.2%, stock sold 70% |
| 6. Ground-truth check | Oracle (true demand) | margin <span>$</span>591, stockout days 5.5%, stock sold 92% |

![scarce 2 flow](outputs/screenshots/flow_scarce_2.png)

### Rationed: stock runs short even at the maximum price, example 1: SKU0178

| Stage | Metric | Value |
|---|---|---|
| 1. Sales and stock history | Category / reference price / unit cost | Household / <span>$</span>6.79 / <span>$</span>3.73 |
| 1. Sales and stock history | Training days (censored) | 547 (198) |
| 1. Sales and stock history | Mean sales, in-stock vs censored days | 17.9 vs 9.3 units |
| 1. Sales and stock history | Observed price range | <span>$</span>3.22 to <span>$</span>10.05 |
| 1. Sales and stock history | Days on a promotion | 14% |
| 2. Demand recovery | Elasticity: true | -2.73 |
| 2. Demand recovery | Elasticity: censored NegBin / Drop-OOS / naive | -2.77 / -1.88 / -0.98 |
| 2. Demand recovery | Test-window censored days | 17 of 110 |
| 2. Demand recovery | Demand error on those days (WAPE), censored / naive / true mean | 36.3% / 53.8% / 35.2% |
| 2. Demand recovery | Demand error on all test days, censored / naive / true mean | 40.1% / 48.6% / 40.1% |
| 3. Horizon forecast | 14-day demand at reference price: censored / naive / true | 189 / 142 / 194 |
| 3. Horizon forecast | Forecast error, censored / naive | -2.4% / -26.8% |
| 3. Horizon forecast | Price bounds | <span>$</span>5.09 to <span>$</span>9.17 |
| 3. Horizon forecast | Forecast demand at inventory-blind / maximum price | 287 / 82 |
| 4. Shadow price | Stock for the horizon | 41 units = 0.5 x forecast demand at the maximum price |
| 4. Shadow price | Demand if stock is ignored | 287 units |
| 4. Shadow price | Shadow price λ* | <span>$</span>5.437 per unit |
| 4. Shadow price | Status | rationed |
| 4. Shadow price | Expected demand at the chosen price | 82.3 units |
| 4. Shadow price | Slackness residual λ*(demand − stock) | not applicable (rationed) |
| 5. Price decision | Scarcity-aware price | <span>$</span>9.17 |
| 5. Price decision | Price ignoring stock | <span>$</span>5.84 |
| 5. Price decision | Naive XGBoost price (day average) | <span>$</span>9.17 |
| 5. Price decision | Oracle price | <span>$</span>9.17 |
| 5. Price decision | Expected margin, scarcity-aware / ignoring stock | <span>$</span>223 / <span>$</span>86 |
| 6. Ground-truth check | Censored NegBin, scarcity-aware | margin <span>$</span>223, stockout days 53.5%, stock sold 100% |
| 6. Ground-truth check | Censored NegBin, ignores stock | margin <span>$</span>86, stockout days 89.0%, stock sold 100% |
| 6. Ground-truth check | Naive XGBoost, scarcity-aware | margin <span>$</span>223, stockout days 53.5%, stock sold 100% |
| 6. Ground-truth check | Oracle (true demand) | margin <span>$</span>223, stockout days 53.5%, stock sold 100% |

![rationed 1 flow](outputs/screenshots/flow_rationed_1.png)

### Rationed: stock runs short even at the maximum price, example 2: SKU0035

| Stage | Metric | Value |
|---|---|---|
| 1. Sales and stock history | Category / reference price / unit cost | Beverages / <span>$</span>10.29 / <span>$</span>5.66 |
| 1. Sales and stock history | Training days (censored) | 547 (102) |
| 1. Sales and stock history | Mean sales, in-stock vs censored days | 19.6 vs 11.4 units |
| 1. Sales and stock history | Observed price range | <span>$</span>4.39 to <span>$</span>18.94 |
| 1. Sales and stock history | Days on a promotion | 9% |
| 2. Demand recovery | Elasticity: true | -2.43 |
| 2. Demand recovery | Elasticity: censored NegBin / Drop-OOS / naive | -2.33 / -1.89 / -1.03 |
| 2. Demand recovery | Test-window censored days | 34 of 110 |
| 2. Demand recovery | Demand error on those days (WAPE), censored / naive / true mean | 35.4% / 52.5% / 35.6% |
| 2. Demand recovery | Demand error on all test days, censored / naive / true mean | 36.2% / 44.6% / 37.0% |
| 3. Horizon forecast | 14-day demand at reference price: censored / naive / true | 229 / 207 / 240 |
| 3. Horizon forecast | Forecast error, censored / naive | -4.8% / -13.7% |
| 3. Horizon forecast | Price bounds | <span>$</span>7.72 to <span>$</span>13.89 |
| 3. Horizon forecast | Forecast demand at inventory-blind / maximum price | 249 / 114 |
| 4. Shadow price | Stock for the horizon | 57 units = 0.5 x forecast demand at the maximum price |
| 4. Shadow price | Demand if stock is ignored | 249 units |
| 4. Shadow price | Shadow price λ* | <span>$</span>8.232 per unit |
| 4. Shadow price | Status | rationed |
| 4. Shadow price | Expected demand at the chosen price | 113.8 units |
| 4. Shadow price | Slackness residual λ*(demand − stock) | not applicable (rationed) |
| 5. Price decision | Scarcity-aware price | <span>$</span>13.89 |
| 5. Price decision | Price ignoring stock | <span>$</span>9.92 |
| 5. Price decision | Naive XGBoost price (day average) | <span>$</span>13.89 |
| 5. Price decision | Oracle price | <span>$</span>13.89 |
| 5. Price decision | Expected margin, scarcity-aware / ignoring stock | <span>$</span>469 / <span>$</span>243 |
| 6. Ground-truth check | Censored NegBin, scarcity-aware | margin <span>$</span>469, stockout days 53.7%, stock sold 100% |
| 6. Ground-truth check | Censored NegBin, ignores stock | margin <span>$</span>243, stockout days 81.5%, stock sold 100% |
| 6. Ground-truth check | Naive XGBoost, scarcity-aware | margin <span>$</span>469, stockout days 53.7%, stock sold 100% |
| 6. Ground-truth check | Oracle (true demand) | margin <span>$</span>469, stockout days 53.7%, stock sold 100% |

![rationed 2 flow](outputs/screenshots/flow_rationed_2.png)
<!-- flows:end -->

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, device, GPU name, model versions |
| `POST /api/v1/predict-demand` | demand curves from the censored and naive models over a price ladder |
| `POST /api/v1/optimize-price` | shadow price, price schedule, constrained and inventory-blind outcomes |
| `GET /api/v1/metrics` | latest benchmark summary |

```bash
curl -X POST http://127.0.0.1:5000/api/v1/optimize-price -H "Content-Type: application/json" \
  -d '{"sku_id": "SKU0001", "inventory": 120, "horizon": 14}'
```

## Screenshots

<!-- screenshots:start -->
### Swagger UI
![Swagger UI](outputs/screenshots/swagger_apidocs.png)

### Overview
![Overview](outputs/screenshots/tab1_overview.png)

### Demand recovery
![Demand recovery](outputs/screenshots/tab2_demand_recovery.png)

### Shadow price simulator
![Shadow price simulator](outputs/screenshots/tab3_shadow_price.png)

### Benchmarks
![Benchmarks](outputs/screenshots/tab4_benchmarks.png)

### API playground
![API playground](outputs/screenshots/tab5_api_playground.png)

### End-to-end flow: overall metrics
![End-to-end flow: overall metrics](outputs/screenshots/tab6_end_to_end_flow.png)
<!-- screenshots:end -->

## Limitations

* **Synthetic data.** The censored models have the same functional form as the simulator, which favours them.
  The numbers show that the method recovers the truth when its assumptions hold, not what it would earn in a real store.
* **XGBoost elasticity** comes out nearly identical across SKUs, so part of its error is pooling, not censoring.
  Compare censored with uncensored Poisson for the effect of the likelihood alone.
* A day with zero stock carries no information about demand, however it is modelled.
* No cross-SKU substitution, price-ending rules or MAP floors.
