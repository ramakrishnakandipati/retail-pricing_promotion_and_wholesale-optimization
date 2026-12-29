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
src/pipeline/              training pipeline, online inference, README updater
api/app.py                 REST API with Swagger docs
ui/streamlit_app.py        five-tab workbench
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
Measured on `cuda` (NVIDIA GeForce RTX 3090); pipeline runtime 309 s.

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
<!-- screenshots:end -->

## Limitations

* **Synthetic data.** The censored models have the same functional form as the simulator, which favours them.
  The numbers show that the method recovers the truth when its assumptions hold, not what it would earn in a real store.
* **XGBoost elasticity** comes out nearly identical across SKUs, so part of its error is pooling, not censoring.
  Compare censored with uncensored Poisson for the effect of the likelihood alone.
* A day with zero stock carries no information about demand, however it is modelled.
* No cross-SKU substitution, price-ending rules or MAP floors.
