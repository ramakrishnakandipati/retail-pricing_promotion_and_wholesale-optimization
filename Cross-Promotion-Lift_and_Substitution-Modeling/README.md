# Cross-Promotion Lift and Substitution Modeling

Which promotions add category margin, and which only move shoppers from one shelf slot to another?
This engine learns a sparse substitute/complement graph, fits a sign-constrained Bayesian demand model on it,
and approves a promotion only when the posterior probability of a positive net margin change is at least 0.80.
All data is synthetic, with known ground truth.

## Architecture

```mermaid
flowchart LR
  A[data_generator<br/>POS panel + baskets] --> B[graph_builder<br/>cosine + PMI, S_i and C_i, VIF]
  B --> C[bayesian_cross_promo<br/>SVI then NUTS, NB2]
  B --> D[baselines<br/>Poisson GLM, ridge]
  C --> E[evaluate + visualize]
  D --> E
  C --> F[serving: PromoEngine<br/>optimizer]
  F --> G[Flask API + Swagger]
  F --> H[Streamlit workbench]
```

## Setup and run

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

## API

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

The Streamlit app calls the same `PromoEngine` in process, so it does not need the API running.

## Results

Measured with seed 42 on an RTX 3090; `outputs/metrics/evaluation_report.md` has the full tables.
Training used weeks 1-124 and the holdout is weeks 125-156.

| Holdout RMSE (units) | Bayesian | Ridge | Single-SKU Poisson |
|---|---|---|---|
| All weeks | 29.80 | 31.85 | 39.78 |
| Solo-promo | 27.99 | 31.05 | 35.57 |
| Co-promo | 36.46 | 38.86 | 53.46 |

| Cross-effect recovery | Bayesian sub | Ridge sub | Bayesian comp | Ridge comp |
|---|---|---|---|---|
| Wrong-sign learned edges | 0 / 192 | 32 / 192 | 0 / 164 | 26 / 164 |
| Sign accuracy (true edges) | 92.3% | 76.9% | 100% | 97.0% |
| R², true and learned edges | 0.01 | -1.99 | 0.57 | 0.18 |
| R², matched edges only | 0.38 | -1.73 | -0.40 | -1.68 |

NUTS: max R-hat 1.01, no divergences, about 100 s for 4 chains.

### What these numbers do and do not show

* **Signs are reliable; individual magnitudes are not precise.** A substitution coefficient has a posterior standard
  deviation (about 0.05) close to the spread of the true values (0.06). Read single edges with their intervals.
* **The sign result for the Bayesian model is by construction.** The priors forbid a wrong sign. The evidence that the
  constraint helps is the lower holdout and coefficient error against ridge on the same neighbours.
* **Graph errors carry through.** 16 true substitute edges were missed and count as zero. 64 of 164 complement edges
  are false, and the positive prior gives each a small spurious halo, so halo totals lean optimistic.
* **The low-rank term adds almost nothing here.** The true residual effects are tiny and the posterior shrinks them
  to about zero.
* **Approvals are conservative.** At 25% depth, 6 of 7 approvals are profitable under the true parameters, and
  7 profitable promotions are rejected.
* **"REJECT (CANNIBALIZATION TRAP)" is the single rejection label.** `rejection_driver` says whether cannibalization
  or the discount subsidy is the larger loss.
* **GPU is used, not needed.** The panel has about 9,400 rows; no CPU/GPU speed comparison was made.

## Choices that refine the brief

* `Promo` is discount depth / 25%, so depth changes cross effects, not only own demand.
* Own price enters as `log(p / p_reg)`.
* Cross-effect sums in the margin formula run over SKUs whose neighbourhood *contains* the promoted SKU.
* R-hat and ESS are reported on `U Vᵀ`, because `U` and `V` alone are not identified.
* The ridge baseline uses the same neighbour columns as the Bayesian model.
* CUDA 13 wheels (`jax[cuda13]`) replace `cuda12` to match the driver; cosine and PMI use Torch, without FAISS/cuML.

## Layout

```text
configs/  src/ (data_generator, graph_builder, models/, optimizer, serving, evaluate, visualize, summary)
api/      ui/   tests/   docs/   outputs/   run_e2e.sh
```

## Screenshots

![Simulator](outputs/screenshots/tab3_promotion_simulator.png)

## Mathematical formulation

### A. Dual-graph neighbourhoods

**Substitution neighbourhood**

$$
\mathcal{S}_i = \left\{ j \neq i \;\middle|\; \text{Subcat}(i) = \text{Subcat}(j) \;\land\; \cos(\mathbf{e}_i, \mathbf{e}_j) > \tau_{\text{sub}} \;\land\; \text{PMI}(i, j) < \tau_{\text{co}} \right\}
$$

keeping the top $K_{\text{sub}}$ by cosine similarity.

**Complement neighbourhood**

$$
\mathcal{C}_i = \left\{ k \;\middle|\; \text{Subcat}(i) \neq \text{Subcat}(k) \;\land\; \text{PMI}(i, k) > \tau_{\text{comp}} \;\land\; \text{Support}(i, k) \ge s_{\min} \right\}
$$

keeping the top $K_{\text{comp}}$ by PMI, where

$$
\text{PMI}(i, k) = \log \frac{P(i \in B \land k \in B)}{P(i \in B)\,P(k \in B)}
$$

### B. Negative Binomial cross-promotion demand

$$
y_{it} \sim \text{NegativeBinomial2}(\mu_{it}, \phi)
$$

$$
\log\mu_{it} = \alpha_i + \beta_i \log\frac{p_{it}}{p_i^{\text{reg}}}
+ \underbrace{\sum_{j \in \mathcal{S}_i} \gamma_{ij}^{\text{sub}}\, \text{Promo}_{jt}}_{\text{cannibalization } (\gamma<0)}
+ \underbrace{\sum_{k \in \mathcal{C}_i} \gamma_{ik}^{\text{comp}}\, \text{Promo}_{kt}}_{\text{halo } (\gamma>0)}
+ \underbrace{\sum_{j} \left[\Gamma_{\text{low-rank}}\right]_{ij} \text{Promo}_{jt}}_{\text{residual spillover}}
+ \mathbf{X}_{t}\boldsymbol{\theta}
$$

$$
\Gamma_{\text{low-rank}} = \left(U V^T\right) \odot \mathbf{M}_{\text{outside}}, \qquad \text{Promo}_{jt} = \frac{d_{jt}}{d_{\text{ref}}}
$$

$d_{jt}$ is the discount depth and $d_{\text{ref}} = 0.25$, so each $\gamma$ is the log-demand effect of a 25% promotion.

### C. Sign-constrained hierarchical priors

$$
\gamma_{ij}^{\text{sub}} \sim -\text{HalfNormal}(\sigma_s), \qquad \gamma_{ik}^{\text{comp}} \sim +\text{HalfNormal}(\sigma_c), \qquad \sigma_s,\sigma_c \sim \text{HalfNormal}(0.25)
$$

$$
\alpha_i \sim \mathcal{N}(\mu_\alpha, \sigma_\alpha^2), \quad \beta_i \sim \mathcal{N}(-1.5, 0.8^2), \quad U_{im}, V_{im} \sim \mathcal{N}(0, \sigma_r^2), \quad \boldsymbol{\theta} \sim \mathcal{N}(0, 0.5^2), \quad \phi \sim \text{Exponential}(1)
$$

### D. Net category incrementality and decision rule

For one promoted SKU $a$, per posterior draw $s$:

$$
\Delta \Pi_{\text{net}}^{(s)}(a) = \underbrace{\left(\hat y_a^{\text{promo},(s)} - \hat y_a^{\text{base},(s)}\right)(p_a^{\text{promo}} - c_a) - \hat y_a^{\text{base},(s)}(p_a^{\text{reg}} - p_a^{\text{promo}})}_{\text{promoted SKU}}
+ \underbrace{\sum_{j:\, a \in \mathcal{S}_j} \Delta\hat y_j^{(s)} (p_j - c_j)}_{\text{cannibalization}}
+ \underbrace{\sum_{k:\, a \in \mathcal{C}_k} \Delta\hat y_k^{(s)} (p_k - c_k)}_{\text{halo}}
+ \underbrace{\sum_{l} \Delta\hat y_l^{\text{res},(s)} (p_l - c_l)}_{\text{residual}}
$$

**Direction of the sums.** Promoting $a$ changes the demand of every SKU whose neighbourhood *contains* $a$.
Because top-$K$ neighbourhoods are not symmetric, this is not the same set as $\mathcal{S}_a$ or $\mathcal{C}_a$.

**Exact split.** When one SKU $j$ receives several channels, with log-demand effects $s_j, c_j, l_j$,
its unit change is split with the logarithmic mean $L(y_1,y_0) = (y_1-y_0)/\log(y_1/y_0)$:

$$
\Delta\hat y_j = L\left(\hat y_j^{\text{promo}}, \hat y_j^{\text{base}}\right)(s_j + c_j + l_j)
$$

so the three parts always add up to the total.

**Approve** promotion $a$ if and only if

$$
P\left(\Delta\Pi_{\text{net}}(a) > 0\right) = \frac{1}{S}\sum_{s=1}^{S} \mathbb{I}\left(\Delta\Pi_{\text{net}}^{(s)}(a) > 0\right) \ge \tau_{\text{prob}}, \qquad \tau_{\text{prob}} = 0.80
$$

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
| $\mathbf{M}_{\text{outside}}$ | $\{0,1\}$ | $N \times N$ | 1 for pairs outside $\mathcal{S}_i \cup \mathcal{C}_i$, 0 on the diagonal |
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
