# Dual Price Optimization for Wholesalers

A GPU-accelerated **Stackelberg (leader-follower) pricing engine**. A wholesaler sets the invoice price
`p_w`, the off-invoice allowance `a_off` and the scan-back allowance `a_scan`, anticipating the shelf price
each retail account will choose in response.

## Business context

- **Sell-in vs sell-through.** The wholesaler sells cases *in* to the retailer; consumers buy units *through*
  the till. The two can diverge for weeks.
- **Pocketed margin.** A retailer may keep part of an allowance instead of lowering the shelf price.
- **Off-invoice** is deducted on the invoice, whatever the retailer then does. It is simple, but it can be
  pocketed and invites **forward-buying and diverting**: buying extra at the deal price to sell later or
  elsewhere.
- **Scan-back** is paid per unit scanned at or below a contracted price `p_promo`. It is paid for performance,
  and creates a cliff: just above `p_promo` it is worth nothing.
- **Channel parity.** Wholesale prices to accounts in one market (DMA) are kept within a band as a
  Robinson-Patman guardrail. This is a modelling guardrail, not legal advice.

## Architecture

```mermaid
flowchart LR
  G[Synthetic generator<br/>sell-in + POS] --> F[Features]
  F --> D[ElasticityNet + XGBoost]
  F --> E[Asymmetric ECM]
  D --> S[Bi-level GPU solver<br/>retailer argmax inside wholesaler objective]
  S --> B[Backtester on ground truth]
  B --> V[Plots and metrics]
  D --> SV[Serving engine]
  E --> SV
  S --> SV
  SV --> API[Flask API + Swagger :5000]
  SV --> UI[Streamlit workbench :8501]
  UI -. API tester .-> API
```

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
| Status quo | $420,054 | $594,485 | 176,030 | $40,097 | -0.15 | $12,221 |
| Naive single-level | $461,898 | $685,419 | 206,803 | $38,695 | -0.06 | $492 |
| Stackelberg bi-level | $511,490 | $557,907 | 184,722 | $24,510 | 2.45 | $37 |
| Oracle (solver with true demand) | $559,314 | $583,288 | 205,172 | $40,000 | 2.00 | $30 |

- Stackelberg vs status quo: +21.8% wholesaler profit; vs naive: +10.7%.
- It reaches 91.4% of the oracle. Its own model expected $562,563, more than it realised.
- Retailer profit vs status quo: -6.2%.
- Trade budget: $40,097 per week (status-quo spend). Realised Stackelberg spend is $24,510, because some scan-backs the model expected to trigger do not.
<!-- results:end -->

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
| `src/evaluation` | Backtester and charts |
| `src/serving.py`, `src/api`, `src/ui` | Inference layer, Flask API, Streamlit UI |
| `src/formulas.py` | Equations and glossary used by this README, Swagger and the UI |
| `tests` | pytest suite and Playwright screenshot script |

### `outputs/`

| Path | Artifact |
|---|---|
| `data/` | `panel.csv`, `pairs.csv` (with planted truth), `ground_truth.json` (not committed) |
| `models/` | `elasticity_net.pt`, `xgboost_demand.json`, `passthrough_ecm.pt`, parameter tables (not committed) |
| `metrics/` | `demand_metrics.json`, `ecm_metrics.json`, `policy_report.json`, policy CSVs |
| `plots/` | Reaction curve, trade-spend frontier and heatmap, policy waterfall (PNG, some HTML) |
| `feature_visualizations/` | Pass-through, shipment-vs-scan and elasticity charts |
| `screenshots/` | Five UI tabs and Swagger |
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
### Swagger API docs
![Swagger](outputs/screenshots/swagger_apidocs.png)
