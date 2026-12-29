# Graph-CAR retail price elasticity and pricing engine

Product relationships (text, baskets, attributes) form a graph, and the graph is the prior that pools
price elasticities across SKUs. A new SKU with no sales inherits an elasticity from its neighbours.
Prices are then optimized under margin and guardrail constraints.

**All data here is synthetic.** The numbers show that the method works on a simulator, not what it
would earn in a real store.

## Results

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

## Quick start

Linux or WSL2, NVIDIA GPU with a CUDA 13 driver. JAX has no GPU support on native Windows.

```bash
./run_e2e.sh
```

It creates `~/.venvs/graphcar` with `uv`, **deletes and regenerates `outputs/`**, runs both scenarios,
the tests and the browser checks. The run above took about 30 minutes, mostly NUTS.

If headless Chromium reports missing libraries: `sudo ~/.venvs/graphcar/bin/playwright install-deps chromium`.

```bash
source ~/.venvs/graphcar/bin/activate
python api/app.py                       # http://127.0.0.1:5055/apidocs
streamlit run ui/streamlit_app.py --server.port 8599
```

CPU is used only when `CUDA_VISIBLE_DEVICES=""`. The unit and API tests pass that way; full training
on CPU has not been tried.

## Architecture

```mermaid
flowchart LR
  A[Panel, baskets, product text] --> B[Similarity graph W]
  A --> C[Control function v-hat]
  B --> D[Graph-CAR, NumPyro NUTS]
  C --> D
  C --> E[Taxonomy baseline]
  D --> F[Cold-start posterior]
  D --> G[Price optimizer]
  F --> G
  G --> H[Flask API and Streamlit]
```

```mermaid
flowchart TB
  T[MiniLM text embeddings] --> W[Fusion: per-SKU re-normalised weights]
  P[Basket PMI, training weeks only] --> W
  J[Attribute Jaccard] --> W
  W --> S[Symmetrize, k_min floor] --> R["CAR precision (D - ρW) / τ²"]
```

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

## Limitations

* Synthetic data, and the simulator satisfies the instrument assumptions by construction.
* Text embeddings only; there is no image signal.
* First-stage uncertainty is not propagated, and weekly shocks shared across stores are treated as
  independent, so intervals are somewhat narrow.
* Own-price only: no cross-price effects, cannibalisation or promotion dynamics.
* NumPyro's CAR computes eigenvalues densely, so very large catalogues need a different solver.
* The API has no authentication and binds to localhost.

More: [architecture](docs/ARCHITECTURE.md) · [API](docs/API_SPEC.md)
