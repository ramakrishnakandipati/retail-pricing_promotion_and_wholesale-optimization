# Methodology

Five stages: similarity graph, control function and demand likelihood, CAR prior, cold-start
prediction, constrained price optimization. Departures from a textbook statement are marked
**Implementation note**.

## 1. Multi-signal similarity matrix

For $N$ SKUs we build a sparse, symmetric, zero-diagonal $W\in\mathbb R^{N\times N}$.

### 1.1 Text embedding similarity

$$W^{emb}_{ij}=\max\left(0,\frac{\mathbf e_i^\top\mathbf e_j}{\|\mathbf e_i\|_2\|\mathbf e_j\|_2}\right)\cdot\mathbb I\big(j\in\mathcal N_k(i)\big)$$

| Symbol | Domain | Role |
|---|---|---|
| $\mathbf e_i$ | $\mathbb R^{384}$ | MiniLM embedding of the product description |
| $\mathcal N_k(i)$ | index set | top-$k$ cosine neighbours ($k=15$) |
| $\mathbb I(\cdot)$ | $\{0,1\}$ | indicator |

**Implementation note.** This project uses text embeddings only; there are no product images.

### 1.2 Basket co-occurrence

$$W^{pmi}_{ij}=\frac{\max\left(0,\log\dfrac{P(i,j)}{P(i)P(j)}\right)}{-\log P(i,j)}\cdot\mathbb I\big(C_{ij}\ge c_{min},\ j\in\mathcal N^{pmi}_k(i)\big)$$

| Symbol | Domain | Role |
|---|---|---|
| $C_{ij}$ | $\mathbb Z_{\ge0}$ | receipts containing both SKUs |
| $B$ | $\mathbb Z_{>0}$ | number of receipts |
| $P(i,j)=C_{ij}/B$, $P(i)=C_i/B$ | $[0,1]$ | joint and marginal purchase probabilities |
| $c_{min}$ | $5$ | minimum support |

**Implementation notes.** Plain PMI is unbounded while the other two signals lie in $[0,1]$, so we
divide by $-\log P(i,j)$ (normalised PMI). We also keep only the top-$k$ values per SKU: with
$c_{min}$ alone roughly a quarter of all pairs survived, which is not a sparse graph.

### 1.3 Attribute overlap

$$W^{attr}_{ij}=\frac{|A_i\cap A_j|}{|A_i\cup A_j|}\cdot\mathbb I\big(j\in\mathcal N^{attr}_k(i)\big)$$

| Symbol | Role |
|---|---|
| $A_i$ | attribute set of SKU $i$: brand, pack size, price tier, dietary tags |
| $\mathcal N^{attr}_k(i)$ | top-$k$ Jaccard neighbours (sparsification) |

### 1.4 Fusion, degree and normalised weights

$$W_{ij}=\sum_{m\in\mathcal M_i}\tilde\alpha_mW^{(m)}_{ij},\qquad\tilde\alpha_m=\frac{\alpha_m}{\sum_{r\in\mathcal M_i}\alpha_r}$$
$$W\leftarrow\tfrac12(W+W^\top),\quad W_{ii}=0,\quad d_i=\sum_jW_{ij},\quad D=\mathrm{diag}(d_1,\dots,d_N),\quad\tilde W=D^{-1}W$$

| Symbol | Domain | Role |
|---|---|---|
| $\alpha_m$ | emb 0.40, pmi 0.35, attr 0.25 | base fusion weights, summing to 1 |
| $\mathcal M_i$ | subset of modalities | signals available for SKU $i$; no receipts means no `pmi` |
| $\tilde\alpha_m$ | $[0,1]$ | re-normalised weight |
| $d_i$ | $>0$ | total similarity mass; positive through a $k_{min}=3$ embedding floor |
| $\tilde W$ | row-stochastic | neighbour-averaging operator |

The training graph contains **warm SKUs only**. Cold SKUs are attached afterwards, so nothing about
them leaks into fitting.

## 2. Control function and demand likelihood

### 2.1 First stage

Price is set after the retailer sees part of the demand shock, so $\mathrm{Cov}(\log P,\varepsilon)\neq0$
and a regression of quantity on price is biased toward zero.

$$\log P_{ist}=\mu_i+\kappa_s+\pi^\top\mathbf Z_{ist}+\lambda^\top\mathbf X_{ist}+v_{ist},\qquad\hat v_{ist}=\log P_{ist}-\widehat{\log P}_{ist}$$

| Symbol | Role |
|---|---|
| $P_{ist}>0$ | shelf price of SKU $i$, store $s$, week $t$ |
| $\mathbf Z_{ist}$ | instruments: log wholesale cost, lagged log price, freight index |
| $\mathbf X_{ist}$ | Fourier seasonality, holiday, promo flag, competitor price index |
| $\mu_i,\kappa_s$ | SKU and store fixed effects |
| $\hat v_{ist}$ | control-function residual |

Validity needs the instruments to move price but not demand except through price. It holds in the
simulator by construction; with real data, lagged price fails if demand shocks are serially
correlated.

### 2.2 Second stage

$$\log(Q_{ist}+1)\sim\mathcal N\big(\alpha_i+\gamma_s+\beta_i\log(P_{ist}/P^0_i)+\delta\hat v_{ist}+\tilde{\mathbf X}_{ist}\boldsymbol\theta,\ \sigma^2\big)$$

| Symbol | Domain | Role |
|---|---|---|
| $Q_{ist}$ | $\ge0$ | units sold |
| $\alpha_i$ | $\mathbb R$ | SKU baseline log demand at list price |
| $\gamma_s$ | $\mathbb R$, $\sum_s\gamma_s=0$ | store effect |
| $\beta_i$ | $\mathbb R$, usually $<0$ | own-price elasticity |
| $P^0_i$ | $>0$ | list price; centering only shifts $\alpha_i$ |
| $\delta$ | $\mathbb R$ | control-function coefficient |
| $\boldsymbol\theta$ | $\mathbb R^7$ | control weights, controls centred at training means |
| $\sigma$ | $>0$ | residual standard deviation |

Priors: $\alpha_i\sim\mathcal N(\mu_\alpha,\sigma_\alpha^2)$, $\mu_\alpha\sim\mathcal N(3,2^2)$,
$\sigma_\alpha\sim\text{HalfNormal}(1.5)$, $\delta\sim\mathcal N(0,2^2)$, $\theta_k\sim\mathcal N(0,0.5^2)$,
$\sigma\sim\text{HalfNormal}(1)$.

### 2.3 Sufficient statistics

With $\mathbf w=(\alpha,\beta,\gamma,\delta,\theta)$ the mean is $Z\mathbf w$, so

$$\log L=-\frac n2\log(2\pi\sigma^2)-\frac{y^\top y-2\mathbf w^\top Z^\top y+\mathbf w^\top Z^\top Z\mathbf w}{2\sigma^2}$$

| Symbol | Role |
|---|---|
| $y$ | vector of $\log(Q+1)$, length $n\approx10^6$ |
| $Z$ | $n\times p$ design matrix, $p=1108$ |
| $Z^\top Z,\ Z^\top y,\ y^\top y$ | computed once on GPU in float64 |

This is the row-level likelihood exactly (tested in `tests/test_pipeline.py`), but each NUTS
leapfrog step costs $O(p^2)$ instead of $O(n)$.

**Limitation.** $\hat v$ is treated as known, so first-stage uncertainty is not propagated. Errors are
also treated as independent although stores share a weekly shock, which makes intervals somewhat
narrower than they should be.

## 3. CAR prior

Full conditional:

$$\beta_i\mid\beta_{-i}\sim\mathcal N\left(\mu_0+\rho\sum_j\tilde W_{ij}(\beta_j-\mu_0),\ \frac{\tau^2}{d_i}\right)$$

**Derivation of the joint.** By Brook's lemma these conditionals are consistent with a Gaussian whose
precision $Q$ has $Q_{ii}=d_i/\tau^2$ and $Q_{ij}=-\rho W_{ij}/\tau^2$, that is

$$\boldsymbol\beta\sim\mathcal N\big(\mu_0\mathbf 1_N,\ \tau^2(D-\rho W)^{-1}\big),\qquad\mu_0\sim\mathcal N(-1.5,1),\ \rho\sim U(0,0.99),\ \tau\sim\text{HalfNormal}(0.5)$$

**Positive definiteness.** For $x\neq0$ and $0\le\rho<1$,
$x^\top(D-\rho W)x=(1-\rho)x^\top Dx+\rho\,x^\top(D-W)x>0$ because $D-W$ is a graph Laplacian
(positive semi-definite) and $d_i>0$.

| Symbol | Role |
|---|---|
| $\boldsymbol\beta\in\mathbb R^N$, $\beta_{-i}$ | all elasticities; all but the $i$-th |
| $\mu_0$ | catalogue mean |
| $\rho$ | pooling strength: 0 gives independent priors, near 1 strong smoothing |
| $\tau$ | conditional scale |
| $\tau^2/d_i$ | node variance: well-connected SKUs shrink harder |
| $\mathbf 1_N$ | vector of ones |

NumPyro's `CAR(loc, correlation=ρ, conditional_precision=1/τ², adj_matrix=W, is_sparse=True)` has
exactly this precision. NUTS runs 4 chains on the GPU, initialised at an SVI (AutoNormal, Adam) median.

### Taxonomy baseline

$$m_d\sim\mathcal N(\mu_0,s_D^2),\ m_c\sim\mathcal N(m_{d(c)},s_C^2),\ m_k\sim\mathcal N(m_{c(k)},s_S^2),\ \beta_i\sim\mathcal N(m_{k(i)},s^2)$$

| Symbol | Role |
|---|---|
| $m_d,m_c,m_k$ | department, category, subcategory means |
| $s_D,s_C,s_S,s$ | level standard deviations, each HalfNormal(0.5) |

Likelihood, instruments and all other priors are identical, so only $p(\boldsymbol\beta)$ differs.

## 4. Cold-start posterior predictive

$$\beta_u\mid\boldsymbol\beta_{warm},\mu_0,\rho,\tau\sim\mathcal N\left(\mu_0+\rho\sum_{j\in\mathcal N(u)}\tilde W_{uj}(\beta_j-\mu_0),\ \frac{\tau^2}{d_u}\right),\quad\tilde W_{uj}=\frac{W_{uj}}{d_u},\ d_u=\sum_jW_{uj}$$

| Symbol | Role |
|---|---|
| $\beta_u$ | elasticity of a SKU with no sales |
| $\boldsymbol\beta_{warm}$ | posterior draws for catalogue SKUs |
| $\tilde W_{uj}$ | weight from embeddings and attributes only |
| $d_u$ | total similarity, controls predictive variance |

It is evaluated once per posterior draw, so hyperparameter uncertainty carries through. It is the
CAR conditional applied to a new node without refitting the warm posterior.

**Implementation note.** Pricing a cold SKU also needs an intercept. We draw
$\alpha_u\sim\mathcal N(\bar\alpha_u,s_u^2)$ with $\bar\alpha_u=\sum_j\tilde W_{uj}\alpha_j$ and
$s_u^2=\sum_j\tilde W_{uj}(\alpha_j-\bar\alpha_u)^2$.

## 5. Constrained price optimization

$$P_i^*=\arg\max_{P\in[P_i^{min},P_i^{max}]}\frac1S\sum_{s=1}^S(P-c_i)\,\mathbb E\big[Q_i(P)\mid\alpha_i^{(s)},\beta_i^{(s)},\sigma^{(s)}\big]\quad\text{s.t.}\quad\frac{P-c_i}{P}\ge m_i^{min}$$

$$\mathbb E[Q_i(P)\mid\cdot]\approx\Big(e^{\alpha_i+\beta_i\log(P/P_i^0)+\text{shift}+\sigma_{eff}^2/2}\sum_{st}e^{\gamma_{st}}-n_{st}\Big)_+,\qquad\sigma_{eff}^2=\sigma^2+\delta^2\mathrm{Var}(\hat v)$$

| Symbol | Role |
|---|---|
| $P_i^*$ | price maximising posterior expected gross profit |
| $c_i$ | unit cost (mean of the last 4 training weeks) |
| $[P^{min},P^{max}]$ | current price $\times(1\mp0.20)$ |
| $m^{min}$ | margin floor, 15% by default |
| $S$ | posterior draws (1000 after thinning) |
| shift | $\theta^\top(x-\bar x)$ for the priced scenario (promo on or off) |
| $n_{st}$ | number of stores |

The $-1$ comes from inverting $\log(Q+1)$. If the margin floor lies above $P^{max}$ the problem is
infeasible; the current price is kept and flagged. The maximiser is found by a two-pass GPU grid
search, which is exact enough in one dimension and cannot stall in a local optimum.

With $|\beta|<1$ profit rises with price across the whole interval, so the optimum sits at $P^{max}$.
The guardrail, not the model, then sets the price.

## Evaluation

$$\mathrm{WAPE}=\frac{\sum|Q-\hat Q|}{\sum Q},\qquad\mathrm{RMSE}=\sqrt{\tfrac1n\sum(Q-\hat Q)^2},\qquad\mathrm{MAE}_\beta=\tfrac1N\sum_i|\bar\beta_i-\beta_i^{true}|$$

| Symbol | Role |
|---|---|
| $Q,\hat Q$ | actual and predicted units in the last 12 weeks |
| $\bar\beta_i$ | posterior mean elasticity |
| 90% coverage | share of true $\beta_i$ inside the 90% highest-density interval |
| margin lift | change in total expected gross profit from moving to $P^*$ |

Margin lift is reported twice. Under the model's own posterior it is optimistic, because the
optimizer picks prices where the model is most hopeful. Under the simulator's true demand curve it is
what would actually have happened in this synthetic world.
