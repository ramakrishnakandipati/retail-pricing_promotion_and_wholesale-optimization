# Mathematical formulation

## A. Dual-graph neighbourhoods

**Substitution neighbourhood**

```math
\mathcal{S}_i = \left\{ j \neq i \;\middle|\; \text{Subcat}(i) = \text{Subcat}(j) \;\land\; \cos(\mathbf{e}_i, \mathbf{e}_j) > \tau_{\text{sub}} \;\land\; \text{PMI}(i, j) < \tau_{\text{co}} \right\}
```

keeping the top $K_{\text{sub}}$ by cosine similarity.

**Complement neighbourhood**

```math
\mathcal{C}_i = \left\{ k \;\middle|\; \text{Subcat}(i) \neq \text{Subcat}(k) \;\land\; \text{PMI}(i, k) > \tau_{\text{comp}} \;\land\; \text{Support}(i, k) \ge s_{\min} \right\}
```

keeping the top $K_{\text{comp}}$ by PMI, where

```math
\text{PMI}(i, k) = \log \frac{P(i \in B \land k \in B)}{P(i \in B)\,P(k \in B)}
```

## B. Negative Binomial cross-promotion demand

```math
y_{it} \sim \text{NegativeBinomial2}(\mu_{it}, \phi)
```

```math
\log\mu_{it} = \alpha_i + \beta_i \log\frac{p_{it}}{p_i^{\text{reg}}}
+ \underbrace{\sum_{j \in \mathcal{S}_i} \gamma_{ij}^{\text{sub}}\, \text{Promo}_{jt}}_{\text{cannibalization } (\gamma<0)}
+ \underbrace{\sum_{k \in \mathcal{C}_i} \gamma_{ik}^{\text{comp}}\, \text{Promo}_{kt}}_{\text{halo } (\gamma>0)}
+ \underbrace{\sum_{j} \left[\Gamma_{\text{low-rank}}\right]_{ij} \text{Promo}_{jt}}_{\text{residual spillover}}
+ \mathbf{X}_{t}\boldsymbol{\theta}
```

```math
\Gamma_{\text{low-rank}} = \left(U V^T\right) \odot \mathbf{M}_{\text{outside}}, \qquad \text{Promo}_{jt} = \frac{d_{jt}}{d_{\text{ref}}}
```

$d_{jt}$ is the discount depth and $d_{\text{ref}} = 0.25$, so each $\gamma$ is the log-demand effect of a 25% promotion.

## C. Sign-constrained hierarchical priors

```math
\gamma_{ij}^{\text{sub}} \sim -\text{HalfNormal}(\sigma_s), \qquad \gamma_{ik}^{\text{comp}} \sim +\text{HalfNormal}(\sigma_c), \qquad \sigma_s,\sigma_c \sim \text{HalfNormal}(0.25)
```

```math
\alpha_i \sim \mathcal{N}(\mu_\alpha, \sigma_\alpha^2), \quad \beta_i \sim \mathcal{N}(-1.5, 0.8^2), \quad U_{im}, V_{im} \sim \mathcal{N}(0, \sigma_r^2), \quad \boldsymbol{\theta} \sim \mathcal{N}(0, 0.5^2), \quad \phi \sim \text{Exponential}(1)
```

## D. Net category incrementality and decision rule

For one promoted SKU $a$, per posterior draw $s$:

```math
\Delta \Pi_{\text{net}}^{(s)}(a) = \underbrace{\left(\hat y_a^{\text{promo},(s)} - \hat y_a^{\text{base},(s)}\right)(p_a^{\text{promo}} - c_a) - \hat y_a^{\text{base},(s)}(p_a^{\text{reg}} - p_a^{\text{promo}})}_{\text{promoted SKU}}
+ \underbrace{\sum_{j:\, a \in \mathcal{S}_j} \Delta\hat y_j^{(s)} (p_j - c_j)}_{\text{cannibalization}}
+ \underbrace{\sum_{k:\, a \in \mathcal{C}_k} \Delta\hat y_k^{(s)} (p_k - c_k)}_{\text{halo}}
+ \underbrace{\sum_{l} \Delta\hat y_l^{\text{res},(s)} (p_l - c_l)}_{\text{residual}}
```

**Direction of the sums.** Promoting $a$ changes the demand of every SKU whose neighbourhood *contains* $a$.
Because top-K neighbourhoods are not symmetric, this is not the same set as $\mathcal{S}_a$ or $\mathcal{C}_a$.

**Exact split.** When one SKU $j$ receives several channels, with log-demand effects $s_j, c_j, l_j$,
its unit change is split with the logarithmic mean $L(y_1,y_0) = (y_1-y_0)/\log(y_1/y_0)$:

```math
\Delta\hat y_j = L\left(\hat y_j^{\text{promo}}, \hat y_j^{\text{base}}\right)(s_j + c_j + l_j)
```

so the three parts always add up to the total.

**Approve** promotion $a$ if and only if

```math
P\left(\Delta\Pi_{\text{net}}(a) > 0\right) = \frac{1}{S}\sum_{s=1}^{S} \mathbb{I}\left(\Delta\Pi_{\text{net}}^{(s)}(a) > 0\right) \ge \tau_{\text{prob}}, \qquad \tau_{\text{prob}} = 0.80
```

Calendar ranking uses the risk-adjusted score $E[\Delta\Pi] - \lambda\,\text{SD}[\Delta\Pi]$ with $\lambda = 0.5$.
A **False Winner** lifts its own units by at least 15% while $E[\Delta\Pi_{\text{net}}] < 0$.
Multi-week campaigns scale the weekly result; stockpiling and pull-forward are not modelled.

## Parameter glossary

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
| $\mathbf{M}_{\text{outside}}$ | $\lbrace 0,1 \rbrace$ | $N \times N$ | 1 for pairs outside $\mathcal{S}_i \cup \mathcal{C}_i$, 0 on the diagonal |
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
