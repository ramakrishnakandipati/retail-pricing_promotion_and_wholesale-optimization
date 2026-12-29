r"""LaTeX formulas and parameter glossaries shared by the UI and the API docs."""

CENSORING = r"y_{i,t}=\min\left(D_{i,t},\,I^{\text{start}}_{i,t}\right),\qquad s_{i,t}=\mathbb{I}\left(I^{\text{end}}_{i,t}=0\;\lor\;y_{i,t}\ge I^{\text{start}}_{i,t}\right)"
STRUCTURE = r"\mu_{i,t}=\exp\left(\alpha_i+\beta_i\ln p_{i,t}+\boldsymbol{\gamma}^\top\mathbf{x}_{i,t}\right),\qquad \beta_i=-\mathrm{softplus}(\tilde\beta_i)<0"
LIKELIHOOD = r"\ln\mathcal{L}(\theta)=\sum_{s_{i,t}=0}\ln P(D_{i,t}=y_{i,t}\mid\mu_{i,t},\phi)+\sum_{s_{i,t}=1}\ln P(D_{i,t}\ge y_{i,t}\mid\mu_{i,t},\phi)"
SURVIVAL = r"P_{\text{Pois}}(D\ge y\mid\mu)=\frac{\gamma(y,\mu)}{\Gamma(y)}=\mathrm{gammainc}(y,\mu),\qquad P_{\text{NB}}(D\ge y\mid\mu,\phi)=I_{\frac{\mu}{\mu+\phi}}(y,\phi)"
PRIMAL = r"\max_{\{p_t\}}\sum_{t=1}^{T}(p_t-c)\,\hat D_t(p_t)\quad\text{s.t.}\quad\sum_{t=1}^{T}\hat D_t(p_t)\le I_{\text{total}},\quad p_t\in[p_{\min},p_{\max}]"
LAGRANGIAN = r"\mathcal{L}(p_{1:T},\lambda_{\text{inv}})=\sum_{t=1}^{T}\left(p_t-(c+\lambda_{\text{inv}})\right)\hat D_t(p_t)+\lambda_{\text{inv}}I_{\text{total}},\qquad\lambda_{\text{inv}}\ge0"
SLACKNESS = r"\lambda_{\text{inv}}^*\left(\sum_{t=1}^{T}\hat D_t(p_t^*(\lambda_{\text{inv}}^*))-I_{\text{total}}\right)=0"
CLOSED_FORM = r"p_t^*(\lambda)=\mathrm{clip}\left(\frac{\beta(c+\lambda)}{1+\beta},\,p_{\min},\,p_{\max}\right)\ (\beta<-1),\qquad p_t^*=p_{\max}\ (\beta\ge-1)"

EQUATIONS = [
    ("Right censoring", CENSORING),
    ("Structural demand", STRUCTURE),
    ("Censored log likelihood", LIKELIHOOD),
    ("Survival functions", SURVIVAL),
    ("Scarcity-constrained pricing", PRIMAL),
    ("Lagrangian", LAGRANGIAN),
    ("Complementary slackness", SLACKNESS),
    ("Inner solution", CLOSED_FORM),
]

# (symbol, domain, units, business meaning)
GLOSSARY = [
    (r"$y_{i,t}$", r"$\mathbb{Z}_{\ge0}$", "units", "Observed POS sales of SKU i on day t"),
    (r"$D_{i,t}$", r"$\mathbb{Z}_{\ge0}$", "units", "Unobserved true latent demand"),
    (r"$I^{\text{start}}_{i,t}, I^{\text{end}}_{i,t}$", r"$\mathbb{Z}_{\ge0}$", "units", "On-hand stock at start and end of day"),
    (r"$s_{i,t}$", r"$\{0,1\}$", "flag", "1 if the day is right-censored by a stockout"),
    (r"$\mu_{i,t}$", r"$>0$", "units/day", "Expected unconstrained demand rate"),
    (r"$\alpha_i$", r"$\mathbb{R}$", "log units", "SKU baseline log-demand intercept"),
    (r"$\beta_i$", r"$<0$", "none", "Own-price elasticity of demand"),
    (r"$p_{i,t}$", r"$>0$", "USD/unit", "Retail selling price"),
    (r"$\mathbf{x}_{i,t}$", r"$\mathbb{R}^K$", "mixed", "Promo depth, display, feature, weekend, seasonality"),
    (r"$\boldsymbol{\gamma}$", r"$\mathbb{R}^K$", "log units", "Covariate effects on demand"),
    (r"$\phi$", r"$>0$", "none", "NB dispersion, Var(D) = mu + mu^2/phi"),
    (r"$\theta$", "-", "-", "All learnable parameters (alpha, beta, gamma, phi)"),
    (r"$T$", r"$\mathbb{Z}_{>0}$", "days", "Selling horizon before replenishment or markdown"),
    (r"$p_t$", r"$[p_{\min},p_{\max}]$", "USD/unit", "Decision price on horizon day t"),
    (r"$c$", r"$\ge0$", "USD/unit", "Unit landed cost of goods"),
    (r"$\hat D_t(p)$", r"$>0$", "units/day", "Unconstrained demand forecast at price p"),
    (r"$I_{\text{total}}$", r"$\ge0$", "units", "Stock allocatable across the whole horizon"),
    (r"$\lambda_{\text{inv}}$", r"$\ge0$", "USD/unit", "Shadow price of scarce stock, a surcharge on unit cost"),
]


def glossary_markdown() -> str:
    rows = ["| Symbol | Domain | Units | Meaning |", "|---|---|---|---|"]
    rows += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in GLOSSARY]
    return "\n".join(rows)
