"""Single source for the equations and glossary used by the README, Swagger and the UI."""
from __future__ import annotations

FORMULAS: list[tuple[str, str]] = [
    ("A. Lower level: retailer best response",
     r"p_{r,k}^* = \arg\max_{p_r \in \mathcal{G}_k} \Big[ \big(p_r - (p_w - a_{\text{off}}) + a_{\text{scan}}\,"
     r"\mathbb{I}(p_r \le p_{\text{promo}})\big)\, D_{r,k}(p_r, \mathbf{x}_{k,t}) - \lambda_k "
     r"\big(m_{r,k}(p_r) - \bar{m}_k\big)^2 \Big]"),
    ("Realised retail margin",
     r"m_{r,k}(p_r) = \frac{p_r - (p_w - a_{\text{off}}) + a_{\text{scan}}\,\mathbb{I}(p_r \le p_{\text{promo}})}{p_r}"),
    ("B. Upper level: wholesaler (leader)",
     r"\max_{p_w, a_{\text{off}}, a_{\text{scan}}} \sum_{k=1}^K \Big(p_w - c_w - a_{\text{off},k} - a_{\text{scan},k}\,"
     r"\mathbb{I}(p_{r,k}^* \le p_{\text{promo}}) - \phi_{\text{div},k}\max(0, a_{\text{off},k} - "
     r"\bar{a}_{\text{off}})\Big) D_{r,k}(p_{r,k}^*, \mathbf{x}_{k,t})"),
    ("Constraint 1: wholesaler margin floor",
     r"\frac{p_w - c_w - a_{\text{off},k} - a_{\text{scan},k}\,\mathbb{I}(p_{r,k}^* \le p_{\text{promo}})}{p_w}"
     r" \ge m_{w,\min}"),
    ("Constraint 2: DMA channel parity (Robinson-Patman guardrail)",
     r"|p_{w,k} - p_{w,j}| \le \Delta_{\max} \quad \forall (k,j) \in \text{same DMA}"),
    ("Constraint 3: total trade spend budget",
     r"\sum_{k=1}^K \big(a_{\text{off},k} + a_{\text{scan},k}\,\mathbb{I}(p_{r,k}^* \le p_{\text{promo}})\big)\,"
     r"D_{r,k}(p_{r,k}^*) \le B_{\text{trade}}"),
    ("C. Asymmetric error-correction pass-through",
     r"\Delta p_{r,k,t} = \alpha_k + \tau_k^+ \Delta p_{w,k,t}^+ + \tau_k^- \Delta p_{w,k,t}^- + \gamma_k "
     r"\Delta a_{\text{scan},k,t} + \theta_k \big(p_{r,k,t-1} - \beta_k p_{w,k,t-1}\big) + \epsilon_{k,t}"),
    ("D. Consumer end demand",
     r"\log D_{r,k,t} = \mu_k + \eta_k \log p_{r,k,t} + \delta_k \mathbb{I}(p_{r,k,t} \le p_{\text{promo}}) + "
     r"\mathbf{w}^\top \mathbf{x}_{k,t} + \varepsilon_{k,t}"),
]

GLOSSARY: list[tuple[str, str]] = [
    (r"p_w", "Wholesale invoice list price per unit ($/unit)."),
    (r"c_w", "Wholesaler unit landed cost of goods sold ($/unit)."),
    (r"p_r, p_{r,k}^*", "Retail shelf price and account k's profit-maximising shelf price ($/unit)."),
    (r"p_{\text{promo}}", "Contracted retail promotional price ceiling that unlocks scan-back rebates ($/unit)."),
    (r"\mathcal{G}_k", "Retailer k's discrete shelf price grid (.49, .79, .99 endings)."),
    (r"a_{\text{off},k}", "Off-invoice unit allowance deducted from the wholesale invoice ($/unit)."),
    (r"a_{\text{scan},k}", "Scan-back rebate per unit scanned at or below p_promo ($/unit)."),
    (r"\tau_k^+, \tau_k^-", "Asymmetric pass-through rates for wholesale price increases and cuts."),
    (r"\theta_k, \beta_k", "Error-correction speed and long-run wholesale-to-retail markup factor."),
    (r"\lambda_k, \bar{m}_k", "Retailer margin-target adherence penalty ($) and target gross margin."),
    (r"\phi_{\text{div},k}, \bar{a}_{\text{off}}", "Forward-buying / diverting penalty and its off-invoice threshold."),
    (r"\eta_k, \delta_k", "Account-SKU own-price elasticity (< 0) and promotional display/feature lift."),
    (r"\Delta_{\max}", "Maximum wholesale price spread between accounts in one DMA ($/unit)."),
    (r"B_{\text{trade}}", "Total trade spend budget cap ($ per week)."),
    (r"m_{w,\min}", "Minimum wholesaler margin floor."),
]


def markdown_formulas() -> str:
    # math fences keep GitHub's Markdown pass from altering backslashes
    return "\n\n".join(f"**{title}**\n\n```math\n{tex}\n```" for title, tex in FORMULAS)


def markdown_glossary() -> str:
    rows = "\n".join(f"| ${sym}$ | {text.replace('$/unit', 'USD/unit').replace('($', '(USD').replace('$', 'USD')} |"
                     for sym, text in GLOSSARY)
    return "| Symbol | Meaning |\n|---|---|\n" + rows
