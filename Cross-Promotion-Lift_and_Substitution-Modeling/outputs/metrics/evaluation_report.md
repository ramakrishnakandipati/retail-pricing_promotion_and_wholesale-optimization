# Evaluation report

## Holdout demand accuracy (units)

| Model | Segment | n | RMSE | MAE | WAPE |
|---|---|---|---|---|---|
| Sign-constrained Bayesian | all | 1920 | 29.80 | 20.54 | 18.8% |
| Sign-constrained Bayesian | no_promo | 757 | 23.53 | 17.19 | 18.3% |
| Sign-constrained Bayesian | solo_promo | 477 | 27.99 | 19.91 | 17.8% |
| Sign-constrained Bayesian | co_promo | 686 | 36.46 | 24.67 | 19.8% |
| Unconstrained ridge | all | 1920 | 31.85 | 21.65 | 19.8% |
| Unconstrained ridge | no_promo | 757 | 24.42 | 17.73 | 18.9% |
| Unconstrained ridge | solo_promo | 477 | 31.05 | 21.83 | 19.6% |
| Unconstrained ridge | co_promo | 686 | 38.86 | 25.85 | 20.8% |
| Single-SKU Poisson | all | 1920 | 39.78 | 25.96 | 23.8% |
| Single-SKU Poisson | no_promo | 757 | 25.01 | 18.10 | 19.3% |
| Single-SKU Poisson | solo_promo | 477 | 35.57 | 24.72 | 22.2% |
| Single-SKU Poisson | co_promo | 686 | 53.46 | 35.48 | 28.5% |

## Cross-effect parameter recovery

| Model | Effect | R² (all edges) | R² (matched) | Correlation (matched) | RMSE | Sign accuracy | Wrong-sign edges |
|---|---|---|---|---|---|---|---|
| Sign-constrained Bayesian | sub | 0.006 | 0.383 | 0.701 | 0.0593 | 92.3% | 0 / 192 |
| Sign-constrained Bayesian | comp | 0.571 | -0.400 | 0.642 | 0.0494 | 100.0% | 0 / 164 |
| Unconstrained ridge | sub | -1.987 | -1.726 | 0.588 | 0.1029 | 76.9% | 32 / 192 |
| Unconstrained ridge | comp | 0.183 | -1.683 | 0.604 | 0.0681 | 97.0% | 26 / 164 |

'All edges' = true and learned edges together (a missed or false edge is an error). 'Matched' = edges that are both true and learned. Sign accuracy counts every true edge; a missed edge counts as wrong.

## Own-price elasticity

Bayesian R² 0.791, RMSE 0.206

## Decision audit (25% single-SKU promotions vs ground truth)

* Approved: 7 (truly profitable: 6, loss-making: 1)
* Rejected although profitable: 7
* Net profit MAE 25.41, correlation 0.966

## Promotion ROI (weekly, best depth per SKU)

| Rank | SKU | Depth | E[ΔΠ] | P(ΔΠ>0) | Verdict |
|---|---|---|---|---|---|
| 1 | Green Valley Pretzels | 40% | 163.7 | 1.00 | APPROVE |
| 2 | Harbor Lane Pretzels | 40% | 93.3 | 0.99 | APPROVE |
| 3 | Northpeak Guacamole | 40% | 55.8 | 0.95 | APPROVE |
| 4 | Harbor Lane Avocados | 40% | 57.3 | 0.88 | APPROVE |
| 5 | Harbor Lane Queso | 20% | 27.6 | 0.97 | APPROVE |
| 56 | Red Fox Domestic Lager | 10% | -112.6 | 0.00 | REJECT (CANNIBALIZATION TRAP) |
| 57 | Blue Mesa Soda | 10% | -121.0 | 0.00 | REJECT (CANNIBALIZATION TRAP) |
| 58 | Green Valley Soda | 10% | -122.8 | 0.00 | REJECT (CANNIBALIZATION TRAP) |
| 59 | Blue Mesa Domestic Lager | 10% | -130.8 | 0.00 | REJECT (CANNIBALIZATION TRAP) |
| 60 | Harbor Lane Soda | 10% | -168.6 | 0.00 | REJECT (CANNIBALIZATION TRAP) |

False winners flagged: 34
