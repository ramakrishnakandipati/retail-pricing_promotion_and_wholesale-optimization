# API specification

Start with `python api/app.py` (default `http://127.0.0.1:5055`). Swagger UI is at `/apidocs`.
The server binds to localhost and has no authentication; add both before exposing it.

Errors are JSON `{"error": "..."}` with status 400 (bad payload), 404 (unknown SKU or store) or 500.

## GET /health

```bash
curl http://127.0.0.1:5055/health
```

Returns `status` (`ok` or `degraded`), `gpu`, `checkpoints`, `graph`, `artifacts`.

## GET /api/v1/sku/{sku_id}/neighbors

Query `k` (1-100, default 10).

```bash
curl "http://127.0.0.1:5055/api/v1/sku/SKU0000/neighbors?k=5"
```

Returns `sku_id`, `name`, `department`, `is_cold`, `degree`, `beta` (`mean, sd, p05, p50, p95`) and
`neighbors[]` with `weight`, `w_tilde`, `w_emb`, `w_pmi`, `w_attr`, `beta_mean`.

## POST /api/v1/predict/demand

| Field | Type | Required | Notes |
|---|---|---|---|
| `sku_id` | string | yes | |
| `store` | int | yes | 0-19 |
| `price` | number | yes | > 0 |
| `promo` | bool | no | default false |
| `week` | int | no | adds seasonality |
| `model` | string | no | `graph_car` (default) or `taxonomy` |

```bash
curl -X POST http://127.0.0.1:5055/api/v1/predict/demand -H 'Content-Type: application/json' \
  -d '{"sku_id":"SKU0000","store":0,"price":4.49}'
```

Returns `mean`, `p10`, `p50`, `p90` weekly units.

## POST /api/v1/cold-start/infer

| Field | Type | Required |
|---|---|---|
| `description` | string (1-2000) | yes |
| `brand` | string | yes |
| `size` | `single`, `regular`, `large`, `multipack` | yes |
| `price_tier` | `value`, `mid`, `premium` | yes |
| `dietary_tags` | string[] | no |
| `price`, `cost` | number | no; both together add `price_recommendation` |

```bash
curl -X POST http://127.0.0.1:5055/api/v1/cold-start/infer -H 'Content-Type: application/json' \
  -d '{"description":"Sunfield granola, large pack. Nutritious choice for a healthy lifestyle.","brand":"Sunfield","size":"large","price_tier":"mid","dietary_tags":["Organic"],"price":5.5,"cost":3.2}'
```

Returns `degree`, `beta`, `alpha`, `neighbors[]`, `unknown_attributes`, optional `price_recommendation`.

## POST /api/v1/optimize/price

| Field | Type | Default |
|---|---|---|
| `sku_id` | string | required |
| `cost` | number | latest observed |
| `current_price` | number | latest shelf price |
| `price_band` | 0-0.9 | 0.20 |
| `min_margin` | 0-0.95 | 0.15 |
| `promo` | bool | false |
| `include_curves` | bool | false |

```bash
curl -X POST http://127.0.0.1:5055/api/v1/optimize/price -H 'Content-Type: application/json' \
  -d '{"sku_id":"SKU0000","min_margin":0.2}'
```

Returns `optimal_price`, `feasible`, expected units and profit at current and optimal price,
`profit_lift_pct` and, if requested, `curves`.
