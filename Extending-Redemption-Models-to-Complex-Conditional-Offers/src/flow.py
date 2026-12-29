"""End-to-end flow of individual offers, with the metrics produced at every stage.

One builder feeds the workbench tab, ``outputs/metrics/flow_examples.json`` and the README section,
so all three show the same numbers.  ``python -m src.flow``

Each offer type gets two examples, picked from a fixed candidate list using model estimates only:
the best margin that passes the guardrails, and the worst margin. The synthetic truth is used
afterwards to check each decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.data.synthetic_generator import respond
from src.evaluation.metrics import true_choice_model
from src.features.offer_decomposer import parse_offer
from src.models.nested_logit_bundle import economics
from src.serving import Service, ShopperState
from src.utils import load_config, out_dir, read_json, seed_everything, write_json
from src.utils.logger import get_logger

STAGES = ["Offer and shoppers", "Baseline", "Offer decomposition", "Response model",
          "Incrementality and guardrails", "Decision"]
FLOW_TYPES = {"multi_tier": ("Multi-tier spend offer", "Multi-tier"),
              "basket": ("Category basket offer", "Basket"),
              "bundle": ("Fixed-price bundle", "Bundle")}
BCR_LIMIT = 0.65
LADDERS = [[(60, 3), (90, 6)], [(50, 2)], [(40, 1.5), (70, 4), (100, 8)], [(75, 3), (110, 6)], [(55, 1.1)],
           [(60, 9)]]
BASKETS = [("Snacks", 4, 0.20), ("Household", 3, 0.25), ("Snacks", 5, 0.05), ("Beverages", 6, 0.10),
           ("Dairy", 3, 0.15), ("Snacks", 3, 0.05),
           ("Snacks", 7, 0.02), ("Snacks", 5, 0.02), ("Household", 4, 0.02)]
TRUTH_TRIPS = 400_000


def money(value: float, digits: int = 2) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.{digits}f}"


def offer_text(offer: dict, families: list | None = None) -> str:
    if offer["type"] == "multi_tier":
        return ", ".join(f"spend ${t['threshold']:g} get ${t['reward']:g}" for t in offer["tiers"])
    if offer["type"] == "basket":
        return f"buy {offer['min_units']} {offer['category']} items, get {offer['discount_pct']:.0%} off"
    family = families[offer["family_id"]]
    return f"{family['name']} trio at ${family['trio_price']:.2f} (separately ${sum(family['prices']):.2f})"


class FlowBuilder:
    def __init__(self, service: Service | None = None):
        self.service = service or Service()
        cfg = self.cfg = self.service.cfg
        data, metrics = out_dir(cfg, "data"), out_dir(cfg, "metrics")
        self.summary = read_json(metrics / "evaluation_summary.json")
        self.hurdle_log = read_json(metrics / "hurdle_training.json")
        self.nested_log = read_json(metrics / "nested_logit_training.json")
        self.tau = cfg["guardrails"]["tau_osr"]
        self.truth_model = true_choice_model(self.service)

        trips = pd.read_parquet(data / "trips.parquet")
        scores = pd.read_parquet(data / "baseline_scores.parquet")
        control = (trips.offer_type == "control").to_numpy()
        self.baseline_error = {}
        for name, column, observed in (("spend", "b0_spend", "spend"), ("units", "b0_units", "focal_units0")):
            frame = pd.DataFrame({"segment": trips.segment[control], "error": trips[observed][control]
                                  - scores[column][control]})
            self.baseline_error[name] = frame.groupby("segment").error.agg(
                mae=lambda e: e.abs().mean(), bias=lambda e: -e.mean())
        rows = pd.read_parquet(data / "holdout_scores.parquet")
        self.model_quality = {}
        for kind, offer_types in (("multi_tier", ["multi_tier"]), ("basket", ["units"])):
            part = rows[rows.offer_type.isin(offer_types)]
            self.model_quality[kind] = {
                "rows": len(part), "auc": roc_auc_score(part.qualified, part.p_qual),
                "brier": float(((part.p_qual - part.qualified) ** 2).mean()),
                "window": (float(part.p_window.mean()), float(part.in_window.mean()))}

    # ---- example selection -------------------------------------------------------------
    def _evaluate(self, offer: dict, segment: str) -> dict:
        if offer["type"] == "bundle":
            out = self.service.predict_bundle({"family_id": offer["family_id"], "segment": segment})
            passes = out["bcr"] < BCR_LIMIT
        else:
            out = self.service.predict_hurdle(offer, {"segment": segment})
            passes = out["osr"] <= self.tau and \
                out["tiers"][0]["p_qual"] >= self.cfg["guardrails"]["min_redemption"]
        return {"offer": offer, "segment": segment, "out": out, "passes": passes}

    def examples(self) -> list[dict]:
        candidates = {
            "multi_tier": [{"type": "multi_tier", "tiers": [{"threshold": t, "reward": r} for t, r in ladder]}
                           for ladder in LADDERS],
            "basket": [{"type": "basket", "category": c, "min_units": n, "discount_pct": z} for c, n, z in BASKETS],
            "bundle": [{"type": "bundle", "family_id": f["family_id"]} for f in self.service.families]}
        picks = []
        for kind, offers in candidates.items():
            scored = [self._evaluate(o, s) for o in offers for s in self.service.segments]
            margin = lambda e: e["out"]["delta_gm"]
            passing = [e for e in scored if e["passes"]] or scored
            for number, pick in enumerate((max(passing, key=margin), min(scored, key=margin)), 1):
                picks.append({"kind": kind, "number": number, **pick})
        return picks

    # ---- synthetic truth ----------------------------------------------------------------
    def _true_hurdle(self, offer: dict, segment: str) -> dict:
        """Replay the generator's behaviour for this offer on the segment's shoppers, ordinary weekday."""
        parsed = parse_offer(offer)
        thresholds, rewards, is_units, price, category = self.service.ladder(parsed)
        rng = np.random.default_rng(self.cfg["seed"])
        seg_id = self.service.segment_index(segment)
        shoppers = self.service.shoppers
        pool = np.flatnonzero(shoppers.segment.to_numpy() == seg_id)
        who = rng.choice(pool, TRUTH_TRIPS)
        level = shoppers.spend_level.to_numpy()[who]
        if is_units:
            rate = level / shoppers.hist_unit_price.to_numpy()[who] * shoppers[f"affinity_{category}"].to_numpy()[who]
            y0 = rng.poisson(rate * rng.lognormal(-0.5 * 0.2**2, 0.2, TRUTH_TRIPS)).astype(float)
        else:
            y0 = np.round(level * rng.lognormal(-0.5 * 0.22**2, 0.22, TRUTH_TRIPS), 2)
        T, R = np.full((TRUTH_TRIPS, 3), np.nan), np.full((TRUTH_TRIPS, 3), np.nan)
        T[:, :len(thresholds)], R[:, :len(rewards)] = thresholds, rewards
        seg = np.full(TRUTH_TRIPS, seg_id)
        stretch = self.cfg["segments"][segment]["stretch"] + 0.5 * shoppers.eta_true.to_numpy()[who]
        y, stretched, _ = respond(self.cfg, rng, seg, stretch, y0, T, R, np.full(TRUTH_TRIPS, price),
                                  np.full(TRUTH_TRIPS, is_units), int(parsed.multi_category), int(parsed.exact_sku),
                                  np.ones(TRUTH_TRIPS, dtype=bool))
        paid, organic = np.zeros(TRUTH_TRIPS), np.zeros(TRUTH_TRIPS)
        for t, r in zip(thresholds, rewards):
            paid = np.where(y >= t, r, paid)
            organic = np.where(y0 >= t, r, organic)
        margin = self.cfg["data"]["categories"][offer["category"]]["margin"] if is_units \
            else self.cfg["economics"]["margin"]
        return {"delta_gm": float(((y - y0) * price * margin - paid).mean()), "incremental": float((y - y0).mean()),
                "reward": float(paid.mean()), "osr": float(organic.sum() / max(paid.sum(), 1e-9)),
                "p_qual": float((y >= thresholds[0]).mean()), "stretch_share": float(stretched.mean())}

    def _true_bundle(self, offer: dict, segment: str) -> dict:
        service = self.service
        pop = service.population(ShopperState(segment=segment))
        ids = pop["shopper"].cpu().numpy()
        n, family = len(ids), service.families[offer["family_id"]]
        affinity = service.shoppers[[f"affinity_{c}" for c in range(len(service.categories))]].to_numpy()[ids]
        tensor = lambda v: torch.as_tensor(np.array(v), dtype=torch.float32, device=service.device)
        batch = {"segment": pop["segment"], "family": torch.full((n,), offer["family_id"], device=service.device),
                 "prices": tensor(family["prices"]).expand(n, 3), "duo": tensor(np.full(n, family["duo_price"])),
                 "trio": tensor(np.full(n, family["trio_price"])),
                 "affinity": tensor(affinity[:, family["categories"]] * len(service.categories)),
                 "offered": tensor(np.ones(n))}
        with torch.no_grad():
            with_bundle = self.truth_model(batch)[0].exp()
            without = self.truth_model({**batch, "offered": torch.zeros(n, device=service.device)})[0].exp()
        out = economics(with_bundle, without, batch, tensor(family["unit_costs"]).expand(n, 3))
        return {**out, "p_bundle": float(with_bundle[:, 5:].sum(1).mean())}

    # ---- stages -------------------------------------------------------------------------
    def _hurdle_stages(self, ex: dict) -> tuple[list, dict, dict]:
        offer, segment, out = ex["offer"], ex["segment"], ex["out"]
        kind, seg_id = offer["type"], self.service.segment_index(segment)
        name = "units" if kind == "basket" else "spend"
        unit = out["unit"]
        amount = (lambda v: f"{v:.2f} units") if unit == "units" else money
        decomposed = self.service.decompose(offer, {"segment": segment})
        error = self.baseline_error[name].loc[seg_id]
        quality = self.model_quality[kind]
        truth = self._true_hurdle(offer, segment)
        lift_margin = out["delta_gm"] + out["expected_reward"]

        stage1 = (f"{segment}: {offer_text(offer)}", [
            ("Offer", offer_text(offer)), ("Segment", segment), ("Shoppers scored", f"{out['shoppers']:,}"),
            ("Gross margin share", f"{out['margin']:.0%}")])
        stage2 = (f"unpromoted baseline {amount(out['baseline'])}", [
            ("Mean predicted baseline", amount(out["baseline"])),
            ("Segment MAE on control trips", amount(error.mae)),
            ("Segment bias (predicted minus observed)", amount(error.bias)),
            ("Model R² on control trips", f"{self.summary['baseline'][name]['r2']:.3f}")])
        rows = []
        for i, tier in enumerate(decomposed["tiers"], 1):
            rows += [(f"Tier {i}: threshold distance ΔB", amount(tier["delta_b"])),
                     (f"Tier {i}: median marginal rate r_marg", f"{tier['r_marg']:.3f}"),
                     (f"Tier {i}: already qualify on baseline", f"{tier['organic_qualifier_share']:.1%}")]
        rows.append(("Hurdle complexity H", f"{decomposed['tiers'][-1]['h_m']:.2f}"))
        stage3 = (f"tier 1 needs {amount(decomposed['tiers'][0]['delta_b'])} more on average", rows)
        rows = []
        for i, tier in enumerate(out["tiers"], 1):
            rows += [(f"Tier {i}: P(qualify), with offer / without", f"{tier['p_qual']:.1%} / "
                                                                    f"{tier['p_qual_no_offer']:.1%}"),
                     (f"Tier {i}: bunching probability / expected excess",
                      f"{tier['pi_bunch']:.1%} / {amount(tier['expected_excess'])}")]
        rows += [("Holdout AUC / Brier, this offer type", f"{quality['auc']:.3f} / {quality['brier']:.3f}"),
                 ("Holdout share just above threshold, predicted / observed",
                  f"{quality['window'][0]:.1%} / {quality['window'][1]:.1%}")]
        first = out["tiers"][0]
        stage4 = (f"qualify {first['p_qual']:.0%} with offer, {first['p_qual_no_offer']:.0%} without", rows)
        stage5 = (f"net margin {money(out['delta_gm'])} per shopper", [
            (f"Extra {unit} per shopper", amount(out["expected_incremental"])),
            ("Margin on extra spend", money(lift_margin)), ("Expected reward cost", money(out["expected_reward"])),
            ("Net incremental margin ΔGM", money(out["delta_gm"])),
            ("Organic subsidy rate, indicator / probabilistic",
             f"{out['osr']:.1%} / {out['osr_probabilistic']:.1%}")])
        chart = {"type": "margin", "labels": ["Margin on extra spend", "Reward cost", "Net margin"],
                 "model": [lift_margin, -out["expected_reward"], out["delta_gm"]],
                 "truth": [truth["delta_gm"] + truth["reward"], -truth["reward"], truth["delta_gm"]]}
        reasons = []
        if out["delta_gm"] <= 0:
            reasons.append("loses margin")
        if out["osr"] > self.tau:
            reasons.append("organic subsidy above limit")
        if first["p_qual"] < self.cfg["guardrails"]["min_redemption"]:
            reasons.append("too few redeem")
        check = [("True net incremental margin", money(truth["delta_gm"])),
                 (f"True extra {unit} per shopper", amount(truth["incremental"])),
                 ("True organic subsidy rate", f"{truth['osr']:.1%}"),
                 ("True tier 1 qualification", f"{truth['p_qual']:.1%}")]
        result = {"reasons": reasons, "guard": ("Organic subsidy rate", f"{out['osr']:.1%} (limit {self.tau:.0%})"),
                  "expected": out["delta_gm"], "true": truth["delta_gm"], "check": check, "chart": chart,
                  "osr": out["osr"], "true_osr": truth["osr"]}
        return [stage1, stage2, stage3, stage4, stage5], result, truth

    def _bundle_stages(self, ex: dict) -> tuple[list, dict, dict]:
        offer, segment, out = ex["offer"], ex["segment"], ex["out"]
        family = self.service.families[offer["family_id"]]
        decomposed = self.service.decompose({**offer, "variant": "trio"})
        truth = self._true_bundle(offer, segment)
        estimates = self.nested_log["estimates"]
        base = out["shares_without_bundle"]
        a_la_carte = lambda s: s["item_1"] + s["item_2"] + s["item_3"] + s["all_separate"]
        seg_id = self.service.segment_index(segment)

        stage1 = (f"{segment}: {family['name']} bundle", [
            ("Offer", offer_text(offer, self.service.families)), ("Segment", segment),
            ("Shoppers scored", f"{out['shoppers']:,}"),
            ("Component prices", ", ".join(money(p) for p in family["prices"])),
            ("Duo / trio price", f"{money(out['duo_price'])} / {money(out['trio_price'])}")])
        stage2 = (f"without bundle: {1 - base['none']:.0%} buy something", [
            ("Buy nothing", f"{base['none']:.1%}"), ("Buy a la carte", f"{a_la_carte(base):.1%}"),
            ("Buy all three separately", f"{base['all_separate']:.1%}")])
        stage3 = (f"affinity-adjusted saving {money(decomposed['delta_p_b'])}", [
            ("List savings", money(decomposed["list_savings"])), ("PMI of the components", f"{decomposed['pmi']:.2f}"),
            ("Bundle price advantage ΔP_B", money(decomposed["delta_p_b"]))])
        stage4 = (f"{out['p_bundle']:.0%} choose a bundle", [
            ("P(bundle), duo / trio", f"{out['shares']['bundle_duo']:.1%} / {out['shares']['bundle_trio']:.1%}"),
            ("P(a la carte) with bundle", f"{a_la_carte(out['shares']):.1%}"),
            ("Inclusive value, nest A / nest B", f"{out['inclusive_value_a']:.2f} / {out['inclusive_value_b']:.2f}"),
            ("Fitted λ_A / λ_B (truth)", f"{estimates['lambda_a']:.3f} / {estimates['lambda_b']:.3f} "
             f"({self.cfg['bundle_truth']['lambda_a']} / {self.cfg['bundle_truth']['lambda_b']})"),
            ("Fitted price sensitivity β (truth)",
             f"{estimates['beta'][seg_id]:.3f} ({self.cfg['segments'][segment]['beta']})"),
            ("Holdout negative log likelihood", f"{self.nested_log['holdout_nll']:.4f}")])
        stage5 = (f"net margin {money(out['delta_gm'], 3)} per shopper", [
            ("Units sold through bundles per shopper", f"{out['delta_q_bundle']:.3f}"),
            ("Change in a la carte units", f"{out['delta_q_alacarte']:.3f}"),
            ("Cannibalization ratio BCR", f"{out['bcr']:.3f}"),
            ("Net incremental margin ΔGM", money(out["delta_gm"], 3))])
        chart = {"type": "shares", "labels": list(out["shares"]), "without": list(base.values()),
                 "with": list(out["shares"].values())}
        reasons = []
        if out["delta_gm"] <= 0:
            reasons.append("loses margin")
        if out["bcr"] >= BCR_LIMIT:
            reasons.append("mostly cannibalization")
        check = [("True net incremental margin", money(truth["delta_gm"], 3)),
                 ("True cannibalization ratio", f"{truth['bcr']:.3f}"),
                 ("True P(bundle)", f"{truth['p_bundle']:.1%}")]
        result = {"reasons": reasons, "guard": ("Cannibalization ratio", f"{out['bcr']:.2f} (limit {BCR_LIMIT})"),
                  "expected": out["delta_gm"], "true": truth["delta_gm"], "check": check, "chart": chart,
                  "bcr": out["bcr"], "true_bcr": truth["bcr"]}
        return [stage1, stage2, stage3, stage4, stage5], result, truth

    def build(self, ex: dict) -> dict:
        builder = self._bundle_stages if ex["kind"] == "bundle" else self._hurdle_stages
        parts, result, _ = builder(ex)
        verdict = "REJECT" if result["reasons"] else "LAUNCH"
        correct = (result["expected"] > 0) == (result["true"] > 0)
        decision = [("Verdict", verdict),
                    ("Reason", ", ".join(result["reasons"]) or "positive margin within guardrails"),
                    ("Guardrail: " + result["guard"][0], result["guard"][1]), *result["check"],
                    ("Model margin has the same sign as truth", "yes" if correct else "no")]
        parts.append((verdict + (f": {result['reasons'][0]}" if result["reasons"] else ""), decision))
        title, short = FLOW_TYPES[ex["kind"]]
        keys = ("expected", "true", "osr", "true_osr", "bcr", "true_bcr")
        return {"kind": ex["kind"], "number": ex["number"], "slug": f"{ex['kind']}_{ex['number']}",
                "label": f"{short} {ex['number']}", "title": f"{title} {ex['number']}: {parts[0][0]}",
                "verdict": verdict, "correct": bool(correct), "chart": result["chart"],
                "result": {k: result[k] for k in keys if k in result},
                "stages": [{"stage": i, "name": name, "summary": summary, "metrics": [list(m) for m in metrics]}
                           for i, (name, (summary, metrics)) in enumerate(zip(STAGES, parts), 1)]}

    def stage_metrics(self, flows: list[dict]) -> list[list[str]]:
        """Overall quality of each stage across the holdout: [stage, metric, value]."""
        s, hurdle, overall = self.summary, self.summary["hurdle"], self.summary["overall"]
        bundle = s["bundle"]
        data = read_json(out_dir(self.cfg, "data") / "dataset_summary.json")
        recovery = bundle["parameter_recovery"]
        error = np.mean([abs(v["estimated"] - v["true"]) for v in recovery.values()])
        agree = sum(f["correct"] for f in flows)
        return [
            ["1 Offer and shoppers", "Trips / shoppers / bundle occasions",
             f"{data['trips']:,} / {data['shoppers']:,} / {data['bundle_events']:,}"],
            ["2 Baseline", "R² on control trips, spend / units",
             f"{s['baseline']['spend']['r2']:.3f} / {s['baseline']['units']['r2']:.3f}"],
            ["2 Baseline", "MAE on control trips, spend / units",
             f"{money(s['baseline']['spend']['mae'])} / {s['baseline']['units']['mae']:.2f} units"],
            ["3 Offer decomposition", "Exposed trips by type: multi-tier / spend / units",
             " / ".join(f"{data['offer_mix'][k]:,}" for k in ("multi_tier", "spend", "units"))],
            ["4 Response model", "Hurdle holdout AUC / Brier", f"{hurdle['auc']:.3f} / {hurdle['brier']:.3f}"],
            ["4 Response model", "Bunching calibration error", f"{hurdle['bce']:.2%}"],
            ["4 Response model", "Nested logit holdout NLL", f"{self.nested_log['holdout_nll']:.4f}"],
            ["4 Response model", "Nested logit mean absolute parameter error", f"{error:.3f}"],
            ["5 Incrementality", "Extra spend per trip, model / truth",
             f"{money(overall['incremental_model'])} / {money(overall['incremental_true'])}"],
            ["5 Incrementality", "Net margin per trip, model / truth",
             f"{money(overall['delta_gm_model'])} / {money(overall['delta_gm_true'])}"],
            ["5 Incrementality", "Organic subsidy rate, indicator / probabilistic / truth",
             f"{overall['osr_model']:.1%} / {overall['osr_probabilistic']:.1%} / {overall['osr_true']:.1%}"],
            ["5 Incrementality", "Bundle cannibalization ratio, model / truth",
             f"{bundle['model']['bcr']:.3f} / {bundle['true']['bcr']:.3f}"],
            ["6 Decision", "Examples whose margin sign matches truth", f"{agree} of {len(flows)}"]]


def build_flows(cfg: dict) -> dict:
    seed_everything(cfg["seed"])
    builder = FlowBuilder(Service(cfg))
    flows = [builder.build(example) for example in builder.examples()]
    result = {"stages": STAGES, "overall": builder.stage_metrics(flows), "flows": flows}
    write_json(out_dir(cfg, "metrics") / "flow_examples.json", result)
    log = get_logger("flow", cfg=cfg)
    for f in flows:
        log.info("%s %s model %.3f truth %.3f", f["slug"], f["verdict"], f["result"]["expected"], f["result"]["true"])
    return result


if __name__ == "__main__":
    build_flows(load_config())
