"""Architecture, stage-by-stage, metric and model-comparison sections of the README.

Prose and diagrams live here; every number is read from outputs/metrics so it cannot drift from the run.
``scripts/build_docs.py`` splices the results between the README markers.
"""
from __future__ import annotations

from src.utils import load_config, out_dir, read_json


def load(cfg, name):
    return read_json(out_dir(cfg, "metrics") / name)


def usd(value: float, digits: int = 2) -> str:
    return f"{'-' if value < 0 else ''}\\${abs(value):,.{digits}f}"


def rows(header: list[str], body: list[list]) -> list[str]:
    line = lambda r: "| " + " | ".join(str(c) for c in r) + " |"
    return [line(header), "|" + "---|" * len(header), *map(line, body)]


def mermaid(text: str) -> list[str]:
    return ["```mermaid", *text.strip("\n").split("\n"), "```"]


def used(table):
    return next(r for r in table if "(used)" in r["model"])


def named(table, start):
    return next(r for r in table if r["model"].startswith(start))


# ====================================================================== architecture
def architecture(cfg) -> str:
    out = ["## Architecture", "",
           "The project is a batch training pipeline that writes artifacts, plus a thin serving layer that reads them. "
           "No model logic lives in the API or the app.", "",
           "### System context", ""]
    out += mermaid("""
flowchart LR
  analyst([Pricing analyst]) --> ui[Streamlit workbench<br/>port 8502]
  client([Other systems]) --> api[Flask REST API<br/>port 5001, Swagger]
  ui --> svc[Service<br/>src/serving.py]
  api --> svc
  svc --> art[(Artifacts<br/>outputs/models, outputs/data)]
  pipe[Training pipeline<br/>scripts/run_e2e.sh] --> art
  pipe --> rep[(Reports<br/>metrics, plots, screenshots, docs)]
  cfgf[config/config.yaml] --> pipe
  cfgf --> svc
""")
    out += ["", "### Layers", "",
            "Each layer only calls the one below it, so a change to the economics or the features reaches training, "
            "the API and the app at the same time.", ""]
    out += mermaid("""
flowchart TB
  subgraph interface [Interface layer]
    direction TB
    UI[ui/streamlit_app.py]
    API[api/app.py]
  end
  subgraph service [Service layer]
    direction TB
    SV[serving.py]
    FL[flow.py]
  end
  subgraph model [Model layer]
    direction TB
    BE[baseline_estimator.py]
    HB[hurdle_bunching_net.py]
    NL[nested_logit_bundle.py]
    OP[offer_optimizer.py]
  end
  subgraph base [Data and feature layer]
    direction TB
    SG[synthetic_generator.py]
    OD[offer_decomposer.py]
    UT[utils: config, device, logger]
  end
  interface --> service
  service --> model
  model --> base
""")
    out += [""] + rows(["Layer", "Responsibility", "Rule it follows"], [
        ["Interface", "Validate requests, draw screens", "No model arithmetic"],
        ["Service", "Load artifacts once, answer questions about offers", "Same code path for API, app and examples"],
        ["Model", "Fit and score", "Tensors in, tensors out; GPU when present"],
        ["Data and features", "Generate data, turn an offer into numbers", "One definition of every feature"]])
    out += ["", "### Training pipeline and artifacts", ""]
    out += mermaid("""
flowchart TD
  S1[1 synthetic_generator] -->|trips, shoppers| S2[2 baseline_estimator]
  S1 -->|trips| S3[3 hurdle_bunching_net]
  S2 -->|baselines, residuals| S3
  S1 -->|bundle events| S4[4 nested_logit_bundle]
  S3 -->|hurdle_bunching.pt| S5[5 evaluation and optimizer]
  S4 -->|nested_logit.pt| S5
  S5 -->|evaluation and optimizer JSON| S6[6 visualizer, flow, model_comparison]
  S6 -->|plots, flow and comparison JSON| S7[7 build_docs, screenshots, tests]
""")
    out += ["", "1. **Generate** shoppers, trips with randomized offers, receipts and bundle choice occasions.",
            "2. **Fit the baseline** on control trips and score every trip.",
            "3. **Fit the hurdle network** on exposed trips before the holdout start day.",
            "4. **Fit the nested logit** on the first 80% of bundle occasions.",
            "5. **Evaluate** on the holdout against the synthetic truth, and search for the best offers.",
            "6. **Explain**: plots, six worked examples, and each model against simpler alternatives.",
            "7. **Publish**: fill the documents, capture screenshots from the running app, run the tests.",
            "", "### A request, step by step", ""]
    out += mermaid("""
sequenceDiagram
  participant C as Client or app
  participant A as API
  participant S as Service
  participant M as Hurdle net
  participant E as Economics
  C->>A: POST /api/v1/predict-hurdle (offer, shopper)
  A->>A: validate body (400 on error)
  A->>S: predict_hurdle(offer, shopper)
  S->>S: pick shoppers and their baselines
  S->>E: evaluate_ladder(thresholds, rewards)
  E->>M: features with and without stretch anchor
  M-->>E: qualification logit, bunching parameters
  E-->>S: tier probabilities, extra spend, reward, margin
  S-->>A: result
  A-->>C: JSON
""")
    out += ["", "The app calls the same `Service` methods directly, without going through HTTP. Bundle requests take "
                "the same route to the nested logit, and optimize requests evaluate thousands of candidate ladders "
                "in batches."]
    return "\n".join(out)


# ====================================================================== stages
def stage(title, question, diagram, steps, io, measured, note) -> list[str]:
    out = ["", f"### {title}", "", f"**Question:** {question}", ""]
    out += mermaid(diagram)
    out += ["", "**Steps**", ""] + [f"{i}. {s}" for i, s in enumerate(steps, 1)]
    out += [""] + rows(["Input", "Output", "Code"], [io])
    if measured:
        out += ["", "**Measured in this run**", ""] + rows(["Metric", "Value"], measured)
    out += ["", note]
    return out


def stages(cfg) -> str:
    ev, base = load(cfg, "evaluation_summary.json"), load(cfg, "baseline_metrics.json")
    nl, log = load(cfg, "nested_logit_training.json"), load(cfg, "hurdle_training.json")
    h, o, b, data, g = ev["hurdle"], ev["overall"], ev["bundle"], cfg["data"], cfg["guardrails"]
    out = ["## The flow, stage by stage", "",
           "Stages 1 to 3 prepare facts and features, stage 4 predicts behaviour, stages 5 and 6 turn predictions "
           "into a decision. Spend and basket offers go through 4a; bundles go through 4b."]

    out += stage(
        "Stage 1: offers and shoppers", "Who was offered what, and what did they do?",
        """
flowchart LR
  A[Segments and<br/>category settings] --> B[Shoppers<br/>spend level, affinity, history]
  B --> C[Trips<br/>random offer or control]
  C --> D[Response rule<br/>stretch, then bunch or overshoot]
  D --> E[(trips)]
  B --> F[Bundle occasions<br/>prices, choice]
  F --> G[(bundle events)]
""",
        ["Draw shoppers in four segments, each with a latent spend level that models never see.",
         "Give models only eight noisy pre-period trips of history.",
         f"Assign each trip a control flag ({data['control_share']:.0%}) or a random multi-tier, spend or unit offer.",
         "Draw what the shopper would have done without the offer, then decide whether they stretch to a tier.",
         "A stretching shopper either stops just above the threshold or overshoots.",
         "Draw bundle choices from a nested logit with known parameters."],
        ["`config/config.yaml`", "Parquet tables and bundle catalog", "`src/data/synthetic_generator.py`"],
        [["Shoppers / SKUs", f"{data['n_shoppers']:,} / {data['n_skus']:,}"],
         ["Trips / bundle occasions", f"{data['n_trips']:,} / {data['n_bundle_events']:,}"],
         ["Days, holdout starts at", f"{data['n_days']}, {data['holdout_start_day']}"]],
        "The stored no-offer outcome is used only to check estimates, never to fit them.")

    out += stage(
        "Stage 2: baseline", "What would this shopper buy with no offer?",
        """
flowchart LR
  A[Control trips only] --> B[Features<br/>history, segment, day]
  B --> C[5-fold XGBoost]
  C --> D[Out-of-fold predictions<br/>for control trips]
  B --> E[Final XGBoost]
  E --> F[Scores for exposed trips]
  D --> G[Residual ratios<br/>no-offer spread]
  F --> H[(baseline_scores)]
  D --> H
""",
        ["Keep only control trips, so no offer effect can leak into the baseline.",
         "Fit one model for basket spend and one for category units.",
         "Score control trips out of fold and exposed trips with the final model.",
         "Keep the spread of actual over predicted spend. It gives the chance of clearing a threshold with no offer.",
         "For units, use a Poisson distribution around the predicted count."],
        ["Trips, shoppers", "Baseline per trip, residuals", "`src/models/baseline_estimator.py`"],
        [["R², spend / units", f"{base['spend']['r2']:.3f} / {base['units']['r2']:.3f}"],
         ["MAE, spend / units", f"{usd(base['spend']['mae'])} / {base['units']['mae']:.2f} units"],
         ["Control trips used", f"{base['spend']['train_rows']:,}"]],
        "A single trip is noisy, so later stages treat a threshold as cleared with some probability, not yes or no.")

    out += stage(
        "Stage 3: offer decomposition", "How hard is this offer for this shopper, and how rich?",
        """
flowchart LR
  A[Offer terms] --> C[Schema check]
  B[Baseline] --> D[Threshold distance]
  C --> D
  D --> E[Marginal discount rate]
  C --> F[Friction score]
  C --> G[Bundle price advantage]
  D --> H[Feature vector]
  E --> H
  F --> H
""",
        ["Validate the offer: tiers must rise, prices must be positive.",
         "Threshold distance: how much more than the baseline the tier needs.",
         "Marginal rate: reward divided by that extra amount.",
         "Friction: several categories, exact items and unit count make an offer harder.",
         "For bundles: list saving scaled by how often the items are bought together."],
        ["Offer, baseline", "Features shared by training, API, app and optimizer",
         "`src/features/offer_decomposer.py`"],
        None,
        "An offer a shopper already clears has distance zero and a huge marginal rate: they are paid for nothing new.")

    out += stage(
        "Stage 4a: hurdle and bunching (spend and basket)", "Will the shopper reach the tier, and how far past it?",
        """
flowchart LR
  X[Features] --> Q[Monotone network<br/>plus shopper effect]
  P0[No-offer chance<br/>from residuals] --> C[Combine]
  Q --> C
  C --> P[Chance of qualifying]
  X --> M[Mixture network]
  M --> S[Spike just above threshold]
  M --> T[Gamma tail]
  P --> R[Tier probabilities<br/>and excess]
  S --> R
  T --> R
""",
        ["Part one is a network whose output can only rise with a richer reward and only fall with a longer "
         "stretch or more friction.",
         "A shopper-level effect is added and shrunk strongly towards the segment, as each shopper has few trips.",
         "For spend offers the no-offer chance is a floor: an offer cannot make a shopper less likely to clear.",
         "Part two predicts the amount above the threshold as a narrow spike plus a long tail.",
         "Both parts are trained together on exposed trips before the holdout."],
        ["Features, outcomes", "Probability and excess per tier", "`src/models/hurdle_bunching_net.py`"],
        [["Qualification AUC / Brier", f"{h['auc']:.3f} / {h['brier']:.3f}"],
         ["Bunching calibration error", f"{h['bce']:.2%}"],
         ["Share just above threshold, predicted / observed",
          f"{h['window_share_predicted']:.1%} / {h['window_share_observed']:.1%}"],
         ["Training rows", f"{log['train_rows']:,}"]],
        "![Threshold bunching](outputs/plots/threshold_bunching_histogram.png)")

    rec = b["parameter_recovery"]
    error = sum(abs(v["true"] - v["estimated"]) for v in rec.values()) / len(rec)
    out += stage(
        "Stage 4b: nested logit (bundles)", "Buy nothing, buy items separately, or take the bundle?",
        """
flowchart TD
  R[Shopper at the shelf] --> N[No purchase]
  R --> A[Nest A: separate items]
  R --> B[Nest B: bundles]
  A --> A1[item 1]
  A --> A2[item 2]
  A --> A3[item 3]
  A --> A4[all three]
  B --> B1[duo]
  B --> B2[trio]
""",
        ["Give each option a utility from item taste, price, a combination bonus and a penalty for unwanted items.",
         "Group the options into nests, because two bundles are closer substitutes than a bundle and nothing.",
         "Fit by maximum likelihood: AdamW first, then L-BFGS.",
         "Score each occasion twice, with and without the bundle on the shelf."],
        ["Bundle occasions", "Seven choice probabilities", "`src/models/nested_logit_bundle.py`"],
        [["Holdout negative log likelihood", f"{nl['holdout_nll']:.4f}"],
         ["Nest parameters, fitted (truth)",
          f"{rec['lambda_a']['estimated']:.3f} / {rec['lambda_b']['estimated']:.3f} "
          f"({rec['lambda_a']['true']} / {rec['lambda_b']['true']})"],
         ["Mean absolute parameter error", f"{error:.3f}"],
         ["Bundle share, predicted / observed",
          f"{b['bundle_share_predicted']:.1%} / {b['bundle_share_observed']:.1%}"]],
        "![Substitution](outputs/plots/nested_logit_substitution.png)")

    out += stage(
        "Stage 5: incrementality and guardrails", "How much margin did the offer cause?",
        """
flowchart LR
  P[With-offer probabilities] --> Q[Shoppers moved by the offer]
  O[No-offer probabilities] --> Q
  Q --> L[Extra spend]
  L --> M[times gross margin]
  M --> G[Net margin]
  P --> W[Reward paid]
  W --> G
  W --> S[Organic subsidy rate]
  O --> S
""",
        ["Turn tier probabilities into the chance that each tier is the highest one reached; only that reward is paid.",
         "Extra spend counts shoppers the offer moves, less what those same shoppers would have spent anyway.",
         "Net margin is extra spend times margin share, minus reward.",
         "Organic subsidy rate is the share of reward paid to shoppers whose baseline already cleared the tier.",
         "For bundles, margin and separate-item units are compared with and without the bundle."],
        ["Predictions, costs", "Net margin, subsidy rate, cannibalization",
         "`src/models/offer_optimizer.py`, `src/evaluation/metrics.py`"],
        [["Extra spend per trip, model / truth", f"{usd(o['incremental_model'])} / {usd(o['incremental_true'])}"],
         ["Net margin per trip, model / truth", f"{usd(o['delta_gm_model'])} / {usd(o['delta_gm_true'])}"],
         ["Subsidy rate, indicator / probabilistic / truth",
          f"{o['osr_model']:.1%} / {o['osr_probabilistic']:.1%} / {o['osr_true']:.1%}"],
         ["Cannibalization ratio, model / truth", f"{b['model']['bcr']:.3f} / {b['true']['bcr']:.3f}"]],
        "Extra spend of movers cannot be observed directly. This is the weakest step, and the table shows its error.")

    out += stage(
        "Stage 6: decision and optimizer", "Launch, reject, or redesign?",
        """
flowchart LR
  A[Candidate thresholds and rewards] --> B[Score in GPU batches]
  B --> C{Subsidy and redemption<br/>within limits?}
  C -- no --> X[Discard]
  C -- yes --> D[Highest net margin]
  D --> E[Fine search around it]
  E --> F{Margin above zero?}
  F -- yes --> L[Launch, then test]
  F -- no --> R[Do not promote]
""",
        [f"Build a grid of thresholds in {cfg['optimizer']['threshold_range']} and reward rates from "
         f"{g['min_reward_rate']:.0%} to {g['max_reward_rate']:.0%}.",
         "Score every candidate on a sample of the target shoppers.",
         f"Drop candidates with subsidy rate above {g['tau_osr']:.0%} or redemption below {g['min_redemption']:.0%}.",
         "Refine around the best spend ladder with a finer grid.",
         "For a given offer: launch if margin is positive and the guardrails pass; bundles also need a "
         "cannibalization ratio below 0.65."],
        ["Economics, guardrails", "Verdict or best ladder", "`src/models/offer_optimizer.py`, `src/flow.py`"],
        None,
        "![Frontier](outputs/plots/margin_vs_osr_frontier.png)")
    return "\n".join(out)


# ====================================================================== metrics
def metrics(cfg) -> str:
    ev, base = load(cfg, "evaluation_summary.json"), load(cfg, "baseline_metrics.json")
    nl = load(cfg, "nested_logit_training.json")
    h, o, b, g = ev["hurdle"], ev["overall"], ev["bundle"], cfg["guardrails"]
    ratio = o["incremental_model"] / o["incremental_true"] - 1
    body = [
        ["2", "R² of baseline spend", f"{base['spend']['r2']:.3f}", "Share of variation explained", "Higher"],
        ["2", "MAE of baseline spend", usd(base["spend"]["mae"]), "Typical miss on one trip", "Lower"],
        ["4a", "AUC", f"{h['auc']:.3f}", "Ranks qualifiers above non-qualifiers", "Higher, 1 is perfect"],
        ["4a", "Brier score", f"{h['brier']:.3f}", "Squared error of the probability", "Lower"],
        ["4a", "Bunching calibration error", f"{h['bce']:.2%}", "Gap in the share landing just above the line",
         "Lower"],
        ["4b", "Negative log likelihood", f"{nl['holdout_nll']:.4f}", "Fit of choice probabilities", "Lower"],
        ["5", "Extra spend per trip", f"{usd(o['incremental_model'])} (truth {usd(o['incremental_true'])})",
         "Spend the offer caused", "Close to truth"],
        ["5", "Net margin per trip", f"{usd(o['delta_gm_model'])} (truth {usd(o['delta_gm_true'])})",
         "Margin after reward", "Above zero"],
        ["5", "Organic subsidy rate", f"{o['osr_model']:.1%} (truth {o['osr_true']:.1%})",
         "Reward money paid for nothing new", f"Below {g['tau_osr']:.0%}"],
        ["5", "Cannibalization ratio", f"{b['model']['bcr']:.3f} (truth {b['true']['bcr']:.3f})",
         "Separate units lost per bundle unit", "Below 0.65"]]
    out = ["## Metrics explained", "", "All on the holdout. Group-level detail is under [Results](#results).", ""]
    out += rows(["Stage", "Metric", "This run", "What it measures", "Good is"], body)
    out += ["", "**How to read this run**", "",
            f"- **Prediction is good.** An AUC of {h['auc']:.3f} means the model orders shoppers well.",
            f"- **The offers as run lose money.** Net margin is {usd(o['delta_gm_model'])} per exposed trip and "
            f"{o['osr_model']:.0%} of reward money is subsidy, above the {g['tau_osr']:.0%} limit.",
            f"- **The model is optimistic.** Extra spend is {ratio:.0%} above the truth, so margins look better than "
            "they are.",
            f"- **Bundles are well measured.** The cannibalization ratio is within "
            f"{abs(b['model']['bcr'] - b['true']['bcr']):.3f} of the truth."]
    return "\n".join(out)


# ====================================================================== comparison
def comparison(cfg) -> str:
    c = load(cfg, "model_comparison.json")
    out = ["## Model comparison", "",
           "Each modelled stage is compared with simpler alternatives on holdout data "
           "(`python -m src.model_comparison`). **Bold** marks what the project uses."]
    out += mermaid("""
flowchart LR
  B[2 Baseline<br/>3 models] --> Q[4 Qualification<br/>5 models]
  Q --> E[4 Excess amount<br/>3 models]
  E --> C[4 Bundle choice<br/>3 models and truth]
  C --> I[5 Extra spend<br/>4 estimators]
  I --> D[6 Decision<br/>5 rules]
""")
    name = lambda r: f"**{r['model'].replace(' (used)', '')}**" if "(used)" in r["model"] else r["model"]

    def block(title, what, header, body, finding):
        return ["", f"### {title}", "", what, "", *rows(header, body), "", finding]

    t = c["baseline"]
    x, mean = used(t), named(t, "Shopper historical")
    out += block("Stage 2: baseline spend",
                 "Alternatives: the segment average, and each shopper's own historical average.",
                 ["Model", "MAE", "RMSE", "R²", "Bias"],
                 [[name(r), usd(r["mae"]), usd(r["rmse"]), f"{r['r2']:.3f}", usd(r["bias"])] for r in t],
                 f"XGBoost barely improves the error over a shopper's own average ({usd(x['mae'])} against "
                 f"{usd(mean['mae'])}). Its real gain is bias ({usd(x['bias'])} against {usd(mean['bias'])}), which "
                 "matters because extra spend is measured against this number. One caveat: XGBoost is scored out of "
                 "fold over all days, while the two averages use only days before the holdout.")

    t = c["qualification"]
    x, tree, plain = used(t), named(t, "XGBoost"), named(t, "Hurdle net, pure")
    out += block("Stage 4: tier qualification",
                 "*Reward violations* is the share of rows where doubling the reward **lowers** the predicted "
                 "probability. An optimizer that searches over rewards needs this to be zero.",
                 ["Model", "AUC", "Brier", "Log loss", "Calibration error", "Reward violations"],
                 [[name(r), f"{r['auc']:.3f}", f"{r['brier']:.3f}", f"{r['log_loss']:.3f}",
                   f"{r['calibration_error']:.1%}", f"{r['reward_violations']:.1%}"] for r in t],
                 f"**The model used is not the most accurate.** The XGBoost classifier has a Brier score of "
                 f"{tree['brier']:.3f} against {x['brier']:.3f}, and is far better calibrated "
                 f"({tree['calibration_error']:.1%} against {x['calibration_error']:.1%}). It is not used because in "
                 f"{tree['reward_violations']:.0%} of rows a richer reward lowers its prediction. The no-offer floor "
                 f"added to the network improves the Brier score from {plain['brier']:.3f} to {x['brier']:.3f}. "
                 "Monotone boosted trees are the obvious next candidate and have not been tried.")

    t = c["bunching"]
    x = used(t)
    out += block("Stage 4: amount above a spend threshold",
                 "*Excess MAE* is the error in dollars above the threshold. *Just above* is the share of trips in the "
                 "5% window over it.",
                 ["Model", "Excess MAE", "Just above, predicted", "Observed"],
                 [[name(r), usd(r["excess_mae"]), f"{r['window_predicted']:.1%}", f"{r['window_observed']:.1%}"]
                  for r in t],
                 f"The mixture is best on the amount ({usd(x['excess_mae'])}). A segment average matches the overall "
                 "share just above the line more closely, but cannot say how it changes with the offer.")

    t = c["choice"]
    x, mnl, truth = used(t), named(t, "Multinomial"), named(t, "Synthetic")
    out += block("Stage 4: bundle choice",
                 "A plain multinomial logit treats every option as equally substitutable. The synthetic truth row is "
                 "the best score any model could reach.",
                 ["Model", "Neg. log likelihood", "Bundle share", "Observed", "Cannibalization", "Margin per shopper"],
                 [[name(r), f"{r['nll']:.4f}", f"{r['bundle_share_predicted']:.1%}",
                   f"{r['bundle_share_observed']:.1%}", "-" if r["bcr"] is None else f"{r['bcr']:.3f}",
                   "-" if r["delta_gm"] is None else usd(r["delta_gm"], 4)] for r in t],
                 f"The nested logit improves on the plain logit ({x['nll']:.4f} against {mnl['nll']:.4f}) and is "
                 f"within {x['nll'] - truth['nll']:.4f} of the true model.")

    t = c["incrementality"]
    out += block("Stage 5: extra spend caused by the offer",
                 "Spend-threshold offers only, so the truth here differs from the all-offer figure above.",
                 ["Estimator", "Estimate", "Truth", "Error"],
                 [[name(r), usd(r["estimate"]), usd(r["truth"]), usd(r["error"])] for r in t],
                 f"**The estimator used is not the closest in total.** Exposed spend minus baseline misses by "
                 f"{usd(abs(named(t, 'Exposed')['error']))}, the mover-based estimate by {usd(abs(used(t)['error']))}. "
                 "The mover-based method is used because it can score an offer that has never run; the simpler one "
                 "needs observed spend under that offer. Crediting everything redeemers spend above baseline "
                 "overstates the effect, because it counts people who would have spent it anyway.")

    t = c["decision"]
    x, everything, uptake = used(t), named(t, "Launch everything"), named(t, "Launch if uptake")
    best = named(t, "Perfect")
    out += block("Stage 6: decision rules",
                 f"{x['cases']} offer and segment pairs, each scored with its true margin.",
                 ["Rule", "Launched", "Right calls", "Launches that gain", "True margin captured"],
                 [[name(r).replace(">=", "≥"), r["launched"], f"{r['accuracy']:.0%}", f"{r['precision']:.0%}",
                   usd(r["true_margin"])] for r in t],
                 f"Judging by redemption rate is harmful: it captures {usd(uptake['true_margin'])}, against "
                 f"{usd(everything['true_margin'])} for launching everything. The rule used captures "
                 f"{usd(x['true_margin'])} of a possible {usd(best['true_margin'])}.")

    out += ["", "### Summary", ""]
    out += rows(["Stage", "Used", "Best on accuracy", "Verdict on the choice"], [
        ["Baseline", "XGBoost", "XGBoost, narrowly", "Keep"],
        ["Qualification", "Monotone network with floor", "XGBoost classifier", "Kept for monotonicity; gap open"],
        ["Excess amount", "Mixture", "Mixture on amount", "Keep"],
        ["Bundle choice", "Nested logit", "Nested logit", "Keep"],
        ["Extra spend", "Mover-based", "Exposed minus baseline", "Needs improvement"],
        ["Decision", "Margin and guardrails", "Margin alone, slightly, on right calls",
         "Keep: more launches gain, more margin"]])
    return "\n".join(out)


# ====================================================================== worked examples
def walk(flow: dict) -> list[str]:
    """One example told in six numbered sentences."""
    def get(stage_number, contains):
        value = next(v for k, v in flow["stages"][stage_number - 1]["metrics"] if contains in k)
        return value.replace("$", "\\$")

    result = flow["result"]
    verdict = f"{flow['verdict']}: {get(6, 'Reason')}. The true margin is {usd(result['true'], 3)}, so the call is " \
              f"{'right' if flow['correct'] else '**wrong**'}."
    if flow["slug"].startswith("bundle"):
        steps = [f"**Offer:** {get(1, 'Offer')}, shown to {get(1, 'Segment')}.",
                 f"**Without the bundle:** {get(2, 'Buy a la carte')} buy something and {get(2, 'all three')} buy all "
                 "three separately.",
                 f"**The deal:** saves {get(3, 'List savings')} against buying separately.",
                 f"**Response:** duo / trio chosen by {get(4, 'P(bundle)')}.",
                 f"**Economics:** {get(5, 'Units sold')} bundle units per shopper, {get(5, 'Change in')} separate "
                 f"units, ratio {get(5, 'Cannibalization')}, net margin {get(5, 'Net incremental')}.",
                 f"**Decision:** {verdict}"]
    else:
        steps = [f"**Offer:** {get(1, 'Offer')}, shown to {get(1, 'Segment')}.",
                 f"**Without the offer:** the average shopper would buy {get(2, 'Mean predicted')}.",
                 f"**The stretch:** tier 1 needs {get(3, 'Tier 1: threshold')} more on average; "
                 f"{get(3, 'Tier 1: already')} already qualify.",
                 f"**Response:** tier 1 qualification with / without the offer is {get(4, 'Tier 1: P(qualify)')}.",
                 f"**Economics:** margin on extra spend {get(5, 'Margin on extra')} minus reward "
                 f"{get(5, 'Expected reward')} gives {get(5, 'Net incremental')} per shopper.",
                 f"**Decision:** {verdict}"]
    return ["**What happens, step by step**", "", *[f"{i}. {s}" for i, s in enumerate(steps, 1)], ""]


if __name__ == "__main__":
    for build in (architecture, stages, metrics, comparison):
        print(build(load_config()))
