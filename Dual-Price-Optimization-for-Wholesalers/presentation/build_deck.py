"""Build the end-to-end slide deck from the artifacts in outputs/.

Run from the project root after run_e2e.sh:   python presentation/build_deck.py
Needs python-pptx, Pillow, lxml and pandas. Every metric is read from outputs/; narration is written here.
"""
import json
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import Image, ImageChops
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
HERE = ROOT / "presentation"
ASSETS = HERE / "assets"
DECK = HERE / "Dual-Price-Optimization_End-to-End.pptx"
ASSETS.mkdir(exist_ok=True)


def load(name):
    return json.loads((OUT / "metrics" / name).read_text(encoding="utf-8"))


POLICY, DEMAND, ECM = load("policy_report.json"), load("demand_metrics.json"), load("ecm_metrics.json")
FLOWS, CMP = load("flow_examples.json"), load("model_comparison.json")
BY_PAIR = pd.read_csv(OUT / "metrics" / "policy_by_pair.csv")
TOT, LIFT = POLICY["policies"], POLICY["lift"]

NAVY, INK, MUTED, BLUE, ORANGE, GREEN, SOFT, LINE, WHITE, AMBER = (
    "0B2A3C", "16232B", "586872", "2A78D6", "EB6834", "148A61", "EEF4FA", "C9D8E6", "FFFFFF", "9A5B00")


def rgb(value):
    return RGBColor.from_string(value)


def money(v, d=0):
    return f"{'−' if v < 0 else ''}${abs(v):,.{d}f}"


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


# ------------------------------------------------------------------ theme and primitives
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def set_theme():
    part = prs.slide_master.part.part_related_by(RT.THEME)
    theme = etree.fromstring(part.blob)
    colors = {"dk1": INK, "lt1": WHITE, "dk2": NAVY, "lt2": SOFT, "accent1": BLUE, "accent2": ORANGE,
              "accent3": GREEN, "accent4": "D99A00", "accent5": "6B4FBB", "accent6": "C62F35",
              "hlink": BLUE, "folHlink": NAVY}
    scheme = theme.find(".//" + qn("a:clrScheme"))
    for name, value in colors.items():
        node = scheme.find(qn(f"a:{name}"))
        for child in list(node):
            node.remove(child)
        etree.SubElement(node, qn("a:srgbClr"), val=value)
    for tag, face in (("a:majorFont", "Cambria"), ("a:minorFont", "Calibri")):
        theme.find(".//" + qn(tag)).find(qn("a:latin")).set("typeface", face)
    part._blob = etree.tostring(theme, xml_declaration=True, encoding="UTF-8", standalone=True)


def text(slide, x, y, w, h, content, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, italic=False, space=6):
    """Add a text box. `content` is a string or a list of paragraphs; (head, body) tuples bold the head."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = anchor
    for i, item in enumerate(content if isinstance(content, list) else [content]):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        runs = [(f"{item[0]}  ", True), (item[1], False)] if isinstance(item, tuple) else [(item, bold)]
        for value, strong in runs:
            run = para.add_run()
            run.text = value
            f = run.font
            f.size, f.bold, f.italic, f.color.rgb = Pt(size), strong, italic, rgb(color)
        if bullets:
            props = para._p.get_or_add_pPr()
            props.set("marL", "228600")
            props.set("indent", "-228600")
            etree.SubElement(props, qn("a:buChar"), char="•")
    return box


def rect(slide, x, y, w, h, fill=SOFT, line=None, shape=MSO_SHAPE.RECTANGLE):
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    item.shadow.inherit = False
    item.fill.solid()
    item.fill.fore_color.rgb = rgb(fill)
    if line:
        item.line.color.rgb = rgb(line)
    else:
        item.line.fill.background()
    return item


def new_slide(title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[5])          # "Title Only"
    holder = slide.shapes.title
    holder.left, holder.top, holder.width, holder.height = Inches(0.55), Inches(0.3), Inches(12.2), Inches(0.75)
    holder.text_frame.word_wrap = True
    holder.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    para = holder.text_frame.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    run = para.add_run()
    run.text = title
    run.font.size, run.font.bold, run.font.color.rgb = Pt(28), True, rgb(NAVY)
    if subtitle:
        text(slide, 0.55, 1.08, 12.2, 0.35, subtitle, size=14, color=MUTED)
    text(slide, 12.2, 7.05, 0.6, 0.25, str(len(prs.slides)), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    return slide


def table(slide, x, y, w, rows, widths=None, size=13, row_h=0.34, bold_rows=(), first_col_bold=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
    tbl = shape.table
    widths = widths or [1] * len(rows[0])
    for col, share in zip(tbl.columns, widths):
        col.width = int(Inches(w) * share / sum(widths))
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else (SOFT if r % 2 == 0 or r in bold_rows else WHITE))
            cell.text = str(value)
            f = cell.text_frame.paragraphs[0].runs[0].font if str(value) else cell.text_frame.paragraphs[0].font
            f.size = Pt(size)
            f.color.rgb = rgb(WHITE if r == 0 else INK)
            f.bold = r == 0 or r in bold_rows or (first_col_bold and c == 0)
    return shape


def chart(slide, x, y, w, h, categories, series, title, fmt="#,##0", colors=(BLUE, ORANGE, GREEN),
          point_colors=None, legend=False, kind=XL_CHART_TYPE.COLUMN_CLUSTERED):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    obj = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    obj.font.size, obj.font.color.rgb = Pt(12), rgb(INK)
    obj.has_title = True
    obj.chart_title.text_frame.text = title
    run = obj.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold = Pt(14), True
    obj.has_legend = legend
    if legend:
        obj.legend.position, obj.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    obj.value_axis.visible = False
    obj.value_axis.has_major_gridlines = False
    plot = obj.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(12)
    for i, s in enumerate(plot.series):
        s.invert_if_negative = False
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
    if point_colors:
        for i, color in enumerate(point_colors):
            point = plot.series[0].points[i]
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = rgb(color)
    return obj


def picture(slide, path, x, y, w, h, alt):
    """Place an image inside the box, keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                   Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def crop(source, name, box):
    """Crop a region (left, top, right, bottom in pixels) of a screenshot into assets/."""
    image = Image.open(OUT / "screenshots" / source)
    left, top, right, bottom = box
    path = ASSETS / f"{name}.png"
    image.crop((left, top, min(right, image.width), min(bottom, image.height))).save(path)
    return path


def trimmed(path, pad=12):
    """Cut the white margin around a crop so that equations display large."""
    image = Image.open(path).convert("RGB")
    box = ImageChops.difference(image, Image.new("RGB", image.size, image.getpixel((0, 0)))).getbbox()
    if box:
        image.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, image.width),
                    min(box[3] + pad, image.height))).save(path)
    return path


def equation(name, top, bottom):
    return trimmed(crop("tab5_math_and_telemetry.png", name, (80, top, 1520, bottom)))


def takeaway(slide, message, y=6.45, color=NAVY):
    rect(slide, 0.55, y, 12.2, 0.55, fill=SOFT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(slide, 0.75, y, 11.8, 0.55, message, size=14, color=color, bold=True, anchor=MSO_ANCHOR.MIDDLE)


def cards(slide, items, x, y, w, h, gap=0.25, value_size=34):
    """Row of stat cards: (value, label, note)."""
    each = (w - gap * (len(items) - 1)) / len(items)
    for i, (value, label, note) in enumerate(items):
        left = x + i * (each + gap)
        rect(slide, left, y, each, h, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(slide, left + 0.15, y + 0.18, each - 0.3, 0.6, value, size=value_size, color=BLUE, bold=True,
             align=PP_ALIGN.CENTER)
        text(slide, left + 0.15, y + 0.85, each - 0.3, 0.3, label, size=14, bold=True, align=PP_ALIGN.CENTER)
        text(slide, left + 0.15, y + 1.18, each - 0.3, h - 1.25, note, size=12, color=MUTED, align=PP_ALIGN.CENTER)


SECTIONS = []


def divider(number, title, summary):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(NAVY)
    holder = slide.shapes.title
    holder.left, holder.top, holder.width, holder.height = Inches(0.9), Inches(2.9), Inches(11.5), Inches(1.0)
    para = holder.text_frame.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    run = para.add_run()
    run.text = title
    run.font.size, run.font.bold, run.font.color.rgb = Pt(40), True, rgb(WHITE)
    text(slide, 0.9, 2.2, 3, 0.5, number, size=22, color="8FC0F5", bold=True)
    text(slide, 0.9, 4.1, 11, 0.8, summary, size=18, color="D5E6F7")
    SECTIONS.append((number, title, summary, slide))


# ------------------------------------------------------------------ assets
set_theme()
EQ = {  # crops of the rendered equations on the Math tab
    "lower": equation("eq_lower", 380, 455),
    "margin": equation("eq_margin", 490, 575),
    "upper": equation("eq_upper", 610, 710),
    "constraints": equation("eq_constraints", 700, 1055),
    "ecm": equation("eq_ecm", 1100, 1158),
    "demand": equation("eq_demand", 1195, 1258),
}
PLOTS, FEATS = OUT / "plots", OUT / "feature_visualizations"
n_pairs = BY_PAIR[BY_PAIR.policy == "stackelberg"].shape[0]

# ------------------------------------------------------------------ 1. title and contents
cover = prs.slides.add_slide(prs.slide_layouts[0])
cover.background.fill.solid()
cover.background.fill.fore_color.rgb = rgb(NAVY)
title_box, sub_box = cover.shapes.title, cover.placeholders[1]
for holder, value, size, color, top, height in (
        (title_box, "Dual Price Optimization for Wholesalers", 44, WHITE, 2.0, 1.6),
        (sub_box, "End-to-end Stackelberg pricing: flow, models, metrics and scenarios", 22, "D5E6F7", 3.9, 0.9)):
    holder.left, holder.top, holder.width, holder.height = Inches(0.9), Inches(top), Inches(11.5), Inches(height)
    holder.text_frame.word_wrap = True
    holder.text = value
    p = holder.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.runs[0].font.size, p.runs[0].font.color.rgb = Pt(size), rgb(color)
text(cover, 0.9, 6.4, 11, 0.4, f"All results come from synthetic data · run on {POLICY['gpu'].get('device_name', 'CPU')}",
     size=14, color="8FC0F5")

contents = new_slide("Table of contents")

# ------------------------------------------------------------------ summary and problem
s = new_slide("Executive summary", "Weekly totals over all SKU-account pairs, scored on the ground-truth simulator")
cards(s, [(f"+{LIFT['stackelberg_vs_historical_pct']:.1f}%", "vs status quo",
           f"{money(TOT['historical']['wholesaler_profit'])} to {money(TOT['stackelberg']['wholesaler_profit'])}"),
          (f"+{LIFT['stackelberg_vs_naive_pct']:.1f}%", "vs naive pricing", "Naive assumes full pass-through"),
          (f"{LIFT['share_of_oracle_pct']:.1f}%", "of oracle profit", "Oracle = same solver with true demand"),
          (f"{TOT['stackelberg']['trade_spend_roi']:.2f}", "trade spend ROI",
           f"Status quo: {TOT['historical']['trade_spend_roi']:.2f}")], 0.55, 1.6, 12.2, 1.95)
text(s, 0.55, 3.9, 12.2, 2.4, [
    ("What it does.", "Chooses wholesale price, off-invoice and scan-back allowance per SKU-account, anticipating the "
                      "shelf price the retailer will set."),
    ("What it costs others.", f"Retailer profit changes {LIFT['stackelberg_retailer_profit_vs_historical_pct']:+.1f}% "
                              f"against status quo; volume {LIFT['stackelberg_volume_vs_historical_pct']:+.1f}%."),
    ("How reliable per pair.", f"The predicted shelf price matches the true best response on "
                               f"{pct(CMP['shelf_price']['Best response (learned demand)']['exact_match'])} of pairs."),
    ("Recommendation.", "Treat as a validated method, not a proven gain: pilot on real data, and add a safety margin "
                        "below the promo ceiling before acting pair by pair.")], size=16, space=12)
takeaway(s, "The gain is measured on a simulator built from the same economic logic the solver uses")

s = new_slide("The business problem", "Two prices, two decision makers, one of whom moves first")
for i, (head, body, color) in enumerate((
        ("Wholesaler (leader)", "Sets invoice price p_w and allowances a_off, a_scan. Earns margin on units sold "
         "to the retailer, net of allowances.", BLUE),
        ("Retailer (follower)", "Sees those terms, then picks the shelf price that maximises its own profit while "
         "staying near its margin target.", ORANGE),
        ("Consumer", "Buys more when the shelf price falls, with an extra lift when the price is promoted.", GREEN))):
    x = 0.55 + i * 4.2
    rect(s, x, 1.65, 3.8, 1.9, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + 0.2, 1.8, 3.4, 0.4, head, size=18, bold=True, color=color)
    text(s, x + 0.2, 2.3, 3.4, 1.2, body, size=14)
    if i < 2:
        rect(s, x + 3.85, 2.45, 0.3, 0.3, fill=MUTED, shape=MSO_SHAPE.RIGHT_ARROW)
table(s, 0.55, 3.95, 12.2, [["Trade instrument", "Paid when", "Main risk", "What it rewards"],
                            ["Off-invoice allowance", "On every unit shipped",
                             "Retailer keeps it; forward-buying and diverting", "Buying"],
                            ["Scan-back allowance", "Per unit scanned at or below the promo ceiling",
                             "Cliff: worth nothing just above the ceiling", "Selling through"]],
      widths=[2.4, 3.2, 4.0, 1.6], row_h=0.55, first_col_bold=True)
takeaway(s, "Pricing the wholesale side alone ignores what the retailer will do with it")

# ------------------------------------------------------------------ A. end-to-end flow
divider("01", "End-to-end flow", "Six stages from data to decision, and the components that run them")

STAGE_DOC = [
    ("Account and SKU data", "What happened?", "Weekly sell-in and POS", "synthetic_generator.py",
     "panel.csv, pairs.csv"),
    ("Demand model", "How do shoppers react to price?", "Shelf price, promo, season", "demand_model.py",
     "η, δ, μ per pair"),
    ("Pass-through model", "How fast do cost moves reach the shelf?", "Price changes and lags", "passthrough_ecm.py",
     "τ+, τ−, θ, β"),
    ("Retailer best response", "What shelf price will they set?", "Candidate terms, demand", "stackelberg_solver.py",
     "p_r* per candidate"),
    ("Wholesaler optimisation", "Which terms earn most?", "p_r*, costs, constraints", "stackelberg_solver.py",
     "p_w, a_off, a_scan"),
    ("Decision and check", "Should we adopt them?", "Chosen terms, truth", "backtester.py, flow.py",
     "Lift, ROI, verdict")]

s = new_slide("The flow at a glance", "Stages 4 and 5 form the Stackelberg loop: every candidate is answered by "
                                      "the retailer before it is scored")
for i, (name, question, *_rest) in enumerate(STAGE_DOC):
    x = 0.55 + i * 2.06
    color = ORANGE if i in (3, 4) else BLUE
    rect(s, x, 2.2, 1.85, 2.7, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    dot = rect(s, x + 0.67, 1.85, 0.5, 0.5, fill=color, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.67, 1.85, 0.5, 0.5, str(i + 1), size=16, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.1, 2.55, 1.65, 0.9, name, size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 3.55, 1.65, 1.2, question, size=13, color=MUTED, align=PP_ALIGN.CENTER)
text(s, 0.55, 5.25, 12.2, 0.9, [
    "Stages 1-3 learn from history. Stages 4-5 search on the GPU. Stage 6 scores the result against the simulator's "
    "true demand, which the solver never sees."], size=15)
takeaway(s, "The pass-through model informs diagnostics; the solver computes the retailer response directly")

s = new_slide("Flow documentation", "What each stage needs, runs and produces")
table(s, 0.55, 1.65, 12.2, [["Stage", "Question", "Input", "Code", "Output"]]
      + [[f"{i}. {d[0]}", d[1], d[2], d[3], d[4]] for i, d in enumerate(STAGE_DOC, 1)],
      widths=[2.6, 3.0, 2.3, 2.3, 2.0], row_h=0.6, first_col_bold=True)
takeaway(s, "run_e2e.sh executes every stage, the tests and the screenshots in order")

s = new_slide("System architecture", "A batch pipeline writes artifacts; one serving layer reads them")
boxes = [(0.55, 1.7, "Training pipeline", "Generator, features, demand and pass-through models"),
         (4.75, 1.7, "Artifacts (outputs/)", "Model weights, parameter tables, metrics, plots"),
         (8.95, 1.7, "Backtester and flows", "Policy comparison and per-pair walk-throughs"),
         (4.75, 3.7, "Serving engine", "serving.py: predict, optimise, simulate, reaction curve"),
         (0.55, 3.7, "Flask REST API :5000", "Health, predict, optimise, simulate; Swagger at /apidocs"),
         (8.95, 3.7, "Streamlit workbench :8501", "Six tabs; calls the engine in-process")]
for x, y, head, body in boxes:
    rect(s, x, y, 3.8, 1.4, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + 0.2, y + 0.18, 3.4, 0.35, head, size=16, bold=True, color=NAVY)
    text(s, x + 0.2, y + 0.6, 3.4, 0.75, body, size=13)
for x, y, kind in ((4.4, 2.25, MSO_SHAPE.RIGHT_ARROW), (8.6, 2.25, MSO_SHAPE.RIGHT_ARROW),
                   (6.5, 3.25, MSO_SHAPE.DOWN_ARROW), (4.4, 4.25, MSO_SHAPE.LEFT_ARROW),
                   (8.6, 4.25, MSO_SHAPE.RIGHT_ARROW)):
    rect(s, x, y, 0.3, 0.3, fill=MUTED, shape=kind)
text(s, 0.55, 5.4, 12.2, 0.8, "The API has no authentication and binds to localhost. Add authentication and a "
                              "production server before exposing it.", size=14, color=AMBER)

# ------------------------------------------------------------------ B. stage by stage
divider("02", "Stage by stage", "Inputs, method, equations and the metrics each stage produces")
STAGE_ROWS = {i: [[m, v] for st_, m, v in FLOWS["overall"] if st_.startswith(f"{i} ")] for i in range(1, 7)}


def stage_slide(i, subtitle, bullets, formula=None, image=None, message=""):
    slide = new_slide(f"Stage {i}: {STAGE_DOC[i - 1][0]}", subtitle)
    text(slide, 0.55, 1.6, 5.4, 2.2, bullets, size=15, bullets=True, space=6)
    table(slide, 6.25, 1.6, 6.5, [["Stage metric", "Value"]] + STAGE_ROWS[i], widths=[3.6, 2.9], size=12,
          row_h=0.42)
    if formula:
        picture(slide, formula, 0.55, 4.85, 12.2, 1.25, f"Equation for stage {i}")
    if image:
        picture(slide, image, 0.55, 3.55, 5.5, 2.8, f"Chart for stage {i}")
    takeaway(slide, message)


def part_of(path, name, box):
    """Crop a fraction (left, top, right, bottom) of a plot."""
    image = Image.open(path)
    target = ASSETS / f"{name}.png"
    image.crop(tuple(int(f * (image.width if i % 2 == 0 else image.height)) for i, f in enumerate(box))).save(target)
    return target


stage_slide(1, "Synthetic B2B sell-in and retail POS with planted behaviour", [
    "40 SKUs in 4 categories, 12 accounts, 104 weeks",
    "3 channels: EDLP Mass, Hi-Lo Grocery, Convenience; 4 DMAs",
    "Shelf prices end in .49, .79 or .99 and move asymmetrically",
    "Off-invoice deals pull shipments forward; scan-backs do not",
    "Time split: weeks 1-88 train, 89-104 holdout"], image=part_of(FEATS / "shipment_vs_scan_diverting.png", "diverting_event", (0, 0.525, 1, 1)),
    message="Ground truth is planted, so every later stage can be checked against it")
stage_slide(2, "Hierarchical elasticity network, with XGBoost as a baseline", [
    "η = −softplus(·) is always negative; δ is always positive",
    "Global, channel, account, SKU and pair effects, finer ones shrunk",
    "A context network handles season and holiday and never sees price",
    "Trained on CUDA with AdamW and mixed precision"], formula=EQ["demand"],
    message="Monotone by construction: a higher price can never raise predicted demand")
stage_slide(3, "Asymmetric error-correction model per account-category", [
    "Separate pass-through for cost increases (τ+) and cuts (τ−)",
    "θ pulls the shelf price back to its long-run markup β",
    "Partial pooling across account and category",
    "Used for diagnostics and the predict API"], formula=EQ["ecm"],
    message="τ is recovered well; θ is estimated far more negative than planted and should not be relied on")
stage_slide(4, "The follower's problem, solved exactly on its price grid", [
    "About 50 allowed shelf prices per pair",
    "Margin-target penalty keeps the retailer near its usual margin",
    "Scan-back is earned only at or below the promo ceiling",
    "Solved for every candidate term at once on the GPU"], formula=EQ["lower"],
    message="The promo ceiling creates a cliff, so small demand errors can flip the predicted response")
stage_slide(5, "The leader's problem with three constraints", [
    "46 wholesale prices × 17 off-invoice × 17 scan-back = 13,294 tuples per pair",
    "Margin floor: infeasible tuples are masked",
    "DMA parity: every price window of width Δmax is searched",
    "Trade budget: bisection on a Lagrange multiplier"], formula=EQ["upper"],
    message="Parity is exact on the grid; the budget step is a heuristic, not a proof of global optimality")
stage_slide(6, "Score every policy with the true demand", [
    "Status quo: the last 13 weeks of actual terms",
    "Naive: assumes retailer passes everything through at its markup",
    "Stackelberg: optimises against the retailer's response",
    "Oracle: same solver with true demand, an upper reference"],
    image=part_of(PLOTS / "policy_comparison_waterfall.png", "waterfall_profit", (0, 0.08, 0.335, 1)),
    message="No policy is graded by its own model")

# ------------------------------------------------------------------ C. models
divider("03", "Models and comparisons", "Every model in the flow, and the alternatives it was measured against")

s = new_slide("Model inventory", "All models used or compared, by stage")
table(s, 0.55, 1.6, 12.2, [
    ["Stage", "Model", "Type", "Role"],
    ["2 Demand", "Historical mean", "Average units per pair", "Baseline"],
    ["2 Demand", "Per-pair regression", "Independent log-linear fit", "Baseline"],
    ["2 Demand", "XGBoost", "Monotone boosted trees (CUDA)", "Challenger"],
    ["2 Demand", "ElasticityNet", "Hierarchical PyTorch network", "Used by the solver"],
    ["3 Pass-through", "No change / pooled symmetric / pooled asymmetric", "Least squares", "Baselines"],
    ["3 Pass-through", "Per-channel asymmetric ECM", "Least squares", "Challenger"],
    ["3 Pass-through", "Hierarchical asymmetric ECM", "PyTorch", "Diagnostics and API"],
    ["4 Shelf price", "Naive markup / ECM forecast", "Rule / dynamic model", "Alternatives"],
    ["4 Shelf price", "Best response", "Exact grid argmax", "Used by the solver"],
    ["5-6 Terms", "Status quo / naive / Stackelberg / oracle", "Policies", "Compared on truth"]],
      widths=[2.0, 4.6, 3.2, 2.4], row_h=0.43)
takeaway(s, "Each comparison uses the holdout weeks or the ground-truth simulator")

d = CMP["demand"]
s = new_slide("Demand models compared", "16-week holdout; elasticity is checked against the planted value")
chart(s, 0.55, 1.55, 5.6, 3.0, list(d), [("WAPE", [v["wape"] for v in d.values()])], "Holdout WAPE (lower is better)",
      fmt="0.0%", point_colors=[MUTED, MUTED, ORANGE, BLUE])
chart(s, 6.95, 1.55, 5.8, 3.0, list(d)[1:], [("MAE", [v["eta_mae"] for v in list(d.values())[1:]])],
      "Elasticity error (lower is better)", fmt="0.00", point_colors=[MUTED, ORANGE, BLUE])
table(s, 0.55, 4.7, 12.2, [["Model", "WAPE", "RMSE (units)", "R²", "Elasticity MAE", "Elasticity correlation"]]
      + [[n, pct(v["wape"]), f"{v['rmse']:.1f}", f"{v['r2']:.3f}",
          f"{v['eta_mae']:.3f}" if "eta_mae" in v else "none",
          f"{v['eta_corr']:.3f}" if "eta_corr" in v else "none"] for n, v in d.items()],
      widths=[3, 1.3, 1.7, 1.2, 1.9, 2.2], size=12, row_h=0.33, bold_rows=(4,))
takeaway(s, "XGBoost forecasts almost as well as the network but learns price sensitivity far worse")

s = new_slide("Elasticity recovery by the hierarchical network", "Learned value against planted value per pair")
picture(s, FEATS / "price_elasticity_distribution.png", 0.55, 1.55, 12.2, 4.7,
        "Scatter of learned against true elasticity and distribution by channel")
takeaway(s, f"Correlation {DEMAND['elasticity_recovery']['eta_corr']:.2f}, mean absolute error "
            f"{DEMAND['elasticity_recovery']['eta_mae']:.2f}, every estimate negative")

p = CMP["passthrough"]
s = new_slide("Pass-through models compared", "Holdout weekly shelf price change; τ error against planted values")
chart(s, 0.55, 1.55, 12.2, 2.7, ["No change", "Pooled symmetric", "Pooled asymmetric", "Per-channel asym.",
                                 "Hierarchical asym."],
      [("Holdout R²", [max(v["r2"], 0) for v in p.values()])], "Holdout R² (higher is better)", fmt="0.00",
      point_colors=[MUTED, MUTED, MUTED, GREEN, BLUE])
table(s, 0.55, 4.45, 12.2, [["Model", "RMSE ($)", "R²", "τ+ error", "τ− error"]]
      + [[n, f"{v['rmse']:.3f}", f"{v['r2']:.3f}", f"{v['tau_up_mae']:.3f}" if "tau_up_mae" in v else "none",
          f"{v['tau_down_mae']:.3f}" if "tau_down_mae" in v else "none"] for n, v in p.items()],
      widths=[4, 2, 1.5, 1.8, 1.8], size=12, row_h=0.31, bold_rows=(4,))
takeaway(s, "The simple per-channel model beats the hierarchical one: the planted differences are by channel",
         color=AMBER)

s = new_slide("Rockets and feathers", "Increases reach the shelf faster than cuts, most in Hi-Lo Grocery")
picture(s, FEATS / "asymmetric_passthrough_by_channel.png", 0.55, 1.55, 8.3, 4.7,
        "Pass-through of increases and cuts by channel")
table(s, 9.1, 2.0, 3.65, [["Channel", "τ+", "τ−"]]
      + [[c.replace(" Grocery", "").replace(" Mass", ""), f"{v['tau_up']:.2f}", f"{v['tau_down']:.2f}"]
         for c, v in ECM["by_channel"].items()], widths=[2, 1, 1], row_h=0.45)
text(s, 9.1, 4.3, 3.65, 1.6, "A symmetric model misses this gap and overstates how much of a price cut reaches "
                             "the shopper.", size=14, color=MUTED)
takeaway(s, "A wholesale price cut in Hi-Lo Grocery reaches the shelf only about half")

sp = CMP["shelf_price"]
s = new_slide("Predicting the shelf price", "At the Stackelberg terms, against the retailer's true best response")
chart(s, 0.55, 1.55, 12.2, 3.1, list(sp),
      [("Exact price", [v["exact_match"] for v in sp.values()]),
       ("Promo trigger correct", [v["trigger_accuracy"] for v in sp.values()])],
      "Share of pairs predicted correctly", fmt="0%", legend=True)
table(s, 0.55, 4.85, 12.2, [["Method", "Exact price", "Mean error ($)", "Trigger correct"]]
      + [[n, pct(v["exact_match"]), f"{v['mae']:.2f}", pct(v["trigger_accuracy"])] for n, v in sp.items()],
      widths=[4, 2, 2, 2], size=12, row_h=0.34, bold_rows=(3,))
takeaway(s, "The truth here is itself a best response, so this method has a home advantage", color=AMBER)

dc = CMP["decision"]
s = new_slide("Which demand model makes the best decisions", "Same solver and constraints, different demand inside; "
                                                            "profit scored on truth")
chart(s, 0.55, 1.55, 12.2, 3.0, list(dc), [("True profit", [v["true_profit"] for v in dc.values()])],
      "True weekly wholesaler profit ($)", point_colors=[MUTED, ORANGE, BLUE, GREEN])
table(s, 0.55, 4.7, 12.2, [["Demand model", "Planned profit", "True profit", "Share of oracle", "Trade spend"]]
      + [[n, money(v["planned_profit"]), money(v["true_profit"]), pct(v["share_of_oracle"]),
          money(v["trade_spend"])] for n, v in dc.items()], widths=[3.4, 2.2, 2.2, 2, 1.8], size=12, row_h=0.33,
      bold_rows=(3,))
takeaway(s, f"XGBoost inside the solver earns less than naive pricing ({money(TOT['naive']['wholesaler_profit'])}): "
            "forecast accuracy is not decision quality")

s = new_slide("Scorecard across the flow", "Best performer at each stage and what the pipeline uses")
table(s, 0.55, 1.65, 12.2, [
    ["Stage", "Best on this data", "Evidence", "Pipeline uses", "Gap to close"],
    ["2 Demand", "ElasticityNet", f"WAPE {pct(d['ElasticityNet']['wape'])}, η error {d['ElasticityNet']['eta_mae']:.2f}",
     "ElasticityNet", "Uncertainty estimates"],
    ["3 Pass-through", "Per-channel ECM", f"τ error {p['Per-channel asymmetric ECM']['tau_up_mae']:.3f} / "
     f"{p['Per-channel asymmetric ECM']['tau_down_mae']:.3f}", "Hierarchical ECM", "Stronger pooling to channel"],
    ["4 Shelf price", "Best response", f"Exact on {pct(sp['Best response (learned demand)']['exact_match'])}",
     "Best response", "One pair in three is off"],
    ["5 Terms", "ElasticityNet demand", f"{pct(dc['ElasticityNet']['share_of_oracle'])} of oracle",
     "ElasticityNet demand", "Cliff-safe margin"],
    ["6 Policy", "Stackelberg", f"+{LIFT['stackelberg_vs_historical_pct']:.1f}% vs status quo", "Stackelberg",
     "Real-data pilot"]], widths=[2.0, 2.5, 3.0, 2.3, 2.6], row_h=0.6, first_col_bold=True)
takeaway(s, "One place where the pipeline does not use the best model: the pass-through diagnostics")

# ------------------------------------------------------------------ D. metrics
divider("04", "Metrics", "Overall, by stage, by channel and by individual flow")

s = new_slide("Overall metrics", "Weekly totals, ground-truth simulator")
keys = (("historical", "Status quo"), ("naive", "Naive"), ("stackelberg", "Stackelberg"), ("oracle", "Oracle"))
rows = [["Metric"] + [n for _, n in keys]]
for label, key, fmt in (("Wholesaler profit", "wholesaler_profit", money), ("Retailer profit", "retailer_profit", money),
                        ("Volume (units)", "volume", lambda v: f"{v:,.0f}"), ("Trade spend", "trade_spend", money),
                        ("Trade spend ROI", "trade_spend_roi", lambda v: f"{v:.2f}"),
                        ("Pass-through efficiency", "passthrough_efficiency", lambda v: f"{v:.2f}"),
                        ("Forward-buying leakage", "leakage", money),
                        ("Max DMA price spread", "max_dma_spread", lambda v: money(v, 2)),
                        ("Margin floor violations", "margin_floor_violation_rate", pct)):
    rows.append([label] + [fmt(TOT[k][key]) for k, _ in keys])
table(s, 0.55, 1.6, 12.2, rows, widths=[3.4, 2.2, 2.2, 2.2, 2.2], row_h=0.44, first_col_bold=True)
takeaway(s, "Stackelberg spends less than the budget yet earns more: some expected scan-backs do not trigger")

s = new_slide("Stage-level metrics, 1 to 3", "Quality of the learning stages over all pairs")
table(s, 0.55, 1.6, 12.2, [["Stage", "Metric", "Value"]] + [r for r in FLOWS["overall"] if r[0][0] in "123"],
      widths=[2.8, 6, 3.4], row_h=0.5)
s = new_slide("Stage-level metrics, 4 to 6", "Quality of the response, optimisation and decision stages")
table(s, 0.55, 1.55, 12.2, [["Stage", "Metric", "Value"]] + [r for r in FLOWS["overall"] if r[0][0] in "456"],
      widths=[2.8, 5.2, 4.2], size=12, row_h=0.4)

wide = BY_PAIR.pivot_table(index=["channel", "sku", "account"], columns="policy", values="wholesaler_profit")
ch = BY_PAIR.groupby(["channel", "policy"]).wholesaler_profit.sum().unstack()
order = ["EDLP Mass", "Hi-Lo Grocery", "Convenience"]
s = new_slide("Metrics by channel", "Wholesaler profit per week")
chart(s, 0.55, 1.55, 12.2, 3.3, order, [(n, [ch.loc[c, k] for c in order]) for k, n in keys[:3]],
      "Wholesaler profit by channel ($/week)", colors=(MUTED, ORANGE, BLUE), legend=True)
table(s, 0.55, 5.05, 12.2, [["Channel", "vs status quo", "vs naive", "Pairs that beat status quo"]]
      + [[c, f"{100 * (ch.loc[c, 'stackelberg'] / ch.loc[c, 'historical'] - 1):+.1f}%",
          f"{100 * (ch.loc[c, 'stackelberg'] / ch.loc[c, 'naive'] - 1):+.1f}%",
          pct((wide.loc[c].stackelberg > wide.loc[c].historical).mean())] for c in order],
      widths=[3.2, 3, 3, 3], size=12, row_h=0.32)

s = new_slide("Flow-level metrics", "Six walk-throughs: the largest and smallest predicted change in each channel")
flow_rows = [["Flow", "Elasticity learned / true", "Shelf price model / true", "Predicted change", "True change",
              "Right direction"]]
for f in FLOWS["flows"]:
    m = {k: v for stage in f["stages"] for k, v in stage["metrics"]}
    flow_rows.append([f["title"], m["Elasticity η, learned / true"],
                      f"{m['Best shelf price p_r*']} / {m['True best shelf price at these terms']}",
                      money(f["predicted_change"]), money(f["true_change"]), "yes" if f["correct"] else "no"])
table(s, 0.55, 1.65, 12.2, flow_rows, widths=[3.9, 2.0, 2.0, 1.5, 1.3, 1.1], size=12, row_h=0.5)
takeaway(s, "These are extremes chosen by the model, not typical pairs")

# ------------------------------------------------------------------ E. story
divider("05", "The workbench as a story", "A pricing team's week, told through the application")


def story(number, title, moment, image, points, message):
    slide = new_slide(f"Chapter {number}: {title}", moment)
    picture(slide, image, 0.55, 1.6, 8.6, 4.65, f"Application screenshot: {title}")
    text(slide, 9.45, 1.8, 3.3, 4.4, points, size=14, space=14)
    takeaway(slide, message)


story(1, "Is there money on the table?", "Monday: the commercial director opens the executive overview",
      crop("tab1_executive_overview.png", "story_overview", (60, 225, 1540, 800)),
      [("See.", "Four headline measures and three policies side by side."),
       ("Read.", "Profit up, retailer profit down, volume slightly up."),
       ("Ask.", "Where does the gain come from?")],
      "The overview answers how much, not yet where or why")
story(2, "What will the retailer do?", "Tuesday: the account manager tests one SKU at one retailer",
      crop("tab2_stackelberg_simulator.png", "story_curve", (60, 275, 1540, 800)),
      [("Move.", "Sliders for cost, promo ceiling, margin target, allowances."),
       ("Watch.", "Shelf price steps up with wholesale price; profit drops at each cliff."),
       ("Learn.", "The best price sits just before the retailer abandons the promo ceiling.")],
      "The step function is the whole game in one picture")
story(3, "Which terms should we offer?", "Same session: parity and budget applied across one market",
      crop("tab2_stackelberg_simulator.png", "story_terms", (440, 820, 1540, 1660)),
      [("Surface.", "Profit over wholesale price and scan-back together."),
       ("Terms.", "One row per account in the DMA."),
       ("Guardrail.", "Price spread stays inside the parity band.")],
      "Three accounts, three different allowances, one defensible price band")
story(4, "How does this account behave?", "Wednesday: the analyst checks the account before negotiating",
      crop("tab3_account_diagnostics.png", "story_diag", (60, 275, 1540, 1300)),
      [("Pass-through.", "Increases versus cuts by category."),
       ("Forward-buying.", "Shipments against scan-out, with off-invoice activity."),
       ("Pairs.", "Elasticity and promo lift per SKU.")],
      "An account that passes cuts through slowly is a poor target for off-invoice money")
story(5, "Plan the promotion calendar", "Thursday: trade marketing runs the batch planner",
      crop("tab4_trade_promotion_planner.png", "story_plan", (60, 275, 1540, 1060)),
      [("Select.", "Any set of SKUs and accounts."),
       ("Constrain.", "Margin floor, parity, penalty, budget."),
       ("Export.", "Download the plan as CSV.")],
      "The output is a plan a sales team can load, not a score")
story(6, "Can we trust and integrate it?", "Friday: finance and IT review equations, hardware and API",
      crop("swagger_apidocs.png", "story_api", (0, 1140, 1400, 1470)),
      [("Math tab.", "Every equation and symbol."), ("Telemetry.", "GPU and memory use."),
       ("API.", "Four endpoints with Swagger documentation.")],
      "The same engine serves the screens and other systems")

# ------------------------------------------------------------------ F. scenarios
divider("06", "Scenarios", "Six walk-throughs from data to decision, two per channel")


def headline(f):
    """Slide message derived from the flow's own numbers."""
    if not f["correct"]:
        return "The model's recommendation points the wrong way"
    if f["true_change"] < 0.1 * f["true_profit"]["historical"]:
        return "Little to change, little gained"
    if f["terms"]["a_scan"] > 0:
        return f"A {money(f['terms']['a_scan'], 2)} scan-back with a new wholesale price lifts profit"
    return "Repricing alone lifts profit"


for f in FLOWS["flows"]:
    image = Image.open(OUT / "screenshots" / f"flow_{f['slug']}.png")
    charts_crop = crop(f"flow_{f['slug']}.png", f"flow_{f['slug']}_charts",
                       (0, image.height - 372, image.width, image.height))
    s = new_slide(f["title"], headline(f))
    picture(s, charts_crop, 0.55, 1.5, 12.2, 2.65, f"Best response curve and policy profit for {f['title']}")
    cells = [["Stage", "What happened"]] + [[f"{x['stage']}. {x['name']}", x["summary"]] for x in f["stages"]]
    table(s, 0.55, 4.25, 7.3, cells, widths=[2.4, 4.9], size=12, row_h=0.3)
    m = {k: v for stage in f["stages"] for k, v in stage["metrics"]}
    table(s, 8.05, 4.25, 4.7, [["Outcome", "Value"],
                               ["Verdict", f["verdict"]],
                               ["True profit: status quo", money(f["true_profit"]["historical"])],
                               ["True profit: Stackelberg", money(f["true_profit"]["stackelberg"])],
                               ["Retailer profit", m["True retailer profit: status quo to Stackelberg"]],
                               ["Volume (units)", m["True volume: status quo to Stackelberg"]],
                               ["Direction right?", "yes" if f["correct"] else "no"]],
          widths=[2.3, 2.4], size=12, row_h=0.3)
    takeaway(s, f"{f['verdict']}: predicted {money(f['predicted_change'])}, true {money(f['true_change'])} per week",
             color=GREEN if f["correct"] else AMBER)

# ------------------------------------------------------------------ G. close
divider("07", "Limits and next steps", "What the results do and do not show")
s = new_slide("What to keep in mind")
text(s, 0.55, 1.5, 6.0, 4.8, [
    ("Synthetic data.", "Shows the method recovers planted behaviour, not the lift on real accounts."),
    ("Home advantage.", "Stage 6 truth is the same best-response logic the solver assumes."),
    ("Retailer settings.", "Margin target and penalty are inputs taken from the generator."),
    ("Static response.", "A one-week argmax cannot itself produce asymmetric pass-through."),
    ("Cliffs.", "Scan-back triggers make recommendations fragile to small demand errors."),
    ("Parity.", "The DMA band is a modelling guardrail, not legal advice.")], size=15, space=12)
rect(s, 6.9, 1.5, 5.85, 4.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.15, 1.65, 5.4, 0.4, "Suggested next steps", size=18, bold=True, color=NAVY)
text(s, 7.15, 2.2, 5.4, 3.9, [
    "Keep a safety margin below the promo ceiling and measure its effect",
    "Carry demand uncertainty into the solver",
    "Pool pass-through toward channel level",
    "Estimate retailer margin behaviour from real data",
    "Run a controlled pilot: matched accounts, status quo against recommended terms"], size=15, bullets=True,
     space=10)
takeaway(s, "Pilot before rollout")

# ------------------------------------------------------------------ appendix
divider("08", "Appendix", "Equations, supporting charts, settings and how to run")
s = new_slide("A1. Bi-level formulation", "Retailer problem, then wholesaler problem")
picture(s, EQ["lower"], 0.55, 1.7, 12.2, 1.2, "Retailer best response")
picture(s, EQ["margin"], 3.4, 3.2, 6.5, 1.0, "Realised retail margin")
picture(s, EQ["upper"], 0.55, 4.7, 12.2, 1.3, "Wholesaler objective")
s = new_slide("A2. Constraints", "Margin floor, DMA parity and trade budget")
picture(s, EQ["constraints"], 0.55, 1.6, 12.2, 4.9, "Three constraints")
s = new_slide("A3. Pass-through and demand equations")
picture(s, EQ["ecm"], 0.55, 1.8, 12.2, 1.5, "Asymmetric error correction equation")
picture(s, EQ["demand"], 0.55, 3.9, 12.2, 1.5, "Demand equation")
for number, title, image in (("A4", "Retailer reaction curve", PLOTS / "stackelberg_reaction_curve.png"),
                             ("A5", "Off-invoice versus scan-back frontier", PLOTS / "trade_spend_frontier.png"),
                             ("A6", "Allowance mix heatmaps", PLOTS / "trade_spend_heatmap.png")):
    s = new_slide(f"{number}. {title}")
    picture(s, image, 0.55, 1.3, 12.2, 5.6, title)
s = new_slide("A7. Settings, API and how to run")
table(s, 0.55, 1.45, 5.9, [["Setting", "Default"], ["Wholesaler margin floor", "12%"], ["DMA parity band", "$0.25"],
                           ["Diverting penalty φ", "0.5"], ["Off-invoice threshold", "8% of list"],
                           ["Trade budget", "status-quo weekly spend"], ["Wholesale price range", "0.88-1.15 × list"],
                           ["Allowance range", "0-20% of list"]], widths=[3, 3], row_h=0.4)
table(s, 6.85, 1.45, 5.9, [["Method", "Endpoint"], ["GET", "/health"],
                           ["POST", "/api/v1/predict/demand-and-passthrough"], ["POST", "/api/v1/optimize/bilevel"],
                           ["POST", "/api/v1/simulate/trade-spend"]], widths=[1, 5], row_h=0.4)
text(s, 0.55, 5.0, 12.2, 1.4, [("Run everything.", "wsl -d Ubuntu-24.04 bash run_e2e.sh"),
                               ("Rebuild this deck.", "python presentation/build_deck.py"),
                               ("Note.", "run_e2e.sh deletes and regenerates outputs/.")], size=15)

# ------------------------------------------------------------------ abbreviations and glossary
divider("09", "Abbreviations and glossary", "Short forms, symbols and the domain terms used in this deck")
ABBR = [("AdamW", "Adaptive moment optimiser with weight decay"), ("API", "Application programming interface"),
        ("COGS", "Cost of goods sold"), ("C-Store", "Convenience store"), ("CUDA", "NVIDIA GPU computing platform"),
        ("DMA", "Designated market area"), ("ECM", "Error-correction model"), ("EDLP", "Everyday low price"),
        ("GPU", "Graphics processing unit"), ("Hi-Lo", "High regular price with frequent deals"),
        ("MAE", "Mean absolute error"), ("OLS", "Ordinary least squares"), ("POS", "Point of sale"),
        ("R²", "Share of variance explained"), ("RMSE", "Root mean squared error"), ("ROI", "Return on investment"),
        ("SKU", "Stock keeping unit"), ("TPR", "Temporary price reduction"), ("UI", "User interface"),
        ("WAPE", "Weighted absolute percentage error"), ("XGBoost", "Extreme gradient boosting"),
        ("RP Act", "Robinson-Patman Act")]
ABBR.sort(key=lambda a: a[0].lower())
s = new_slide("Abbreviations")
half = (len(ABBR) + 1) // 2
for i, part in enumerate((ABBR[:half], ABBR[half:])):
    table(s, 0.55 + i * 6.2, 1.35, 6.0, [["Short form", "Meaning"]] + [list(a) for a in part], widths=[1.5, 4.5],
          size=13, row_h=0.41, first_col_bold=True)

TERMS = [
    [("Sell-in", "Units the wholesaler ships to the retailer.", "What the wholesaler is paid on."),
     ("Sell-through (scan-out)", "Units consumers buy at the till.", "The real demand; scan-backs are paid on it."),
     ("Trade spend", "Money given to retailers to support sales.", "Capped by the budget B."),
     ("Off-invoice allowance", "Discount taken directly on the invoice.", "Simple, but can be kept by the retailer."),
     ("Scan-back allowance", "Rebate per unit scanned at or below an agreed price.", "Pays for performance."),
     ("Promo ceiling", "Highest shelf price that still earns the scan-back.", "Creates a profit cliff.")],
    [("Pass-through", "Share of a wholesale price move that reaches the shelf.", "Decides who benefits from a deal."),
     ("Rockets and feathers", "Prices rise fast and fall slowly.", "Cuts help shoppers less than expected."),
     ("Pocketed margin", "Allowance the retailer keeps instead of passing on.", "Lowers trade spend ROI."),
     ("Forward-buying", "Buying extra at a deal price for later sale.", "Spikes shipments without adding demand."),
     ("Diverting", "Reselling deal stock outside the intended market.", "Leaks allowance money."),
     ("Channel parity", "Similar wholesale prices for accounts in one market.", "Fair-dealing guardrail.")],
    [("Price elasticity", "Percent change in demand per percent change in price.", "Sets how far to move price."),
     ("Promo lift", "Extra demand from a promotion beyond the price effect.", "Why the ceiling matters."),
     ("Margin floor", "Lowest wholesaler margin allowed.", "Rules out unprofitable terms."),
     ("Stackelberg game", "Leader moves first, follower responds optimally.", "Structure of this problem."),
     ("Best response", "Follower's most profitable action given the terms.", "Stage 4 of the flow."),
     ("Oracle", "The solver given true demand.", "Upper reference for the achievable profit.")]]
for i, group in enumerate(TERMS):
    title = ("Trade mechanics", "Retailer behaviour", "Economics and method")[i]
    s = new_slide(f"Glossary: {title.lower()}")
    table(s, 0.55, 1.4, 12.2, [["Term", "Definition", "Why it matters"]] + [list(t) for t in group],
          widths=[2.8, 5.2, 4.2], size=14, row_h=0.66, first_col_bold=True)

SYMBOLS = [("p_w, c_w", "Wholesale invoice price and unit cost ($/unit)"),
           ("p_r, p_r*", "Shelf price and the retailer's optimal shelf price"),
           ("p_promo", "Promo price ceiling that unlocks the scan-back"), ("a_off, a_scan", "Off-invoice and scan-back allowances"),
           ("G_k", "Retailer's allowed shelf prices"), ("D_r,k", "Consumer demand at account k"),
           ("η, δ", "Own-price elasticity and promo lift"), ("μ, w, x", "Demand intercept, context weights and context"),
           ("τ+, τ−", "Pass-through of increases and cuts"), ("θ, β, γ", "Correction speed, long-run markup, scan effect"),
           ("λ, m̄", "Margin penalty weight and target margin"), ("φ_div, ā_off", "Diverting penalty and off-invoice threshold"),
           ("Δmax", "Largest price spread within a DMA"), ("B_trade", "Weekly trade spend budget"),
           ("m_w,min", "Wholesaler margin floor")]
s = new_slide("Symbols")
table(s, 0.55, 1.2, 12.2, [["Symbol", "Meaning"]] + [list(a) for a in SYMBOLS], widths=[2.5, 9.7], size=13,
      row_h=0.36, first_col_bold=True)

# ------------------------------------------------------------------ table of contents (filled last)
numbers = {slide.slide_id: i for i, slide in enumerate(prs.slides, 1)}
toc = table(contents, 0.55, 1.35, 12.2, [["Section", "What it covers", "Slide"]]
            + [[f"{n}  {t}", summary, str(numbers[slide.slide_id])] for n, t, summary, slide in SECTIONS],
            widths=[3.8, 7.4, 1.0], size=15, row_h=0.52, first_col_bold=True)
for i, (_, title, _, target) in enumerate(SECTIONS):
    link = text(contents, 0.55 + i * 1.36, 6.6, 1.3, 0.35, f"Go to {i + 1:02d}", size=12, color=BLUE,
                align=PP_ALIGN.CENTER)
    link.click_action.target_slide = target

prs.save(DECK)
print(f"saved {DECK.relative_to(ROOT)} with {len(prs.slides)} slides")
