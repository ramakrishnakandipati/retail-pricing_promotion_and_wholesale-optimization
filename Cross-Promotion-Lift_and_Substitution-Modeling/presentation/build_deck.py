"""Build the end-to-end slide deck from the artifacts in outputs/.

Run from the project root after ./run_e2e.sh:   python presentation/build_deck.py
Needs python-pptx, Pillow and matplotlib. Every metric is read from outputs/; narration is written here.
"""
import copy
import json
import re
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
HERE = ROOT / "presentation"
ASSETS = HERE / "assets"
DECK = HERE / "Cross-Promotion_End-to-End.pptx"
ASSETS.mkdir(exist_ok=True)


def load(name):
    return json.loads((OUT / "metrics" / name).read_text(encoding="utf-8"))


REPORT, VIF, CONV = load("evaluation_report.json"), load("graph_vif_diagnostics.json"), load("convergence.json")
FLOWS, CMP = load("flow_examples.json"), load("model_comparison.json")
DATA = json.loads((OUT / "data" / "data_summary.json").read_text(encoding="utf-8"))
ACC, REC, DEC = REPORT["accuracy"], REPORT["recovery"], CMP["decision"]

# palette: deep aubergine dominates, green = halo / gain, red = cannibalization / loss
INK, NAVY, WHITE, MUTED = "211A2E", "2B1B47", "FFFFFF", "5F5A6B"
VIOLET, GREEN, RED, AMBER, SOFT, LINE = "5B3FA0", "0B7A3B", "C62F35", "B26A00", "F3F1F8", "D9D4E5"
MODELS = [("bayesian", "Sign-constrained Bayesian", VIOLET), ("ridge", "Unconstrained ridge", AMBER),
          ("poisson", "Single-SKU Poisson", "8A8696")]


def rgb(value):
    return RGBColor.from_string(value)


def minus(value):
    return re.sub(r"(?<![\w])-(?=\d)", "\u2212", str(value))


# ------------------------------------------------------------------ template
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def set_theme():
    part = prs.slide_master.part.part_related_by(RT.THEME)
    theme = etree.fromstring(part.blob)
    colors = {"dk1": INK, "lt1": WHITE, "dk2": NAVY, "lt2": SOFT, "accent1": VIOLET, "accent2": AMBER,
              "accent3": GREEN, "accent4": "D99A00", "accent5": "2F6FB3", "accent6": RED,
              "hlink": VIOLET, "folHlink": NAVY}
    scheme = theme.find(".//" + qn("a:clrScheme"))
    for name, value in colors.items():
        node = scheme.find(qn(f"a:{name}"))
        for child in list(node):
            node.remove(child)
        etree.SubElement(node, qn("a:srgbClr"), val=value)
    for tag, face in (("a:majorFont", "Cambria"), ("a:minorFont", "Calibri")):
        theme.find(".//" + qn(tag)).find(qn("a:latin")).set("typeface", face)
    part._blob = etree.tostring(theme, xml_declaration=True, encoding="UTF-8", standalone=True)


def place(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)


def style_placeholder(ph, size, color, bold=False, anchor=MSO_ANCHOR.MIDDLE):
    ph.text_frame.vertical_anchor = anchor
    lst = ph.text_frame._txBody.find(qn("a:lstStyle"))
    for child in list(lst):
        lst.remove(child)
    level = etree.SubElement(lst, qn("a:lvl1pPr"), algn="l", marL="0", indent="0")
    etree.SubElement(level, qn("a:buNone"))
    run = etree.SubElement(level, qn("a:defRPr"), sz=str(size * 100), b="1" if bold else "0")
    etree.SubElement(etree.SubElement(run, qn("a:solidFill")), qn("a:schemeClr"), val=color)


def setup_layouts():
    title, section, only = prs.slide_layouts[0], prs.slide_layouts[2], prs.slide_layouts[5]
    for layout, boxes in ((title, [(0.9, 1.5, 11.5, 2.2, 44, "bg1"), (0.9, 4.0, 11.5, 1.6, 20, "bg2")]),
                          (section, [(0.9, 2.1, 11.5, 1.6, 40, "bg1"), (0.9, 4.0, 11.5, 1.4, 18, "bg2")])):
        ph = {p.placeholder_format.idx: p for p in layout.placeholders}
        for idx, (x, y, w, h, size, color) in enumerate(boxes):
            place(ph[idx], x, y, w, h)
            style_placeholder(ph[idx], size, color, idx == 0, MSO_ANCHOR.BOTTOM if idx == 0 else MSO_ANCHOR.TOP)
        layout.background.fill.solid()
        layout.background.fill.fore_color.theme_color = MSO_THEME_COLOR.TEXT_2
    ph = {p.placeholder_format.idx: p for p in only.placeholders}
    place(ph[0], 0.6, 0.28, 12.1, 0.75)
    style_placeholder(ph[0], 30, "tx2", True)


# ------------------------------------------------------------------ drawing helpers
SECTIONS = []


def section(name):
    SECTIONS.append((name, []))


def new_slide(title, layout=5, subtitle=None, notes=None):
    slide = prs.slides.add_slide(prs.slide_layouts[layout])
    SECTIONS[-1][1].append(slide)
    slide.shapes.title.text = title
    if subtitle and layout != 5:
        slide.placeholders[1].text = subtitle
    elif subtitle:
        text(slide, 0.6, 1.05, 12.1, 0.35, subtitle, 14, MUTED)
    if layout == 5:
        number = text(slide, 12.2, 7.08, 0.7, 0.28, "", 11, MUTED, align=PP_ALIGN.RIGHT)
        field = etree.SubElement(number.text_frame.paragraphs[0]._p, qn("a:fld"),
                                 id="{" + str(uuid.uuid4()).upper() + "}", type="slidenum")
        etree.SubElement(field, qn("a:rPr"), lang="en-US", sz="1100")
        etree.SubElement(field, qn("a:t")).text = str(len(prs.slides))
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def frame_box(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = anchor
    return box, frame


def text(slide, x, y, w, h, content, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP):
    box, frame = frame_box(slide, x, y, w, h, anchor)
    for i, line in enumerate(content.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = minus(line)
        run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, rgb(color)
    return box


def bullets(slide, x, y, w, h, items, size=15, space=8):
    """items: strings or (bold lead, rest)."""
    _, frame = frame_box(slide, x, y, w, h)
    for i, item in enumerate(items):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.22))))
        pPr.set("indent", str(-int(Inches(0.22))))
        etree.SubElement(pPr, qn("a:buChar"), char="\u2022")
        lead, rest = item if isinstance(item, tuple) else ("", item)
        for chunk, bold in ((lead, True), (rest, False)):
            if chunk:
                run = p.add_run()
                run.text = minus(chunk)
                run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, rgb(INK)


def card(slide, x, y, w, h, fill=SOFT, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def circle(slide, x, y, d, label, fill=VIOLET, size=14):
    frame = card(slide, x, y, d, d, fill, MSO_SHAPE.OVAL).text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    run = frame.paragraphs[0].add_run()
    run.text = str(label)
    run.font.size, run.font.bold, run.font.color.rgb = Pt(size), True, rgb(WHITE)


def table(slide, x, y, w, rows, widths=None, size=12, row_h=0.32, bold_first=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
    tbl = shape.table
    shape._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = \
        "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    widths = widths or [1] * len(rows[0])
    for col, part in zip(tbl.columns, widths):
        col.width = Emu(int(Inches(w) * part / sum(widths)))
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.015)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else (SOFT if r % 2 == 0 else WHITE))
            cell.text = minus(value)
            for run in cell.text_frame.paragraphs[0].runs:
                run.font.size = Pt(size)
                run.font.color.rgb = rgb(WHITE if r == 0 else INK)
                run.font.bold = r == 0 or (bold_first and c == 0)


def stat(slide, x, y, w, value, label, color=VIOLET, h=1.7):
    card(slide, x, y, w, h)
    text(slide, x + 0.1, y + 0.16, w - 0.2, 0.7, value, 36, color, True, PP_ALIGN.CENTER)
    text(slide, x + 0.15, y + 0.92, w - 0.3, h - 0.98, label, 13, MUTED, align=PP_ALIGN.CENTER)


def takeaway(slide, content, y=6.4):
    card(slide, 0.6, y, 12.1, 0.55)
    text(slide, 0.8, y, 11.7, 0.55, content, 14, NAVY, True, anchor=MSO_ANCHOR.MIDDLE)


def picture(slide, path, x, y, w, h, alt):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                   Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt)


def asset(source, name, box=None, max_w=2200):
    with Image.open(OUT / source) as im:
        im = im.convert("RGB")
        if box:
            im = im.crop((box[0], box[1], min(box[2], im.width), min(box[3], im.height)))
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        path = ASSETS / f"{name}.png"
        im.save(path, optimize=True)
    return path


def equation(name, lines, size=20):
    """Render mathtext lines to a transparent PNG; returns (path, width in, height in)."""
    fig = plt.figure(figsize=(12, 0.62 * len(lines)))
    for i, line in enumerate(lines):
        fig.text(0.0, 1 - (i + 0.5) / len(lines), f"${line}$", fontsize=size, color="#" + INK, va="center")
    path = ASSETS / f"{name}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    with Image.open(path) as im:
        return path, im.width / 220, im.height / 220


def formula(slide, x, y, max_w, name, lines, alt, size=20):
    path, w, h = equation(name, lines, size)
    scale = min(1.0, max_w / w)
    picture(slide, path, x, y, w * scale, h * scale, alt)
    return h * scale


def bar_chart(slide, x, y, w, h, categories, series, title, fmt="0.0", colors=None):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h),
                                   data).chart
    chart.font.size, chart.font.color.rgb = Pt(12), rgb(INK)
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    run = chart.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold = Pt(14), True
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.visible = False
    chart.category_axis.format.line.color.rgb = rgb(LINE)
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    plot = chart.plots[0]
    plot.gap_width, plot.overlap = 70, -5
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb((colors or [m[2] for m in MODELS])[i])
        s.invert_if_negative = False
    chart.has_legend = len(series) > 1
    if chart.has_legend:
        chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False


def pct(v, d=0):
    return f"{100 * v:.{d}f}%"


def stage_value(flow, stage, contains):
    """Values of the metrics in one stage whose name contains the text (joined for two-SKU flows)."""
    values = [v for name, v in flow["stages"][stage - 1]["metrics"] if contains in name]
    return " | ".join(values) if values else "-"


# ------------------------------------------------------------------ front matter
set_theme()
setup_layouts()
STAGE_NAMES = ["Data", "Dual graph", "Bayesian model", "Holdout forecast", "Campaign simulation", "Decision"]
flows = FLOWS["flows"]
co = {m: ACC[m]["co_promo"]["rmse"] for m, _, _ in MODELS}

section("Opening")
new_slide("Cross-Promotion Lift and Substitution Modeling", 0,
          "End-to-end flow, models, metrics and workbench scenarios\n"
          "Which promotions add category margin, and which only move shoppers between products\n"
          "All results come from synthetic data with known ground truth")
toc = new_slide("Table of contents")

# ------------------------------------------------------------------ 1 summary
section("1. Summary")
new_slide("1. Summary", 2, "The question, the answer and how far to trust it")
s = new_slide("The graph model judges promotions better than baselines",
              subtitle="Headline results on 60 SKUs and 156 weeks")
stat(s, 0.6, 1.65, 2.85, f"{co['bayesian']:.1f}", f"Co-promo forecast error (RMSE, units). Ridge {co['ridge']:.1f}, "
     f"Poisson {co['poisson']:.1f}")
stat(s, 3.68, 1.65, 2.85, "0", "Wrong-sign cross effects. Ridge has "
     f"{REC['ridge']['sub']['wrong_sign_count'] + REC['ridge']['comp']['wrong_sign_count']} of 356", GREEN)
stat(s, 6.76, 1.65, 2.85, pct(DEC["bayesian"]["sign_agreement"]),
     f"Campaigns where expected profit has the true sign. Ridge {pct(DEC['ridge']['sign_agreement'])}", AMBER)
stat(s, 9.84, 1.65, 2.85, f"{DEC['bayesian']['true_profit_of_approved']:,.0f}",
     f"True weekly margin of approved campaigns. Ridge {DEC['ridge']['true_profit_of_approved']:,.0f}", RED)
bullets(s, 0.6, 3.7, 12.1, 2.6, [
    ("Why it wins: ", "it only looks at plausible neighbours and forbids economically impossible signs."),
    ("What zero wrong signs means: ", "the priors guarantee it, so the real evidence is the lower error."),
    ("Weak spot: ", "individual cross effects are imprecise; read them with their intervals."),
    ("Threshold matters: ", f"requiring 80% confidence earns {DEC['bayesian']['true_profit_of_approved']:,.0f}; "
     f"approving any positive expectation earns {DEC['bayesian_point']['true_profit_of_approved']:,.0f} "
     f"with {DEC['bayesian_point']['approved_loss']} loss-makers instead of {DEC['bayesian']['approved_loss']}."),
], 16)
takeaway(s, "Next step: repeat the comparison on real POS history before using any verdict commercially")

s = new_slide("Promotions can lose money while looking successful", subtitle="The business problem and the approach")
for i, (head, body, color) in enumerate((
        ("Problem", "A discount lifts the promoted product, but part of that volume is taken from similar products "
                    "and the discount is paid on sales that would have happened anyway.", RED),
        ("Idea", "Learn who substitutes and who complements whom, then estimate each cross effect with a Bayesian "
                 "model that fixes the direction: substitutes can only lose, complements can only gain.", VIOLET),
        ("Outcome", "For any campaign: margin split into its parts, a probability of making money, and an "
                    "approve or reject verdict with the main reason.", GREEN))):
    x = 0.6 + i * 4.13
    card(s, x, 1.7, 3.85, 4.0)
    circle(s, x + 0.25, 1.95, 0.6, i + 1, color, 18)
    text(s, x + 0.25, 2.75, 3.4, 0.4, head, 20, NAVY, True)
    text(s, x + 0.25, 3.35, 3.35, 2.2, body, 15)
takeaway(s, "Decision question: does this promotion add net category margin, and how sure are we?", 6.0)

# ------------------------------------------------------------------ 2 end-to-end flow & documentation
section("2. End-to-end flow")
new_slide("2. End-to-end flow", 2, "From receipts to a verdict in six stages")
s = new_slide("Six stages from raw data to a promotion verdict")
STAGE_DESC = ["Weekly sales and receipt baskets", "Substitutes and complements per SKU",
              "Sign-constrained demand model", "Accuracy on unseen weeks", "Margin decomposition with uncertainty",
              "Approve or reject, with reason"]
for i, (name, desc) in enumerate(zip(STAGE_NAMES, STAGE_DESC)):
    x = 0.6 + i * 2.05
    card(s, x, 1.45, 1.8, 2.1)
    circle(s, x + 0.65, 1.6, 0.5, i + 1)
    text(s, x + 0.08, 2.22, 1.64, 0.55, name, 14, NAVY, True, PP_ALIGN.CENTER)
    text(s, x + 0.1, 2.8, 1.6, 0.65, desc, 12, MUTED, align=PP_ALIGN.CENTER)
    if i < 5:
        card(s, x + 1.83, 2.35, 0.19, 0.24, LINE, MSO_SHAPE.RIGHT_ARROW)
table(s, 0.6, 3.85, 12.1, [
    ["Stage", "Input", "Output", "Code", "Artifact"],
    ["1 Data", "Simulator settings", "60 SKUs, 156 weeks, baskets", "data_generator.py", "outputs/data"],
    ["2 Dual graph", "Attributes, baskets", "Neighbour tensors, VIF", "graph_builder.py", "outputs/data, metrics"],
    ["3 Model", "Weeks 1-124, graph", "Posterior draws", "models/", "outputs/models"],
    ["4 Forecast", "Weeks 125-156", "RMSE, MAE, recovery", "evaluate.py", "outputs/metrics"],
    ["5 Simulation", "Campaign, posterior", "Margin components", "optimizer.py", "API, app"],
    ["6 Decision", "Margin draws", "Verdict and ranking", "serving.py, flow.py", "flow_examples.json"],
], [1.4, 2.2, 2.8, 2.2, 2.2], 12, 0.34, True)

s = new_slide("One command runs the whole pipeline", subtitle="./run_e2e.sh under Linux or WSL2; outputs/ is rebuilt")
steps = [("Environment", "venv, pinned packages, GPU check"), ("Data", "python -m src.data_generator"),
         ("Graph", "python -m src.graph_builder"), ("Training", "bayesian_cross_promo, baselines"),
         ("Reporting", "evaluate, visualize, flow, model_comparison"), ("Tests", "pytest: maths, signs, API"),
         ("Screenshots", "Playwright drives API and app"), ("Summary", "checks every artifact exists")]
for i, (head, body) in enumerate(steps):
    x, y = 0.6 + (i % 2) * 6.15, 1.6 + (i // 2) * 1.15
    card(s, x, y, 5.95, 0.98)
    circle(s, x + 0.2, y + 0.23, 0.52, i + 1)
    text(s, x + 0.95, y + 0.14, 4.8, 0.35, head, 16, NAVY, True)
    text(s, x + 0.95, y + 0.54, 4.8, 0.32, body, 13, MUTED)
takeaway(s, "GPU is used when CUDA is present; otherwise the same code runs on CPU", 6.35)

s = new_slide("Documentation map", subtitle="Where to look for what, from high level to detail")
table(s, 0.6, 1.6, 12.1, [
    ["Document", "Level", "What it answers"],
    ["presentation/README.md", "High level", "End-to-end flow diagram and how to rebuild this deck"],
    ["README.md", "Overview", "Architecture, setup, API, results, flows with stage metrics, screenshots"],
    ["docs/MATHEMATICAL_FORMULATION.md", "Specification", "Graph rules, model, priors, margin formula, symbols"],
    ["outputs/metrics/evaluation_report.md", "Results", "Accuracy, parameter recovery, decision audit, ROI"],
    ["outputs/metrics/*.json", "Raw metrics", "Flows, model comparison, VIF, convergence"],
    ["http://127.0.0.1:5065/apidocs", "Interface", "Swagger UI for the five REST endpoints"],
    ["Module docstrings in src/", "Code", "Equations and design choices next to the implementation"],
], [3.8, 1.8, 6.5], 13, 0.55, True)

s = new_slide("One inference engine serves both the API and the app", subtitle="Serving architecture")
boxes = [(0.6, "Artifacts", "Posterior draws (1,000)\nNeighbour graph\nCatalog, prices, costs", MUTED),
         (4.73, "PromoEngine", "Loads artifacts once\nSimulates campaigns\nRanks the promotion calendar", VIOLET),
         (8.86, "Consumers", "Flask REST API + Swagger\nStreamlit workbench (6 tabs)\nEvaluation and flow builder",
          GREEN)]
for i, (x, head, body, color) in enumerate(boxes):
    card(s, x, 1.8, 3.85, 2.4)
    text(s, x + 0.3, 2.05, 3.3, 0.4, head, 20, color, True)
    text(s, x + 0.3, 2.7, 3.3, 1.3, body, 15)
    if i < 2:
        card(s, x + 3.9, 2.85, 0.18, 0.26, LINE, MSO_SHAPE.RIGHT_ARROW)
table(s, 0.6, 4.55, 12.1, [
    ["Endpoint", "Returns"], ["GET /health", "Status, GPU device, model diagnostics"],
    ["GET /api/v1/skus", "Catalog with elasticity, margin and top neighbours"],
    ["GET /api/v1/sku/<id>/graph", "Substitutes and complements with 90% intervals"],
    ["POST /api/v1/simulate", "Margin components, probability of gain, verdict"],
    ["POST /api/v1/optimize-calendar", "Ranked promotions by risk-adjusted margin"]], [4, 8], 12, 0.32, True)

# ------------------------------------------------------------------ 3 stages in detail
section("3. Stages in detail")
new_slide("3. Stages in detail", 2, "What happens at each stage and which metrics it produces")

s = new_slide("Stage 1: data with deliberately collinear promotions")
stat(s, 0.6, 1.35, 2.85, str(DATA["n_sku"]), f"SKUs in {DATA['n_category']} categories and {DATA['n_subcategory']} subcategories")
stat(s, 3.68, 1.35, 2.85, str(DATA["n_weeks"]), "Weeks of sales: 124 to train, 32 to test", GREEN)
stat(s, 6.76, 1.35, 2.85, f"{DATA['n_baskets']:,}", "Receipt baskets", AMBER)
stat(s, 9.84, 1.35, 2.85, pct(DATA["promo_rate"]), "Share of SKU-weeks on promotion", RED)
bullets(s, 0.6, 3.45, 12.1, 2.8, [
    ("Catalog: ", "tortilla chips, salsa, guacamole, soda, craft beer, limes and similar groups with fictional brands."),
    ("Sales: ", "Negative Binomial counts with price, cross effects, trend, season and holiday."),
    ("Collinearity: ", "lead rival brands are usually promoted together, as retailers often do on holidays."),
    ("Ground truth saved: ", f"elasticities and {DATA['true_sub_edges']} substitute and {DATA['true_comp_edges']} "
     "complement effects, used only for scoring."),
], 16)
takeaway(s, "Promotion intensity Promo = discount depth / 25%, so deeper discounts cause larger cross effects")

s = new_slide("Stage 2: two neighbourhoods instead of 59 possible partners")
table(s, 0.6, 1.35, 6.4, [
    ["Rule", "Substitutes", "Complements"],
    ["Subcategory", "Same", "Different"],
    ["Similarity", "Embedding cosine > 0.45", "Not used"],
    ["Basket PMI", "Below 0.20", "Above 0.35"],
    ["Support", "Not used", "At least 0.2% of baskets"],
    ["Keep", "Top 5 by cosine", "Top 5 by PMI"]], [2.4, 3.2, 3.2], 13, 0.45, True)
table(s, 7.35, 1.35, 5.35, [
    ["Graph metric", "Substitute", "Complement"],
    ["Edges learned", str(VIF["sub_edges"]["learned"]), str(VIF["comp_edges"]["learned"])],
    ["True edges", str(VIF["sub_edges"]["true"]), str(VIF["comp_edges"]["true"])],
    ["Precision", pct(VIF["sub_edges"]["precision"]), pct(VIF["comp_edges"]["precision"])],
    ["Recall", pct(VIF["sub_edges"]["recall"]), pct(VIF["comp_edges"]["recall"])]], [2, 1.4, 1.4], 13, 0.45, True)
bullets(s, 0.6, 4.35, 12.1, 1.8, [
    ("Missed substitutes ", "are scored as zero effect."),
    ("False complements ", "receive a small positive effect, so halo totals lean optimistic."),
    ("Everything else ", "is left to a rank-3 residual term over pairs outside both neighbourhoods."),
], 15)

s = new_slide("The learned graph forms five shopping missions")
picture(s, asset("feature_visualizations/substitution_complement_network.png", "network"), 0.6, 1.15, 12.1, 5.85,
        "Network of learned substitute and complement edges")

s = new_slide("Pruning to neighbours removes most collinearity")
picture(s, asset("feature_visualizations/collinearity_vif_comparison.png", "vif"), 0.6, 1.25, 12.1, 4.3,
        "Variance inflation factor before and after graph pruning")
table(s, 0.6, 5.7, 12.1, [
    ["Variance inflation factor", "Mean", "Median", "95th percentile", "Maximum"],
    ["All other promotion columns"] + [f"{VIF['before'][k]:.1f}" for k in ("mean", "median", "p95", "max")],
    ["Graph neighbours only"] + [f"{VIF['after'][k]:.1f}" for k in ("mean", "median", "p95", "max")]],
      [3.5, 2, 2, 2, 2], 13, 0.34, True)

s = new_slide("Stage 3: the demand model separates four sources of demand")
formula(s, 0.6, 1.3, 12.1, "eq_model", [
    r"y_{it} \sim \mathrm{NegativeBinomial}(\mu_{it}, \phi)",
    r"\log\mu_{it} = \alpha_i + \beta_i \log(p_{it}/p_i^{reg}) + \sum_{j\in S_i}\gamma^{sub}_{ij}\,Promo_{jt}"
    r" + \sum_{k\in C_i}\gamma^{comp}_{ik}\,Promo_{kt}",
    r"\qquad\qquad + \sum_j [(UV^T)\odot M_{outside}]_{ij}\,Promo_{jt} + X_t\theta"],
    "Negative binomial demand model with substitute, complement, low-rank and control terms", 19)
for i, (head, body, color) in enumerate((("Own price", "Each SKU has its own elasticity", VIOLET),
                                          ("Cannibalization", "Substitute promotions can only reduce demand", RED),
                                          ("Halo", "Complement promotions can only raise demand", GREEN),
                                          ("Residual", "Small low-rank effect outside the graph", MUTED))):
    x = 0.6 + i * 3.08
    card(s, x, 4.2, 2.85, 1.75)
    text(s, x + 0.2, 4.4, 2.5, 0.4, head, 18, color, True)
    text(s, x + 0.2, 4.9, 2.5, 0.9, body, 14)
takeaway(s, "Sign-constrained half-normal priors stop collinear promotions from flipping an effect")

s = new_slide("Stage 3: priors and inference", subtitle="SVI gives a fast start, NUTS gives the full posterior")
table(s, 0.6, 1.55, 6.6, [
    ["Parameter", "Prior", "Meaning"],
    ["gamma sub", "-HalfNormal(sigma_s)", "Cannibalization"],
    ["gamma comp", "+HalfNormal(sigma_c)", "Halo"],
    ["alpha", "Normal(mu_a, sigma_a)", "Baseline demand"],
    ["beta", "Normal(-1.5, 0.8)", "Price elasticity"],
    ["U, V", "Normal(0, 0.05)", "Residual factors"],
    ["phi", "Exponential(1)", "Overdispersion"]], [1.6, 2.6, 2.0], 13, 0.45, True)
table(s, 7.6, 1.55, 5.1, [
    ["Diagnostic", "Value"], ["Device", CONV["device"]], ["SVI time", f"{CONV['svi_seconds']} s"],
    ["NUTS time (4 chains)", f"{CONV['nuts_seconds']} s"], ["Max R-hat", str(CONV["max_rhat"])],
    ["Min effective samples", f"{CONV['min_ess_bulk']:,.0f}"], ["Divergences", str(CONV["divergences"])],
    ["SVI vs NUTS elasticity gap", f"{CONV['svi_vs_final_beta_mae']:.3f}"]], [2.6, 2.5], 13, 0.45, True)
takeaway(s, "R-hat near 1 and no divergences: the sampler converged. It does not prove the model is right")

s = new_slide("Stage 4: forecast accuracy on 32 unseen weeks", subtitle="Weeks are split by how many related SKUs are promoted")
bar_chart(s, 0.6, 1.5, 12.1, 3.5, ["All", "No promotion", "Solo promotion", "Co-promotion"],
          [(name, [ACC[m][k]["rmse"] for k in ("all", "no_promo", "solo_promo", "co_promo")]) for m, name, _ in MODELS],
          "RMSE in units (lower is better)")
table(s, 0.6, 5.2, 12.1, [["MAE / WAPE", "All", "No promotion", "Solo promotion", "Co-promotion"]] + [
    [name] + [f"{ACC[m][k]['mae']:.1f} / {pct(ACC[m][k]['wape'], 1)}"
              for k in ("all", "no_promo", "solo_promo", "co_promo")] for m, name, _ in MODELS],
      [3.3, 2.2, 2.2, 2.2, 2.2], 12, 0.3, True)

s = new_slide("Stage 5: each campaign is split into five margin effects")
formula(s, 0.6, 1.3, 12.1, "eq_margin", [
    r"\Delta\Pi = (y^{promo}_a - y^{base}_a)(p^{promo}_a - c_a) - y^{base}_a (p^{reg}_a - p^{promo}_a)",
    r"\qquad + \sum_{j} \Delta y_j\,(p_j - c_j) \quad \mathrm{over\ SKUs\ whose\ neighbourhood\ contains}\ a"],
    "Net margin change: incremental margin minus discount subsidy plus effects on other SKUs", 19)
table(s, 0.6, 3.0, 12.1, [
    ["Component", "Sign", "Plain meaning"],
    ["Incremental units margin", "Gain", "Extra units of the promoted SKU, at the promotional margin"],
    ["Discount subsidy", "Loss", "Price cut given away on units that would have sold anyway"],
    ["Cannibalization", "Loss", "Margin lost on substitutes"],
    ["Halo", "Gain", "Margin gained on complements"],
    ["Residual spillover", "Either", "Small effects outside the graph"]], [3.2, 1.0, 7.9], 13, 0.45, True)
takeaway(s, "Computed for every posterior draw, so each component has an uncertainty range")

s = new_slide("Stage 6: approve only when the gain is probable")
formula(s, 0.6, 1.4, 12.1, "eq_rule", [r"P(\Delta\Pi > 0) = \frac{1}{S}\sum_{s=1}^{S} 1[\Delta\Pi^{(s)} > 0]"
                                       r"\ \geq\ \tau = 0.80"], "Approval rule", 22)
for i, (head, body, color) in enumerate((
        ("APPROVE", "At least 80% of posterior draws show a positive net margin change.", GREEN),
        ("REJECT", "Labelled CANNIBALIZATION TRAP. The stated reason is cannibalization or discount subsidy.", RED),
        ("False Winner", "Own units rise 15% or more while expected category margin falls.", AMBER))):
    x = 0.6 + i * 4.13
    card(s, x, 2.8, 3.85, 1.9)
    text(s, x + 0.25, 3.05, 3.4, 0.4, head, 20, color, True)
    text(s, x + 0.25, 3.6, 3.4, 1.0, body, 14)
bullets(s, 0.6, 5.0, 12.1, 1.2, [
    ("Ranking: ", "expected margin minus half its standard deviation, so uncertain promotions rank lower."),
    ("Duration: ", "weekly results are multiplied by weeks; stockpiling is not modelled."),
], 15)

# ------------------------------------------------------------------ 4 models and comparison
section("4. Models and comparison")
new_slide("4. Models and comparison", 2, "Three models, compared at every stage of the flow")

s = new_slide("Three models with increasing use of structure")
for i, (head, body, color) in enumerate((
        ("Single-SKU Poisson", ["One model per product", "Own price and controls only", "No cross effects",
                                "Point estimates"], "6E6A7A"),
        ("Unconstrained ridge", ["Log-linear, one per product", "Same graph neighbours", "Any sign allowed",
                                 "L2 penalty chosen on late training weeks"], AMBER),
        ("Sign-constrained Bayesian", ["All products fitted jointly", "Graph neighbours + low-rank residual",
                                       "Signs fixed by priors", "Posterior uncertainty"], VIOLET))):
    x = 0.6 + i * 4.13
    card(s, x, 1.4, 3.85, 4.6)
    text(s, x + 0.25, 1.65, 3.4, 0.8, head, 20, color, True)
    bullets(s, x + 0.25, 2.65, 3.4, 3.1, body, 15, 12)
takeaway(s, "SVI and NUTS are two ways to fit the Bayesian model, not separate models")

s = new_slide("Model comparison across the flow")
table(s, 0.6, 1.35, 12.1, [
    ["Stage", "Single-SKU Poisson", "Unconstrained ridge", "Sign-constrained Bayesian"],
    ["1 Data used", "Own sales and price", "Plus neighbour promotions", "Whole panel jointly"],
    ["2 Graph used", "No", "Yes", "Yes, plus residual term"],
    ["3 Sign accuracy, substitutes", "No cross effects", pct(REC["ridge"]["sub"]["sign_accuracy"], 1),
     pct(REC["bayesian"]["sub"]["sign_accuracy"], 1)],
    ["3 Sign accuracy, complements", "No cross effects", pct(REC["ridge"]["comp"]["sign_accuracy"], 1),
     pct(REC["bayesian"]["comp"]["sign_accuracy"], 1)],
    ["4 Holdout RMSE, all", f"{ACC['poisson']['all']['rmse']:.1f}", f"{ACC['ridge']['all']['rmse']:.1f}",
     f"{ACC['bayesian']['all']['rmse']:.1f}"],
    ["4 Holdout RMSE, co-promo", f"{co['poisson']:.1f}", f"{co['ridge']:.1f}", f"{co['bayesian']:.1f}"],
    ["5 Profit error (MAE)"] + [f"{DEC[m]['profit_mae']:.1f}" for m in ("poisson", "ridge", "bayesian")],
    ["5 Profit correlation"] + [f"{DEC[m]['profit_correlation']:.3f}" for m in ("poisson", "ridge", "bayesian")],
    ["6 Uncertainty for decision", "None", "None", "Probability of gain"],
    ["6 Approved: profitable / loss"] + [f"{DEC[m]['approved_profitable']} / {DEC[m]['approved_loss']}"
                                        for m in ("poisson", "ridge", "bayesian")],
    ["6 True margin of approvals"] + [f"{DEC[m]['true_profit_of_approved']:,.0f}"
                                      for m in ("poisson", "ridge", "bayesian")],
], [3.4, 2.7, 2.9, 3.1], 13, 0.41, True)

s = new_slide("Cross-effect recovery: fewer errors and no sign flips", subtitle="Scored against the true effects")
table(s, 0.6, 1.55, 12.1, [
    ["Model", "Effect", "R² all edges", "R² matched", "Correlation", "RMSE", "Sign accuracy", "Wrong signs"]] + [
    [name, "Substitute" if k == "sub" else "Complement", f"{REC[m][k]['r2']:.2f}", f"{REC[m][k]['r2_matched']:.2f}",
     f"{REC[m][k]['correlation_matched']:.2f}", f"{REC[m][k]['rmse']:.3f}", pct(REC[m][k]["sign_accuracy"], 1),
     f"{REC[m][k]['wrong_sign_count']} of {REC[m][k]['learned_edges']}"]
    for m, name, _ in MODELS[:2] for k in ("sub", "comp")], [3, 1.6, 1.4, 1.3, 1.3, 1, 1.4, 1.3], 13, 0.45, True)
bullets(s, 0.6, 4.15, 12.1, 2.1, [
    ("All edges ", "counts a missed or false edge as an error; matched edges are both true and learned."),
    ("Negative R² ", "means the estimates are worse than guessing the average effect."),
    ("Honest reading: ", "the Bayesian model is clearly better, yet single effects remain noisy."),
    ("Own-price elasticity: ", f"Bayesian R² {REPORT['beta_recovery']['r2']:.2f}, "
     f"RMSE {REPORT['beta_recovery']['rmse']:.3f}."),
], 15)

s = new_slide("Ridge puts many effects on the wrong side of zero")
picture(s, asset("plots/parameter_recovery_comparison.png", "recovery"), 0.6, 1.15, 12.1, 5.85,
        "Estimated against true cross effects for the Bayesian and ridge models")

s = new_slide("The strongest effects, with 90% intervals and the truth")
picture(s, asset("plots/posterior_cross_elasticity_forest.png", "forest"), 0.6, 1.15, 12.1, 5.85,
        "Forest plot of the largest cannibalization and halo effects")

s = new_slide("Campaign level: the Bayesian model is closest to true profit",
              subtitle=f"{CMP['campaigns']} campaigns: every SKU at 10, 20, 30 and 40% off")
names = [n for _, n, _ in MODELS]
bar_chart(s, 0.6, 1.5, 6.0, 4.0, names, [("Profit error", [DEC[m]["profit_mae"] for m, _, _ in MODELS])],
          "Profit error, MAE (lower is better)", colors=[VIOLET])
bar_chart(s, 6.8, 1.5, 5.9, 4.0, names,
          [("Sign agreement", [100 * DEC[m]["sign_agreement"] for m, _, _ in MODELS])],
          "Right sign of profit, % (higher is better)", colors=[GREEN])
takeaway(s, "Poisson ignores other products, so it cannot see halo or cannibalization")

s = new_slide("Decision level: what each model would have approved",
              subtitle=f"{CMP['truly_profitable']} of {CMP['campaigns']} campaigns are truly profitable, "
              f"worth {CMP['best_possible_profit']:,.0f} per week if all were chosen")
rows = [("Bayesian, P ≥ 0.80", "bayesian"), ("Bayesian, expected > 0", "bayesian_point"),
        ("Ridge, expected > 0", "ridge"), ("Poisson, expected > 0", "poisson")]
table(s, 0.6, 1.6, 12.1, [["Rule", "Approved", "Profitable", "Loss-making", "Missed", "True margin captured"]] + [
    [label, str(DEC[k]["approved"]), str(DEC[k]["approved_profitable"]), str(DEC[k]["approved_loss"]),
     str(DEC[k]["missed_profitable"]), f"{DEC[k]['true_profit_of_approved']:,.0f}"] for label, k in rows],
      [3.6, 1.6, 1.6, 1.8, 1.4, 2.6], 14, 0.45, True)
bar_chart(s, 0.6, 4.05, 12.1, 2.3, [r[0] for r in rows],
          [("True margin", [DEC[k]["true_profit_of_approved"] for _, k in rows])],
          "True weekly margin of the approved set", "#,##0", colors=[VIOLET])
takeaway(s, "The 80% threshold buys safety at the cost of profit; choose it as a business risk setting")

s = new_slide("Flow level: model estimates against truth",
              subtitle="Weekly net margin change for the eight scenarios")
bar_chart(s, 0.6, 1.45, 12.1, 3.0, [f["label"] for f in flows],
          [("Truth", [round(f["truth"]) for f in CMP["flows"]])] +
          [(name, [round(f[m]) for f in CMP["flows"]]) for m, name, _ in MODELS],
          "Net margin change by scenario", "0", colors=[INK] + [c for _, _, c in MODELS])
table(s, 0.6, 4.65, 12.1, [["Scenario", "Truth", "Bayesian", "Ridge", "Poisson"]] + [
    [f"{f['label']}: {f['title']}", f"{f['truth']:+.0f}", f"{f['bayesian']:+.0f}", f"{f['ridge']:+.0f}",
     f"{f['poisson']:+.0f}"] for f in CMP["flows"]], [7.7, 1.1, 1.1, 1.1, 1.1], 10, 0.24, True)

# ------------------------------------------------------------------ 5 metrics
section("5. Metrics")
new_slide("5. Metrics", 2, "Overall, flow level and stage level")
s = new_slide("How to read the metrics")
table(s, 0.6, 1.35, 12.1, [
    ["Level", "Stage", "Metric", "Good means"],
    ["Data", "1", "Promotion rate", "Enough promoted and unpromoted weeks"],
    ["Graph", "2", "Edge precision and recall, VIF", "True neighbours found, low inflation"],
    ["Model", "3", "R-hat, ESS, divergences", "Near 1.00, hundreds or more, zero"],
    ["Model", "3", "Sign accuracy, coefficient RMSE", "High and low"],
    ["Forecast", "4", "RMSE, MAE, WAPE", "Low, especially in co-promo weeks"],
    ["Simulation", "5", "Profit MAE and correlation", "Close to true campaign profit"],
    ["Decision", "6", "Approval precision, missed, margin captured", "Few losses, few misses, high margin"]],
      [1.8, 0.9, 4.6, 4.8], 14, 0.55, True)

overall = FLOWS["overall"]
for part, chunk in enumerate((overall[:11], overall[11:]), 1):
    s = new_slide(f"Overall metrics by stage ({part} of 2)",
                  subtitle="Stages 1 to 3" if part == 1 else "Stages 4 to 6, all 60 SKUs at their best depth")
    table(s, 0.6, 1.55, 12.1, [["Stage", "Metric", "Value"]] + chunk, [2.6, 6.2, 3.3], 13, 0.42)

s = new_slide("Flow level: verdict for each of the eight scenarios",
              subtitle="Scenarios are chosen from model estimates only; truth is used to check them")
table(s, 0.6, 1.55, 12.1, [["Flow", "Campaign", "Expected", "P(>0)", "Verdict", "Truth", "Agrees"]] + [
    [f["label"], f["title"], f"{f['result']['expected_net']:+.0f}", f"{f['result']['prob_positive']:.2f}",
     f["result"]["verdict"].split(" (")[0], f"{f['result']['true_net']:+.0f}",
     "yes" if f["result"]["correct"] else "no"] for f in flows], [1.3, 5.6, 1.1, 0.8, 1.1, 0.9, 0.8], 12, 0.45, True)
takeaway(s, f"All eight agree because they are the clearest cases; across all SKUs agreement is {overall[-1][2]}")

s = new_slide("Stage level: key metrics for every scenario", subtitle="Two values separated by a bar are the two SKUs")
spec = [("1 Promo weeks in training", 1, "promo weeks"), ("2 Substitutes / complements", 2, "substitutes / complements"),
        ("2 Neighbour precision / recall", 2, "precision / recall"), ("3 Elasticity (90%) vs truth", 3, "price elasticity"),
        ("3 Cross-effect MAE", 3, "Cross-effect MAE"), ("4 Bayesian RMSE/MAE/WAPE", 4, "Bayesian:"),
        ("4 Ridge RMSE/MAE/WAPE", 4, "Ridge:"), ("4 Poisson RMSE/MAE/WAPE", 4, "Poisson:"),
        ("5 Net margin (90%)", 5, "Net margin change"), ("6 P(gain)", 6, "P(net margin")]


def short(value):
    value = value.replace(" of 124", "").replace(" (threshold 0.80)", "")
    value = re.sub(r" \([^)]*to[^)]*\)", "", value)
    return value


for part, group in enumerate((flows[:4], flows[4:]), 1):
    if part == 2:
        s = new_slide("Stage level: key metrics for every scenario (2 of 2)",
                      subtitle="Two values separated by a bar are the two SKUs")
    table(s, 0.6, 1.55, 12.1, [["Stage metric"] + [f["label"] for f in group]] + [
        [label] + [short(stage_value(f, stage, key)) for f in group] for label, stage, key in spec],
          [3.0, 2.3, 2.3, 2.3, 2.3], 11, 0.47, True)

# ------------------------------------------------------------------ 6 workbench story
section("6. Workbench story")
new_slide("6. Workbench story", 2, "A category manager walks through the Streamlit app")
TOUR = [
    ("Start: can the model be trusted?", "tab1_executive_overview", (60, 235, 1540, 850),
     "Executive Overview: accuracy against baselines, sign-flip audit, GPU runtime"),
    ("Look up a product's rivals and partners", "tab2_dual_graph_explorer", (60, 240, 1540, 930),
     "Dual-Graph Explorer: substitutes and complements with intervals"),
    ("Test a campaign before committing to it", "tab3_promotion_simulator", (60, 240, 1540, 1000),
     "Promotion Simulator: pick up to 3 SKUs, depth and weeks; the verdict updates"),
    ("Rank the calendar and spot False Winners", "tab4_calendar_optimizer", (60, 390, 1540, 935),
     "Calendar Optimizer: every SKU ranked by risk-adjusted margin"),
    ("Volume lift is not the same as profit", "tab4_calendar_optimizer", (60, 950, 1540, 1420),
     "Calendar Optimizer: red points lift their own units but lose category margin"),
    ("Check the definitions behind a number", "tab5_model_theory", (60, 735, 1540, 1380),
     "Model Theory: rendered equations and parameter glossary"),
    ("Trace one decision through every stage", "tab6_end_to_end_flow", (60, 230, 1540, 870),
     "End-to-End Flow: stage metrics overall and per scenario"),
]
for n, (title, name, box, caption) in enumerate(TOUR, 1):
    s = new_slide(title)
    picture(s, asset(f"screenshots/{name}.png", f"{name}_{n}", box), 0.6, 1.2, 12.1, 5.25, caption)
    circle(s, 0.6, 6.58, 0.42, n)
    text(s, 1.15, 6.58, 10.8, 0.42, caption, 13, MUTED, anchor=MSO_ANCHOR.MIDDLE)
s = new_slide("Systems can call the same logic through the API")
picture(s, asset("screenshots/swagger_apidocs.png", "swagger", (0, 0, 1600, 760)), 0.6, 1.2, 12.1, 5.7,
        "Swagger UI listing the five REST endpoints")

# ------------------------------------------------------------------ 7 scenarios
section("7. Scenarios")
new_slide("7. Scenarios", 2, "Eight stories: two approvals, two cannibalization traps, two subsidy rejections, "
                             "two multi-SKU campaigns")
STORY = {
    "approve_1": ("A small snack promoted deeply", "Halo on its complement outweighs the subsidy.",
                  "Run it; monitor the complement's sales."),
    "approve_2": ("A second pretzel brand, same pattern", "Halo is again the source of the gain.",
                  "Run it, but not in the same week as the first."),
    "cannibal_1": ("A soda discount that looks harmless", "Rival sodas lose more margin than the extra units bring in.",
                   "Do not run; the lift is mostly switching."),
    "cannibal_2": ("A lager discount with the same trap", "Rival lagers lose more units than this one gains.",
                   "Do not run."),
    "subsidy_1": ("A discount paid to existing buyers", "Little extra volume, so the price cut is the main cost.",
                  "Do not run; demand responds too weakly."),
    "subsidy_2": ("A cheap-looking avocado offer", "The subsidy is larger than every gain.", "Do not run."),
    "multi_1": ("Two rival sodas on offer together", "Each takes from the other and from the rest of the shelf.",
                "Never pair direct substitutes."),
    "multi_2": ("A bundle of natural partners", "They lift each other, but two subsidies and lost rival sales cost more.",
                "Promote one side of a pair, not both."),
}
for f in flows:
    title, why, action = STORY[f["slug"]]
    res = f["result"]
    approved = res["verdict"] == "APPROVE"
    s = new_slide(f"{f['label']}: {title}")
    text(s, 0.6, 1.08, 7.6, 0.35, f["title"], 15, MUTED)
    text(s, 8.2, 1.08, 4.5, 0.35, f"{res['verdict'].split(' (')[0]} \u00b7 P(gain) = {res['prob_positive']:.2f}", 15,
         GREEN if approved else RED, True, PP_ALIGN.RIGHT)
    picture(s, asset(f"screenshots/flow_{f['slug']}_chart.png", f"chart_{f['slug']}", (0, 28, 1440, 431)),
            0.6, 1.45, 12.1, 3.35, f"Margin waterfall for {f['title']}")
    table(s, 0.6, 4.9, 12.1, [
        ["Stage", "1 Data", "2 Graph", "3 Model", "4 Forecast", "5 Simulation", "6 Decision"],
        ["Metric", "Promo weeks", "SKUs affected", "Cross-effect MAE", "RMSE Bayes / ridge", "Net margin / week",
         "True margin"],
        ["Value", short(stage_value(f, 1, "promo weeks")), stage_value(f, 2, "SKUs it can affect"),
         stage_value(f, 3, "Cross-effect MAE"),
         f"{stage_value(f, 4, 'Bayesian:').split(' /')[0]} / {stage_value(f, 4, 'Ridge:').split(' /')[0]}",
         f"{res['expected_net']:+.0f}", f"{res['true_net']:+.0f}"]], [1.2, 1.7, 1.7, 1.8, 2.1, 1.9, 1.3], 12, 0.34, True)
    card(s, 0.6, 6.05, 12.1, 0.9)
    for y, head, body, color in ((6.15, "Why", why, VIOLET), (6.55, "Action", action, GREEN if approved else RED)):
        text(s, 0.8, y, 0.9, 0.3, head, 14, color, True)
        text(s, 1.8, y, 10.6, 0.3, body, 14)
    s.notes_slide.notes_text_frame.text = "The action is an interpretation of the estimates, not a model output."

# ------------------------------------------------------------------ 8 conclusion
section("8. Conclusion")
new_slide("8. Conclusion", 2, "What to rely on, what not to, and what to do next")
s = new_slide("Limits of the current evidence")
bullets(s, 0.6, 1.4, 12.1, 4.9, [
    ("Synthetic data: ", "the generator matches the model's structure, which favours it. Real data will be harder."),
    ("Noisy single effects: ", "posterior uncertainty is nearly as large as the spread of true values."),
    ("False complement edges: ", f"precision is {pct(VIF['comp_edges']['precision'])}, so halo may be overstated."),
    ("Low-rank term: ", "contributes almost nothing on this data."),
    ("Not modelled: ", "stockpiling, pull-forward, competitor prices, store differences, price endogeneity."),
    ("Repeatability: ", "GPU training is not bit-exact; a promotion near the 0.80 threshold can flip."),
], 17, 16)
s = new_slide("Next steps")
for i, (head, body) in enumerate((
        ("Validate on real POS", "Re-run the model comparison on actual history and holdout promotions."),
        ("Tighten the graph", "Raise complement precision; review edges with category managers."),
        ("Set the risk threshold", "Agree the probability needed to approve, using margin-captured trade-offs."),
        ("Extend the model", "Store-level effects, stockpiling, and priors for new products with no history."))):
    y = 1.4 + i * 1.25
    card(s, 0.6, y, 12.1, 1.05)
    circle(s, 0.85, y + 0.25, 0.55, i + 1)
    text(s, 1.65, y + 0.16, 10.8, 0.35, head, 18, NAVY, True)
    text(s, 1.65, y + 0.6, 10.8, 0.35, body, 14, MUTED)

# ------------------------------------------------------------------ appendix
section("Appendix")
new_slide("Appendix", 2, "Formulas, configuration, glossary and abbreviations")
s = new_slide("A1. Graph neighbourhood formulas")
formula(s, 0.6, 1.35, 12.1, "eq_graph", [
    r"S_i = \{j \neq i : Subcat(i)=Subcat(j),\ \cos(e_i,e_j)>\tau_{sub},\ PMI(i,j)<\tau_{co}\}",
    r"C_i = \{k : Subcat(i)\neq Subcat(k),\ PMI(i,k)>\tau_{comp},\ Support(i,k)\geq s_{min}\}",
    r"PMI(i,k) = \log\,\frac{P(i\in B \wedge k\in B)}{P(i\in B)\,P(k\in B)}"], "Neighbourhood definitions", 20)
formula(s, 0.6, 4.3, 12.1, "eq_prior", [
    r"\gamma^{sub}_{ij}\sim -\mathrm{HalfNormal}(\sigma_s),\quad \gamma^{comp}_{ik}\sim \mathrm{HalfNormal}(\sigma_c)",
    r"\alpha_i\sim N(\mu_\alpha,\sigma_\alpha^2),\quad \beta_i\sim N(-1.5,0.8^2),\quad U,V\sim N(0,\sigma_r^2),"
    r"\quad \phi\sim \mathrm{Exp}(1)"], "Prior distributions", 20)
s = new_slide("A2. Configuration (configs/config.yaml)")
table(s, 0.6, 1.3, 12.1, [
    ["Group", "Setting", "Value"],
    ["Data", "Weeks / training weeks / baskets / reference depth", "156 / 124 / 60,000 / 0.25"],
    ["Graph", "Neighbours per type / cosine / PMI ceiling / PMI floor / support", "5 / 0.45 / 0.20 / 0.35 / 0.002"],
    ["Model", "Rank / prior sd of factors", "3 / 0.05"],
    ["Model", "SVI steps / NUTS warm-up / samples / chains", "6,000 / 800 / 800 / 4"],
    ["Business", "Approval probability / risk aversion / False Winner lift", "0.80 / 0.5 / 15%"],
    ["Business", "Candidate depths", "10%, 20%, 30%, 40%"],
    ["Serving", "API port / app port", "5065 / 8609"]], [1.8, 6.6, 3.7], 13, 0.45, True)
s = new_slide("A3. Parameter symbols")
table(s, 0.6, 1.25, 12.1, [
    ["Symbol", "Shape", "Meaning"],
    ["y_it, μ_it", "weeks × SKUs", "Units sold and expected units"], ["φ", "1", "Overdispersion of sales counts"],
    ["α_i", "SKUs", "Log baseline demand at regular price"], ["β_i", "SKUs", "Own-price elasticity"],
    ["S_i, C_i", "≤ 5 each", "Substitute and complement neighbourhoods"],
    ["γ_sub, γ_comp", "edges", "Cannibalization (≤ 0) and halo (≥ 0) effects"],
    ["Promo_jt", "weeks × SKUs", "Discount depth divided by 25%"],
    ["U, V, r", "SKUs × 3", "Residual factors and their rank"],
    ["M_outside", "SKUs × SKUs", "1 for pairs outside both neighbourhoods"],
    ["X_t, θ", "weeks × 4", "Trend, season, holiday and their coefficients"],
    ["σ_s, σ_c, σ_r", "1", "Prior scales"], ["ΔΠ_net", "draws", "Change in total category margin"],
    ["c_a, p_reg, p_promo", "SKUs", "Unit cost, regular and promotional price"],
    ["τ_prob", "1", "Required probability of a positive change"]], [2.8, 2.2, 7.1], 13, 0.36, True)

TERMS = [
    ("SKU", "One sellable product variant; the unit of analysis."),
    ("Subcategory", "Group of directly comparable products, such as salsa."),
    ("POS data", "Sales recorded at the checkout, here weekly units per SKU."),
    ("Basket", "Products bought together on one receipt."),
    ("Promotion", "A temporary price reduction."),
    ("Discount depth", "Price cut as a share of the regular price."),
    ("Co-promotion", "Related products promoted in the same week."),
    ("Substitute", "Product a shopper would buy instead of another."),
    ("Complement", "Product often bought together with another."),
    ("Cannibalization", "Sales a promotion takes from the retailer's other products."),
    ("Halo effect", "Extra sales of other products caused by a promotion."),
    ("Price elasticity", "Percentage change in units for a 1% change in price."),
    ("Cross effect", "Change in one product's demand caused by another's promotion."),
    ("Baseline demand", "Units expected without any promotion."),
    ("Incrementality", "Sales or margin that would not have happened otherwise."),
    ("Contribution margin", "Price minus unit cost, times units."),
    ("Discount subsidy", "Price cut paid on units that would have sold anyway."),
    ("Category margin", "Total margin over all related products, not just one."),
    ("False Winner", "Promotion that lifts its own units but loses category margin."),
    ("Trade-off threshold", "Confidence required before a promotion is approved."),
    ("Stockpiling", "Buying early during a promotion and buying less afterwards."),
    ("Collinearity", "Promotions that move together, making their effects hard to separate."),
    ("Holdout", "Weeks kept out of training to test forecasts."),
    ("Prior / posterior", "Belief before seeing data / after seeing data."),
    ("Credible interval", "Range holding the parameter with a stated probability."),
    ("Sign constraint", "Prior that fixes whether an effect is positive or negative."),
    ("Negative Binomial", "Count distribution allowing more spread than Poisson."),
    ("Low-rank factors", "Compact representation of many weak pairwise effects."),
]
for part, start in enumerate((0, 14), 1):
    s = new_slide(f"A4. Glossary of domain terms ({part} of 2)")
    table(s, 0.6, 1.25, 12.1, [["Term", "Meaning"]] + [list(t) for t in TERMS[start:start + 14]], [3, 9], 13, 0.37, True)
s = new_slide("A5. Abbreviations")
ABBR = [("API", "Application Programming Interface"), ("COGS", "Cost of Goods Sold"), ("CPU / GPU", "Central / Graphics Processing Unit"),
        ("CUDA", "NVIDIA GPU computing platform"), ("E2E", "End to End"), ("ESS", "Effective Sample Size"),
        ("GLM", "Generalised Linear Model"), ("HMC", "Hamiltonian Monte Carlo"), ("MAE", "Mean Absolute Error"),
        ("MCMC", "Markov Chain Monte Carlo"), ("NB2", "Negative Binomial, quadratic variance"),
        ("NUTS", "No-U-Turn Sampler"), ("PMI", "Pointwise Mutual Information"), ("POS", "Point of Sale"),
        ("R²", "Share of variation explained"), ("R-hat", "Chain agreement diagnostic"), ("REST", "Representational State Transfer"),
        ("RMSE", "Root Mean Squared Error"), ("ROI", "Return on Investment"), ("SKU", "Stock Keeping Unit"),
        ("SVD", "Singular Value Decomposition"), ("SVI", "Stochastic Variational Inference"),
        ("VIF", "Variance Inflation Factor"), ("WAPE", "Weighted Absolute Percentage Error")]
for x, chunk in ((0.6, ABBR[:12]), (6.75, ABBR[12:])):
    table(s, x, 1.25, 5.95, [["Short", "Stands for"]] + [list(a) for a in chunk], [1.5, 4.4], 13, 0.4, True)


# ------------------------------------------------------------------ table of contents, sections, save
def start_of(name):
    for label, slides in SECTIONS:
        if label == name:
            return list(prs.slides).index(slides[0]) + 1


entries = [(name, start_of(name)) for name, _ in SECTIONS if name != "Opening"]
table(toc, 0.6, 1.35, 12.1, [["Section", "What is inside", "Slide"]] + [[name, inside, str(page)] for (name, page), inside in zip(
    entries, ["Headline results, problem and approach", "Six stages, run order, documentation, serving",
              "Data, graph, model, forecast, simulation, decision", "Three models compared at every stage",
              "Overall, flow-level and stage-level tables", "Streamlit screenshots as a user journey",
              "Eight worked examples with charts and metrics", "Limits and next steps",
              "Formulas, settings, symbols, glossary, abbreviations"])], [3.6, 7.3, 1.2], 15, 0.5, True)


def write_sections():
    p14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
    pres = prs.part._element
    ids = dict(zip((s.slide_id for s in prs.slides), (s.slide_id for s in prs.slides)))
    ext_list = pres.find(qn("p:extLst"))
    if ext_list is None:
        ext_list = etree.SubElement(pres, qn("p:extLst"))
    ext = etree.SubElement(ext_list, qn("p:ext"), uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
    lst = etree.SubElement(ext, f"{{{p14}}}sectionLst", nsmap={"p14": p14})
    for name, slides in SECTIONS:
        node = etree.SubElement(lst, f"{{{p14}}}section", name=name, id="{" + str(uuid.uuid4()).upper() + "}")
        holder = etree.SubElement(node, f"{{{p14}}}sldIdLst")
        for slide in slides:
            etree.SubElement(holder, f"{{{p14}}}sldId", id=str(ids[slide.slide_id]))


write_sections()
prs.save(DECK)
print(f"{DECK} : {len(prs.slides)} slides, {len(SECTIONS)} sections")
