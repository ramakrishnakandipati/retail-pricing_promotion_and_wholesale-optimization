"""Build the end-to-end slide deck from the artifacts in outputs/.

Run from the project root after scripts/run_e2e.sh:   python presentation/build_deck.py
Needs python-pptx, Pillow, matplotlib and PyYAML. Every metric is read from outputs/; narration is written here.
"""
import json
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
HERE = ROOT / "presentation"
ASSETS = HERE / "assets"
DECK = HERE / "Conditional-Offer-Redemption_End-to-End.pptx"
ASSETS.mkdir(exist_ok=True)


def load(name):
    return json.loads((OUT / "metrics" / name).read_text(encoding="utf-8"))


CFG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
EVAL, FLOWS, CMP = load("evaluation_summary.json"), load("flow_examples.json"), load("model_comparison.json")
BASE, HURDLE_LOG, NL = load("baseline_metrics.json"), load("hurdle_training.json"), load("nested_logit_training.json")
OPT = load("optimization_results.json")
flows = {f["slug"]: f for f in FLOWS["flows"]}
H, O, B, G = EVAL["hurdle"], EVAL["overall"], EVAL["bundle"], CFG["guardrails"]

INK, NAVY, WHITE, MUTED = "14272B", "0E3B43", "FFFFFF", "55686C"
TEAL, GREEN, RED, AMBER, SOFT, LINE, GREY = "0F7C8C", "0B7A3B", "C62F35", "9A5B00", "EEF5F5", "CFDFE0", "AEB9BB"


def rgb(value):
    return RGBColor.from_string(value)


def minus(value):
    text_ = str(value)
    return ("\u2212" + text_[1:]) if text_.startswith("-") and len(text_) > 1 and text_[1] in "$0123456789" else text_


def pct(v, d=0):
    return f"{100 * v:.{d}f}%"


def money(v, d=2):
    return f"{'−' if v < 0 else ''}${abs(v):,.{d}f}"


# ------------------------------------------------------------------ theme and masters
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def set_theme():
    part = prs.slide_master.part.part_related_by(RT.THEME)
    theme = etree.fromstring(part.blob)
    colors = {"dk1": INK, "lt1": WHITE, "dk2": NAVY, "lt2": SOFT, "accent1": TEAL, "accent2": AMBER,
              "accent3": GREEN, "accent4": "D99A00", "accent5": "2F6FB3", "accent6": RED,
              "hlink": TEAL, "folHlink": NAVY}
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


def style(shape, size, color, bold=False, align=PP_ALIGN.LEFT):
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    lst = frame._txBody.find(qn("a:lstStyle"))
    for child in list(lst):
        lst.remove(child)
    level = etree.SubElement(lst, qn("a:lvl1pPr"), algn="ctr" if align == PP_ALIGN.CENTER else "l", marL="0",
                             indent="0")
    etree.SubElement(level, qn("a:buNone"))
    run = etree.SubElement(level, qn("a:defRPr"), sz=str(size * 100), b="1" if bold else "0")
    etree.SubElement(etree.SubElement(run, qn("a:solidFill")), qn("a:schemeClr"), val=color)


def setup_layouts():
    """Restyle three built-in layouts: cover (0), section divider (2) and title only (5)."""
    for master_shape in list(prs.slide_master.placeholders):
        kind = master_shape.placeholder_format.type
        if kind == PP_PLACEHOLDER.TITLE:
            place(master_shape, 0.6, 0.3, 12.1, 0.75)
    for index in (0, 2, 5):
        layout = prs.slide_layouts[index]
        ph = {p.placeholder_format.idx: p for p in layout.placeholders}
        if index == 5:
            place(ph[0], 0.6, 0.28, 12.1, 0.75)
            style(ph[0], 28, "tx2", True)
            continue
        fill = layout.background.fill
        fill.solid()
        fill.fore_color.theme_color = 3          # dk2
        place(ph[0], 0.9, 2.1, 11.5, 1.6)
        style(ph[0], 40 if index == 0 else 36, "bg1", True)
        place(ph[1], 0.9, 3.95, 11.5, 1.8)
        style(ph[1], 18, "bg2")


# ------------------------------------------------------------------ drawing helpers
SECTIONS = []


def section(name, description=None):
    SECTIONS.append((name, []))
    if description:
        new_slide(name, 2, description)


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
                run.text = chunk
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


def circle(slide, x, y, d, label, fill=TEAL, size=14):
    frame = card(slide, x, y, d, d, fill, MSO_SHAPE.OVAL).text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    run = frame.paragraphs[0].add_run()
    run.text = str(label)
    run.font.size, run.font.bold, run.font.color.rgb = Pt(size), True, rgb(WHITE)


def table(slide, x, y, w, rows, widths=None, size=12, row_h=0.32, bold_first=False, mark=None):
    """mark: index of a body row to emphasise (the model the project uses)."""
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
            cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else
                                           "CBE6E8" if r == mark else SOFT if r % 2 == 0 else WHITE)
            cell.text = minus(value)
            for run in cell.text_frame.paragraphs[0].runs:
                run.font.size = Pt(size)
                run.font.color.rgb = rgb(WHITE if r == 0 else INK)
                run.font.bold = r == 0 or r == mark or (bold_first and c == 0)


def stat(slide, x, y, w, value, label, color=TEAL, h=1.7):
    card(slide, x, y, w, h)
    text(slide, x + 0.1, y + 0.16, w - 0.2, 0.7, minus(value), 34, color, True, PP_ALIGN.CENTER)
    text(slide, x + 0.15, y + 0.92, w - 0.3, h - 0.98, label, 13, MUTED, align=PP_ALIGN.CENTER)


def takeaway(slide, content, y=6.45):
    card(slide, 0.6, y, 12.1, 0.55)
    text(slide, 0.8, y, 11.7, 0.55, content, 14, NAVY, True, anchor=MSO_ANCHOR.MIDDLE)


def picture(slide, path, x, y, w, h, alt, align_top=False):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2),
                                   Inches(y if align_top else y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt)


def asset(source, name, box=None, max_w=1800):
    with Image.open(OUT / source) as im:
        im = im.convert("RGB")
        if box:
            im = im.crop((box[0], box[1], min(box[2], im.width), min(box[3], im.height)))
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        path = ASSETS / f"{name}.png"
        im.save(path, optimize=True)
    return path


def flow_chart_crop(slug):
    """The chart inside a flow screenshot, located by its blue bars so that table heights do not matter."""
    with Image.open(OUT / "screenshots" / f"flow_{slug}.png") as im:
        pixels = np.asarray(im.convert("RGB")).astype(int)
    def rows_of_colour(colour):
        return np.where((np.abs(pixels - np.array(colour)).sum(axis=2) < 30).sum(axis=1) > 25)[0]
    blue = rows_of_colour((37, 125, 224))
    gray = rows_of_colour((185, 189, 197))
    rows = np.concatenate([blue, gray[(gray > blue.min() - 200) & (gray < blue.max() + 1)]])
    return asset(f"screenshots/flow_{slug}.png", f"chart_{slug}",
                 (0, max(rows.min() - 70, 0), pixels.shape[1], rows.max() + 82))


def equation(name, lines, size=18):
    """Render mathtext lines to a transparent PNG."""
    fig = plt.figure(figsize=(12, 0.62 * len(lines)))
    for i, line in enumerate(lines):
        fig.text(0.0, 1 - (i + 0.5) / len(lines), f"${line}$", fontsize=size, color="#" + INK, va="center")
    path = ASSETS / f"{name}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    with Image.open(path) as im:
        return path, im.width / 220, im.height / 220


def formula(slide, x, y, max_w, name, lines, alt, size=18):
    path, w, h = equation(name, lines, size)
    scale = min(1.0, max_w / w)
    picture(slide, path, x, y, w * scale, h * scale, alt)


def chart(slide, x, y, w, h, categories, series, title, fmt="0.00", colors=(TEAL, GREY), used=None):
    """Clustered columns; with one series, ``used`` highlights that category."""
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    graph = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h),
                                   data).chart
    graph.font.size, graph.font.color.rgb = Pt(12), rgb(INK)
    graph.has_title = True
    graph.chart_title.text_frame.text = title
    run = graph.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold = Pt(14), True
    graph.value_axis.has_major_gridlines = False
    graph.value_axis.visible = False
    graph.category_axis.format.line.color.rgb = rgb(LINE)
    graph.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    plot = graph.plots[0]
    plot.gap_width, plot.overlap = 60, -5
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i])
        s.invert_if_negative = False
    if used is not None:
        for i in range(len(categories)):
            point = plot.series[0].points[i]
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = rgb(TEAL if i == used else GREY)
        for node in plot.series[0]._element.findall(qn("c:dPt")):
            flag = node.find(qn("c:invertIfNegative"))
            if flag is None:
                flag = etree.Element(qn("c:invertIfNegative"))
                node.find(qn("c:idx")).addnext(flag)
            flag.set("val", "0")
    graph.has_legend = len(series) > 1
    if graph.has_legend:
        graph.legend.position, graph.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False


def used_row(rows, key="(used)"):
    return next(i for i, r in enumerate(rows) if key in r["model"])


def short(name):
    return name.replace(" (used)", "").replace(" (spec)", "")


def rows_of(flow, stage):
    return [[k, v] for k, v in flow["stages"][stage - 1]["metrics"]]


def metric(flow, stage, contains):
    return next((v for k, v in flow["stages"][stage - 1]["metrics"] if contains in k), "-")


STAGES = FLOWS["stages"]
QUESTIONS = ["Who gets which offer?", "What would they buy anyway?", "How far is the hurdle?",
             "Who will qualify, and by how much?", "Does it add margin?", "Launch or reject?"]

# ================================================================== opening
set_theme()
setup_layouts()
section("Opening")
new_slide("Conditional Offer Redemption Modeling", 0,
          "End-to-end flow, models, metrics and workbench scenarios\n"
          "Multi-tier spend, category basket and fixed-price bundle offers\n"
          "All results come from synthetic data with a known ground truth")
contents = new_slide("Table of contents")

# ================================================================== 1 summary
section("1. Summary", "The question, the answer and how far to trust it")
s = new_slide("Which conditional offers actually add margin?",
              subtitle="Three offer types, each with a condition the shopper has to meet")
for i, (head, body, color) in enumerate((
        ("Multi-tier spend", "Spend $40 get $1.50, spend $70 get $4, spend $100 get $8. Shoppers stretch their "
                             "basket to the next tier.", TEAL),
        ("Category basket", "Buy 4 household items, get a percentage off. The hurdle is counted in units and "
                            "takes more search effort.", AMBER),
        ("Fixed-price bundle", "Three related items for one price. Demand can grow, or shoppers who would have "
                               "bought them separately simply pay less.", GREEN))):
    x = 0.6 + i * 4.13
    card(s, x, 1.7, 3.85, 3.6)
    circle(s, x + 0.25, 1.95, 0.6, i + 1, color, 18)
    text(s, x + 0.25, 2.75, 3.4, 0.4, head, 20, NAVY, True)
    text(s, x + 0.25, 3.35, 3.35, 1.8, body, 15)
takeaway(s, "Decision question: does this offer add net gross margin after the reward is paid?", 5.8)

correct = sum(f["correct"] for f in FLOWS["flows"])
s = new_slide("The models rank offers well but overstate small gains", subtitle="Headline holdout results")
stat(s, 0.6, 1.6, 2.85, f"{H['auc']:.3f}", "Qualification AUC on unseen weeks")
stat(s, 3.68, 1.6, 2.85, pct(B["model"]["bcr"]), f"Bundle cannibalization ratio; truth {pct(B['true']['bcr'])}", GREEN)
stat(s, 6.76, 1.6, 2.85, money(O["delta_gm_model"]), "Margin per exposed shopper under the offers as run; "
     f"truth {money(O['delta_gm_true'])}", RED)
stat(s, 9.84, 1.6, 2.85, f"{correct} of {len(flows)}", "Worked examples where the margin sign matches truth", AMBER)
final = CMP["decision"][used_row(CMP["decision"])]
bullets(s, 0.6, 3.65, 12.1, 2.6, [
    ("Bundles can be trusted: ", "the nested logit recovers its generating parameters and the true margin."),
    ("Spend offers need a safety margin: ", f"incremental spend is {money(O['incremental_model'])} per trip in the "
     f"model and {money(O['incremental_true'])} in truth."),
    ("Choosing offers works: ", f"across {final['cases']} offer and segment pairs the decision rule is right "
     f"{pct(final['accuracy'])} of the time."),
    ("Not every model used is the best one: ", "boosted trees predict qualification more accurately than the hurdle "
     "network (section 4)."),
], 16)
takeaway(s, "Next step: validate on a live randomized test before acting on any margin close to zero")

# ================================================================== 2 end-to-end flow
section("2. End-to-end flow", "From transactions to a launch decision in six stages")
s = new_slide("Six stages from offer to decision", subtitle="High-level flow")
for i, (name, question) in enumerate(zip(STAGES, QUESTIONS)):
    x = 0.6 + i * 2.05
    card(s, x, 1.65, 1.8, 2.6)
    circle(s, x + 0.65, 1.85, 0.5, i + 1)
    text(s, x + 0.08, 2.5, 1.64, 0.75, name, 14, NAVY, True, PP_ALIGN.CENTER)
    text(s, x + 0.1, 3.35, 1.6, 0.7, question, 12, MUTED, align=PP_ALIGN.CENTER)
    if i < 5:
        card(s, x + 1.83, 2.82, 0.19, 0.24, LINE, MSO_SHAPE.RIGHT_ARROW)
bullets(s, 0.6, 4.65, 12.1, 1.6, [
    ("Stages 1 to 3 are facts and features: ", "data, the counterfactual basket, and the offer turned into numbers."),
    ("Stage 4 is where the two model families differ: ", "hurdle and bunching for spend and basket, nested logit "
     "for bundles."),
    ("Stages 5 and 6 are economics: ", "incremental margin, guardrails and a verdict."),
], 15)
takeaway(s, "Every later slide refers back to these six stage numbers")

s = new_slide("Two model paths share one decision rule", subtitle="Detailed flow")
for row, (label, steps, color) in enumerate((
        ("Spend and basket offers", ["Trips and offer terms", "XGBoost baseline (spend, units)",
                                     "Threshold distance, marginal rate, friction", "Hurdle network + bunching mixture",
                                     "Mover-based extra spend minus reward"], TEAL),
        ("Bundle offers", ["Bundle occasions and prices", "Choice without the bundle",
                           "Savings, PMI, price advantage", "Nested logit over 7 options",
                           "Margin with minus without, and BCR"], AMBER))):
    y = 1.55 + row * 2.0
    text(s, 0.6, y, 6, 0.35, label, 16, color, True)
    for i, step in enumerate(steps):
        x = 0.6 + i * 2.05
        card(s, x, y + 0.45, 1.8, 1.25)
        text(s, x + 0.1, y + 0.5, 1.6, 1.15, step, 13, INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        card(s, x + 1.83, y + 0.95, 0.19, 0.24, LINE, MSO_SHAPE.RIGHT_ARROW)
    circle(s, 10.95, y + 0.7, 0.75, "GM", color, 14)
card(s, 0.6, 5.7, 12.1, 0.55, NAVY)
text(s, 0.8, 5.7, 11.7, 0.55, f"Launch if margin > 0 and guardrails pass: organic subsidy \u2264 "
     f"{pct(G['tau_osr'])}, redemption \u2265 {pct(G['min_redemption'])}, cannibalization < 0.65", 14, WHITE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
takeaway(s, "The optimizer searches thresholds and rewards with the same economics and the same guardrails")

s = new_slide("Stage contract: inputs, outputs and code", subtitle="Who produces what")
table(s, 0.6, 1.55, 12.1, [
    ["Stage", "Input", "Output", "Code", "Main metric"],
    ["1 Offer and shoppers", "Config", "Shoppers, trips, bundle events", "data/synthetic_generator.py", "Row counts"],
    ["2 Baseline", "Control trips, history", "Spend and units without an offer", "models/baseline_estimator.py",
     "R\u00b2, MAE"],
    ["3 Offer decomposition", "Offer terms, baseline", "\u0394B, r_marg, H, \u0394P_B", "features/offer_decomposer.py",
     "Feature checks"],
    ["4 Response model", "Features, outcomes", "Probabilities and excess", "models/hurdle_bunching_net.py, "
     "nested_logit_bundle.py", "AUC, NLL"],
    ["5 Incrementality", "Predictions, costs", "\u0394GM, OSR, BCR", "serving.py, evaluation/metrics.py",
     "Error against truth"],
    ["6 Decision", "Economics, guardrails", "Verdict or best ladder", "flow.py, models/offer_optimizer.py",
     "Sign agreement"],
], [2.0, 1.9, 2.5, 3.6, 1.6], 12, 0.5, True)
takeaway(s, "All code lives in src/; all artifacts are written under outputs/")

s = new_slide("One command runs the whole pipeline", subtitle="scripts/run_e2e.sh under Linux or WSL2")
steps = [("Data", "src.data.synthetic_generator"), ("Baseline", "src.models.baseline_estimator"),
         ("Response models", "hurdle_bunching_net, nested_logit_bundle"), ("Optimizer", "src.models.offer_optimizer"),
         ("Evaluation", "metrics, visualizer, flow, model_comparison"), ("Tests", "pytest: maths, shapes, API"),
         ("Screenshots", "Playwright drives the API and app"), ("Documentation", "build_docs fills README")]
for i, (head, body) in enumerate(steps):
    x, y = 0.6 + (i % 2) * 6.15, 1.6 + (i // 2) * 1.15
    card(s, x, y, 5.95, 0.98)
    circle(s, x + 0.2, y + 0.23, 0.52, i + 1)
    text(s, x + 0.95, y + 0.14, 4.8, 0.35, head, 16, NAVY, True)
    text(s, x + 0.95, y + 0.54, 4.8, 0.32, body, 13, MUTED)
takeaway(s, "GPU is used when CUDA is present; otherwise the same code runs on CPU")

s = new_slide("One inference service feeds the API and the app", subtitle="Serving architecture")
for i, (head, body, color) in enumerate((
        ("Artifacts", "Checkpoints for baseline, hurdle net and nested logit\nShopper table and bundle catalog", MUTED),
        ("Service (serving.py)", "Loads once\nScores populations on GPU\nDecomposes, predicts, optimizes", TEAL),
        ("Flask API and Streamlit", "Swagger at /apidocs, port 5001\nSix-tab workbench, port 8502", GREEN))):
    x = 0.6 + i * 4.13
    card(s, x, 2.0, 3.6, 3.0)
    text(s, x + 0.2, 2.25, 3.2, 0.4, head, 18, color, True)
    text(s, x + 0.2, 2.95, 3.2, 1.9, body, 15)
    if i < 2:
        card(s, x + 3.7, 3.3, 0.33, 0.35, LINE, MSO_SHAPE.RIGHT_ARROW)
takeaway(s, "The app and the API cannot disagree, because neither contains model logic")

s = new_slide("Documentation at a glance", subtitle="Where to look, from high level to detail")
table(s, 0.6, 1.6, 12.1, [
    ["Document", "Level", "What it answers"],
    ["presentation/README.md", "High level", "End-to-end flow diagram and how to rebuild this deck"],
    ["README.md", "Overview", "Run steps, caveats, results, flows with stage metrics, screenshots"],
    ["ARCHITECTURE.md", "Design", "Component diagram and the formulas with parameter tables"],
    ["outputs/metrics/*.json", "Raw metrics", "Evaluation, flows, model comparison, optimizer frontiers"],
    ["http://127.0.0.1:5001/apidocs", "Interface", "Swagger UI for the REST endpoints"],
    ["Module docstrings in src/", "Code", "Design choices next to the implementation"],
], [3.8, 1.8, 6.5], 14, 0.55, True)

# ================================================================== 3 stage by stage
section("3. Stage by stage", "What happens in each stage, with its metrics")
data = CFG["data"]
s = new_slide("Stage 1: offers and shoppers", subtitle="Synthetic grocery data with randomized offers")
stat(s, 0.6, 1.6, 2.85, f"{data['n_shoppers']:,}", "Shoppers in four segments")
stat(s, 3.68, 1.6, 2.85, f"{data['n_trips']:,}", f"Trips over {data['n_days']} days")
stat(s, 6.76, 1.6, 2.85, f"{data['n_bundle_events']:,}", "Bundle choice occasions")
stat(s, 9.84, 1.6, 2.85, pct(data["control_share"]), "Trips held out from any offer (control)")
table(s, 0.6, 3.6, 12.1, [["Segment", "Share", "Typical basket", "Behaviour"]] + [
    [name, pct(v["share"]), money(v["spend"], 0), behaviour] for (name, v), behaviour in zip(
        CFG["segments"].items(), ["Stretches to reach a threshold and stops just above it",
                                  "Already clears most thresholds; rewards are pure subsidy",
                                  "Stretches when the deal is rich", "Values the named combination"])],
      [2.8, 0.8, 1.4, 5.0], 13, 0.42, True)
takeaway(s, f"Time split: days before {data['holdout_start_day']} train the models, later days are the holdout", 5.95)

s = new_slide("Stage 2: baseline, the basket without an offer", subtitle="GPU XGBoost trained on control trips")
table(s, 0.6, 1.6, 6.0, [["Target", "MAE", "R\u00b2", "Bias"],
                         ["Spend ($)", f"{BASE['spend']['mae']:.2f}", f"{BASE['spend']['r2']:.3f}",
                          f"{BASE['spend']['bias']:.3f}"],
                         ["Category units", f"{BASE['units']['mae']:.2f}", f"{BASE['units']['r2']:.3f}",
                          f"{BASE['units']['bias']:.3f}"]], [2.2, 1, 1, 1], 14, 0.45, True)
bullets(s, 0.6, 3.3, 6.0, 2.9, [
    ("Why it matters: ", "threshold distance, organic subsidy and incremental spend are all measured against it."),
    ("Leakage guard: ", "control trips only, pre-period features, out-of-fold predictions."),
    ("Read the error: ", "the basket of a single trip is noisy, so thresholds are treated as probabilities."),
], 15)
picture(s, asset("feature_visualizations/baseline_feature_importance.png", "feature_importance"), 6.95, 1.6, 5.75,
        4.6, "Baseline feature importance: historical mean spend dominates")
takeaway(s, "Historical mean spend carries most of the signal")

s = new_slide("Stage 3: decompose the offer into comparable numbers",
              subtitle="The same four quantities describe any hurdle")
formula(s, 0.6, 1.7, 5.6, "eq_decompose", [
    r"\Delta B_{u,m}=\max(0,\ T_m-\hat{B}^0_{u,t})", r"r_{marg}=R_m\,/\,(\Delta B_{u,m}+\epsilon)",
    r"H_m=w_1 I_{multi}+w_2 I_{sku}+w_3\ln(1+T_{units})",
    r"\Delta P_B=(\Sigma_{k\in B}P_k-P_{bundle})\,(1+PMI(B))"], "Offer decomposition formulas", 17)
table(s, 6.55, 1.7, 6.15, [["Symbol", "Meaning"], ["\u0394B", "Extra spend or units needed to reach the tier"],
                           ["r_marg", "Reward per dollar of that extra spend"],
                           ["H", "Effort: several categories, exact items, unit count"],
                           ["\u0394P_B", "Bundle saving, scaled by how often the items go together"]], [1, 4], 13,
      0.42, True)
picture(s, asset("feature_visualizations/threshold_distance_heatmap.png", "distance_heatmap"), 0.6, 4.1, 12.1, 2.25,
        "Mean threshold distance by segment and threshold")
takeaway(s, "A tiny distance gives a huge marginal rate: that is a shopper who is paid for doing nothing new")

s = new_slide("Stage 4a: hurdle and bunching model", subtitle="Spend and basket offers")
formula(s, 0.6, 1.65, 6.2, "eq_hurdle", [
    r"P(B\geq T_m)=1-(1-P^0_m)\,(1-\sigma(f_\theta(x,\eta_u)))",
    r"E=B-T_m\ \sim\ \pi\,HalfNormal(\sigma_0)+(1-\pi)\,Gamma(\alpha,\beta)"], "Hurdle and bunching formulas", 17)
table(s, 0.6, 3.3, 6.2, [["Holdout metric", "Value"], ["AUC", f"{H['auc']:.3f}"], ["Brier score", f"{H['brier']:.3f}"],
                         ["Bunching calibration error", pct(H["bce"], 2)],
                         ["Trips just above threshold, predicted / observed",
                          f"{pct(H['window_share_predicted'], 1)} / {pct(H['window_share_observed'], 1)}"],
                         ["Excess spend MAE", f"{H['excess_mae']:.2f}"]], [4, 1.6], 12, 0.32, True)
formula(s, 7.1, 1.65, 5.6, "eq_bce", [r"BCE=|P_{model}(B\in[T,1.05T])-P_{obs}|"], "Bunching calibration error", 17)
bullets(s, 7.1, 2.35, 5.6, 2.0, [("Part 1: ", "does the shopper reach the tier? A monotone network."),
                                ("Part 2: ", "how far above it? A spike at the line plus a long tail.")], 14)
takeaway(s, "One network decides whether the tier is reached, the mixture decides by how much")

s = new_slide("Stage 4a: bunching in the data and in the model", subtitle="Spend around the first threshold")
picture(s, asset("plots/threshold_bunching_histogram.png", "bunching_hist", max_w=2600), 0.6, 1.55, 12.1, 4.6,
        "Spend distribution around thresholds, control against offer")
takeaway(s, "Offers move mass from just below the threshold to just above it, and the model reproduces the spike")

s = new_slide("Stage 4b: nested logit bundle model", subtitle="Items bought separately against bundles, or nothing")
formula(s, 0.6, 1.65, 6.2, "eq_logit", [
    r"V_{u,B}=\Sigma_{k\in B}\alpha_{u,k}+\delta-\beta_u P_{bundle}-\gamma\,I_{unwanted}",
    r"I_{u,N}=\ln\Sigma_{j\in N}\exp(V_{u,j}/\lambda_N)",
    r"P_u(B)=\frac{e^{V_{u,B}/\lambda_B}}{e^{I_{u,B}}}\cdot\frac{e^{\lambda_B I_{u,B}}}{1+e^{\lambda_A I_{u,A}}+e^{\lambda_B I_{u,B}}}"],
    "Nested logit formulas", 17)
rec = B["parameter_recovery"]
table(s, 7.0, 1.65, 5.7, [["Parameter", "Truth", "Estimated"]] + [
    [label, f"{rec[key]['true']:.2f}", f"{rec[key]['estimated']:.3f}"] for key, label in (
        ("lambda_a", "\u03bb, separate items"), ("lambda_b", "\u03bb, bundles"), ("gamma_friction", "Unwanted-item penalty"),
        ("beta[Budget Stretchers]", "\u03b2, Budget Stretchers"), ("delta[Convenience Combo Buyers]",
                                                                  "\u03b4, Combo Buyers"))],
      [3, 1, 1.2], 12, 0.33, True)
picture(s, asset("plots/nested_logit_substitution.png", "substitution"), 0.6, 3.75, 12.1, 2.6,
        "Choice shares and cannibalization by bundle price")
takeaway(s, f"Holdout negative log likelihood {NL['holdout_nll']:.4f}; parameters come back close to the truth")

s = new_slide("Stage 5: incrementality and guardrails", subtitle="Turning predictions into money")
formula(s, 0.6, 1.65, 6.4, "eq_margin", [
    r"\Delta GM=E[(B-\hat{B}^0)\,\bar{m}]-P_{qual}\,R_m",
    r"OSR=\Sigma\,I(\hat{B}^0\geq T)\,P\,R\ /\ \Sigma\,P\,R",
    r"BCR=-\Delta Q_{alacarte}\,/\,\Delta Q_{bundle}",
    r"BCE=|P_{model}(B\in[T,1.05T])-P_{obs}|"], "Incrementality and guardrail formulas", 18)
table(s, 7.2, 1.65, 5.5, [["Guardrail", "Limit"], ["Organic subsidy rate", f"\u2264 {pct(G['tau_osr'])}"],
                          ["Cannibalization ratio", "< 0.65"], ["Redemption", f"\u2265 {pct(G['min_redemption'])}"],
                          ["Reward rate", f"{pct(G['min_reward_rate'])} to {pct(G['max_reward_rate'])}"]], [3, 2], 14,
      0.45, True)
bullets(s, 0.6, 4.35, 12.1, 1.9, [
    ("OSR: ", "share of reward money paid to shoppers who would have cleared the threshold anyway."),
    ("BCR: ", "1 means the bundle only moves existing purchases; 0 means all of it is new demand."),
    ("Extra spend: ", "counted only for shoppers the offer actually moves, not for everyone who redeems."),
], 15)
takeaway(s, "A redemption rate is not success: margin after reward is")

s = new_slide("Stage 6: decision and optimizer", subtitle="Search thresholds and rewards on the GPU")
best = [o for o in OPT if o["offer_type"] == "spend" and o["segment"]]
table(s, 0.6, 1.55, 12.1, [["Segment", "Tiers", "Best ladder (spend \u2192 reward)", "Model \u0394GM", "OSR",
                             "Redemption"]] + [
    [o["segment"], str(o["n_tiers"]), ", ".join(f"${t['threshold']:.0f}\u2192${t['reward']:.2f}"
                                                for t in o["best"]["tiers"]),
     money(o["best"]["delta_gm"]), pct(o["best"]["osr"]), pct(o["best"]["redemption"])] for o in best],
      [2.6, 0.6, 3.9, 1.1, 0.8, 1.1], 12, 0.4, True)
everyone = next(o for o in OPT if o["offer_type"] == "spend" and not o["segment"] and o["n_tiers"] == 1)
bullets(s, 0.6, 5.35, 12.1, 0.9, [
    ("One offer for everyone, single tier: ", f"{everyone['recommendation']}."),
    ("Read with care: ", "rewards sit at the 2% lower limit, the edge of what the training data covers."),
], 14, 4)
takeaway(s, "Target by segment; test the chosen ladder before rolling it out")

# ================================================================== 4 models
section("4. Models and comparisons", "Each model against simpler alternatives on the same holdout")
s = new_slide("Model inventory", subtitle="Five fitted or computed components plus the optimizer")
table(s, 0.6, 1.55, 12.1, [
    ["Component", "Type", "Predicts", "Stage"],
    ["Baseline estimator", "Gradient-boosted trees (XGBoost)", "Spend and units without an offer", "2"],
    ["Qualification network", "Monotone neural network with shopper embedding", "Chance of clearing each tier", "4"],
    ["Bunching mixture", "HalfNormal + Gamma mixture density", "How far above the threshold", "4"],
    ["Nested logit", "Discrete choice, maximum likelihood", "Which option the shopper picks", "4"],
    ["Mover-based estimator", "Economic calculation on model outputs", "Extra spend caused by the offer", "5"],
    ["Offer optimizer", "Batched grid search with refinement", "Best thresholds and rewards", "6"],
], [2.8, 4.6, 3.6, 0.7], 14, 0.55, True)
takeaway(s, "The highlighted rows on the next slides are the models the project uses")

cmp_base = CMP["baseline"]
s = new_slide("Stage 2 comparison: baseline", subtitle="Spend on holdout control trips")
chart(s, 0.6, 1.55, 6.2, 3.9, [short(r["model"]) for r in cmp_base], [("MAE ($)", [r["mae"] for r in cmp_base])],
      "Mean absolute error, $ (lower is better)", used=used_row(cmp_base))
table(s, 7.1, 1.9, 5.6, [["Model", "MAE", "RMSE", "R\u00b2", "Bias"]] + [
    [short(r["model"]), f"{r['mae']:.2f}", f"{r['rmse']:.2f}", f"{r['r2']:.3f}", f"{r['bias']:.2f}"]
    for r in cmp_base], [3, 1, 1, 1, 1], 12, 0.45, mark=used_row(cmp_base) + 1)
takeaway(s, "XGBoost barely beats a shopper's own historical average on error; its gain is that it is unbiased")

q = CMP["qualification"]
s = new_slide("Stage 4 comparison: will the shopper qualify?", subtitle="Holdout tier rows")
table(s, 0.6, 1.55, 12.1, [["Model", "AUC", "Brier", "Log loss", "Calibration error", "Reward violations"]] + [
    [r["model"].replace(" (used)", ""), f"{r['auc']:.3f}", f"{r['brier']:.3f}", f"{r['log_loss']:.3f}",
     pct(r["calibration_error"], 1), pct(r["reward_violations"], 1)] for r in q], [4, 1, 1, 1, 1.6, 1.6], 13, 0.42,
      mark=used_row(q) + 1)
chart(s, 0.6, 4.25, 12.1, 2.1, [short(r["model"]) for r in q], [("Brier", [r["brier"] for r in q])],
      "Brier score (lower is better)", "0.000", used=used_row(q))
takeaway(s, "Trees and logistic regression are more accurate. The network is used because more reward never "
         "lowers its probability")

bn = CMP["bunching"]
s = new_slide("Stage 4 comparison: how far above the threshold?", subtitle="Spend hurdles on the holdout")
chart(s, 0.6, 1.55, 6.2, 3.9, ["Segment average", "Single Gamma", "Mixture (used)"],
      [("Excess MAE ($)", [r["excess_mae"] for r in bn])], "Error in excess spend, $ (lower is better)",
      used=used_row(bn))
table(s, 7.1, 1.9, 5.6, [["Model", "Just above: predicted", "Observed"]] + [
    [n, pct(r["window_predicted"], 1), pct(r["window_observed"], 1)]
    for n, r in zip(["Segment average", "Single Gamma", "Mixture"], bn)], [2.4, 2, 1.2], 13, 0.45,
      mark=used_row(bn) + 1)
takeaway(s, "The mixture predicts the amount best; a segment average matches the share above the threshold "
         "more closely")

ch = CMP["choice"]
s = new_slide("Stage 4 comparison: bundle choice", subtitle="Held-out bundle occasions")
table(s, 0.6, 1.55, 12.1, [["Model", "Neg. log likelihood", "Bundle share predicted", "Observed", "BCR",
                             "\u0394GM per shopper"]] + [
    [r["model"].replace(" (used)", ""), f"{r['nll']:.4f}", pct(r["bundle_share_predicted"], 1),
     pct(r["bundle_share_observed"], 1), "-" if r["bcr"] is None else f"{r['bcr']:.3f}",
     "-" if r["delta_gm"] is None else money(r["delta_gm"], 4)] for r in ch], [3, 1.6, 1.8, 1.1, 0.9, 1.5], 13,
      0.45, mark=used_row(ch) + 1)
chart(s, 0.6, 4.05, 12.1, 2.25, [short(r["model"]) for r in ch], [("NLL", [r["nll"] for r in ch])],
      "Negative log likelihood (lower is better)", "0.0000", used=used_row(ch))
takeaway(s, "Nesting helps a little over a plain logit and lands on the true model's likelihood")

inc = CMP["incrementality"]
names = ["Redeemers minus baseline", "Exposed minus baseline", "Mover-based (used)", "Control difference"]
s = new_slide("Stage 5 comparison: extra spend caused by the offer",
              subtitle="Spend-threshold offers, dollars per exposed holdout trip")
chart(s, 0.6, 1.55, 12.1, 3.5, names, [("Estimate", [r["estimate"] for r in inc]),
                                       ("Truth", [r["truth"] for r in inc])], "Estimate against truth, $")
table(s, 0.6, 5.15, 12.1, [["Method"] + names, ["Error ($)"] + [f"{r['error']:+.2f}" for r in inc]],
      [1.6, 2.4, 2.4, 2.4, 2.4], 13, 0.42, True)
takeaway(s, "Exposed-minus-baseline is closer in aggregate than the method used; the latter is what can score "
         "an offer not yet run")

dec = CMP["decision"]
s = new_slide("Stage 6 comparison: decision rules",
              subtitle=f"{dec[0]['cases']} offer and segment pairs, scored with the true margin")
table(s, 0.6, 1.55, 12.1, [["Rule", "Launched", "Accuracy", "Launches that gain", "True margin, summed"]] + [
    [r["model"].replace(" (used)", ""), str(r["launched"]), pct(r["accuracy"]), pct(r["precision"]),
     money(r["true_margin"])] for r in dec], [4.6, 1.2, 1.2, 2, 2.2], 13, 0.45, mark=used_row(dec) + 1)
chart(s, 0.6, 4.45, 12.1, 1.9, ["Launch all", "Uptake \u2265 25%", "Margin > 0", "Margin + guardrails", "Perfect"],
      [("True margin", [r["true_margin"] for r in dec])], "True margin captured, $ per shopper summed over pairs",
      "0.0", used=used_row(dec))
takeaway(s, "Launching on redemption rate is worse than launching everything; the model margin is what helps")

s = new_slide("Which model wins at each stage", subtitle="Summary of the comparisons")
table(s, 0.6, 1.55, 12.1, [
    ["Stage", "Used", "Best on accuracy", "Verdict on the choice"],
    ["2 Baseline", "XGBoost", "XGBoost (narrowly)", "Keep"],
    ["4 Qualification", "Hurdle net with floor", "XGBoost classifier", "Kept for reward monotonicity; accuracy gap"],
    ["4 Excess", "Mixture", "Mixture (amount), segment average (share)", "Keep"],
    ["4 Bundle choice", "Nested logit", "Nested logit", "Keep"],
    ["5 Extra spend", "Mover-based", "Exposed minus baseline", "Improve: overstates the effect"],
    ["6 Decision", "Margin + guardrails", "Margin > 0 alone (accuracy)", "Keep: more precise, more margin"],
], [2.2, 2.6, 3.6, 3.7], 14, 0.55, True)
takeaway(s, "Two open items: a more accurate monotone classifier, and a less biased incrementality estimate")

# ================================================================== 5 metrics
section("5. Metrics", "Overall, segment, offer type, flow and stage level")
s = new_slide("Overall metrics by stage", subtitle="Whole holdout")
rows = [[str(r[k]) for k in r] for r in FLOWS["overall"]] if isinstance(FLOWS["overall"][0], dict) else FLOWS["overall"]
table(s, 0.6, 1.5, 12.1, [["Stage", "Metric", "Value"]] + rows, [2.8, 5.3, 4.0], 13, min(0.4, 5.3 / (len(rows) + 1)), True)

for title, key, subtitle in (("Metrics by shopper segment", "by_segment", "Spend and basket offers as run"),
                             ("Metrics by offer type", "by_offer_type", "Spend and basket offers as run")):
    s = new_slide(title, subtitle=subtitle)
    group = EVAL[key]
    labels = [n.replace("_", " ") for n in group]
    chart(s, 0.6, 1.5, 12.1, 2.7, labels, [("Model", [v["delta_gm_model"] for v in group.values()]),
                                          ("Truth", [v["delta_gm_true"] for v in group.values()])],
          "Margin per exposed trip, $")
    table(s, 0.6, 4.35, 12.1, [["Group", "Trips", "Redemption", "OSR model", "OSR truth", "Extra model", "Extra truth"]] + [
        [n.replace("_", " "), f"{v['trips']:,}", pct(v["redemption_rate"]), pct(v["osr_model"]), pct(v["osr_true"]),
         f"{v['incremental_model']:.2f}", f"{v['incremental_true']:.2f}"] for n, v in group.items()],
          [3.2, 1.2, 1.3, 1.3, 1.3, 1.3, 1.3], 12, 0.36, True)
    takeaway(s, "Model and truth agree on the ordering; the model is consistently a little optimistic")

ordered = FLOWS["flows"]
short_names = ["Multi-tier 1", "Multi-tier 2", "Basket 1", "Basket 2", "Bundle 1", "Bundle 2"]
s = new_slide("Flow-level metrics", subtitle="Six worked examples, model against truth")
chart(s, 0.6, 1.5, 12.1, 2.7, short_names, [("Model", [f["result"]["expected"] for f in ordered]),
                                           ("Truth", [f["result"]["true"] for f in ordered])],
      "Net margin per shopper, $")
table(s, 0.6, 4.35, 12.1, [["Example", "Offer", "Verdict", "Model", "Truth", "Sign right"]] + [
    [n, f["title"].split(": ", 1)[1], f["verdict"], money(f["result"]["expected"], 3), money(f["result"]["true"], 3),
     "yes" if f["correct"] else "NO"] for n, f in zip(short_names, ordered)], [1.4, 6.2, 1, 1, 1, 0.9], 11, 0.3, True)
takeaway(s, "Both wrong calls are small positive margins that are slightly negative in truth")

s = new_slide("Stage-level metrics: spend and basket flows", subtitle="The same stages, four offers")
hurdle_flows = ordered[:4]
table(s, 0.6, 1.5, 12.1, [["Stage and metric"] + short_names[:4]] + [
    ["1 Segment"] + [metric(f, 1, "Segment") for f in hurdle_flows],
    ["2 Baseline"] + [metric(f, 2, "Mean predicted") for f in hurdle_flows],
    ["2 Segment MAE"] + [metric(f, 2, "Segment MAE") for f in hurdle_flows],
    ["3 Tier 1 distance"] + [metric(f, 3, "Tier 1: threshold") for f in hurdle_flows],
    ["3 Already qualify"] + [metric(f, 3, "Tier 1: already") for f in hurdle_flows],
    ["4 P(qualify) with / without"] + [metric(f, 4, "Tier 1: P(qualify)") for f in hurdle_flows],
    ["4 Holdout AUC / Brier"] + [metric(f, 4, "Holdout AUC") for f in hurdle_flows],
    ["5 Extra per shopper"] + [metric(f, 5, "Extra") for f in hurdle_flows],
    ["5 Reward cost"] + [metric(f, 5, "Expected reward") for f in hurdle_flows],
    ["5 Net margin"] + [metric(f, 5, "Net incremental") for f in hurdle_flows],
    ["5 OSR indicator / prob."] + [metric(f, 5, "Organic subsidy") for f in hurdle_flows],
    ["6 Verdict"] + [f["verdict"] for f in hurdle_flows],
], [3, 2.2, 2.2, 2.2, 2.2], 13, 0.37, True)
takeaway(s, "A high share already qualifying predicts rejection: the reward is paid for nothing")

s = new_slide("Stage-level metrics: bundle flows", subtitle="Same six stages, choice model")
pair = ordered[4:]
table(s, 0.6, 1.5, 12.1, [["Stage and metric", "Bundle 1", "Bundle 2"]] + [
    [label] + [metric(f, stage, key) for f in pair] for label, stage, key in (
        ("1 Offer", 1, "Offer"), ("2 Buy nothing without bundle", 2, "Buy nothing"),
        ("2 Buy all three separately", 2, "all three"), ("3 List savings", 3, "List savings"),
        ("3 PMI", 3, "PMI"), ("4 P(bundle) duo / trio", 4, "P(bundle)"),
        ("5 Bundle units per shopper", 5, "Units sold"), ("5 Change in separate units", 5, "Change in"),
        ("5 Cannibalization ratio", 5, "Cannibalization"), ("5 Net margin", 5, "Net incremental"))]
      + [["6 Verdict"] + [f["verdict"] for f in pair]], [3.4, 4.3, 4.4], 13, 0.4, True)
takeaway(s, "Bundle 2 loses because most buyers already bought all three, so the discount is given away")

# ================================================================== 6 workbench story
section("6. Workbench story", "An analyst's path through the app, tab by tab")
TABS = [
    ("Tab 1: how healthy is the programme?", "tab1_executive_overview.png", (60, 140, 1540, 680), [
        ("Ask: ", "are the models calibrated and are offers earning?"),
        ("See: ", f"calibration error {pct(H['bce'], 2)}, organic subsidy {pct(O['osr_model'])}, margin "
                  f"{money(O['delta_gm_model'])} per exposed shopper."),
        ("Do: ", "do not repeat the current mix; redesign thresholds.")]),
    ("Tab 2: what does this offer ask of each segment?", "tab2_offer_decomposer.png", (60, 140, 1540, 1080), [
        ("Ask: ", "how far is each segment from $60 and $90?"),
        ("See: ", "Organic Heavy Buyers are almost there already; others need $17 to $52 more."),
        ("Do: ", "keep that ladder away from Organic Heavy Buyers.")]),
    ("Tab 3: will shoppers stretch?", "tab3_bunching_simulator.png", (60, 140, 1540, 900), [
        ("Ask: ", "what happens to Budget Stretchers' baskets?"),
        ("See: ", "a spike just above $60; 20.6 points more trips qualify."),
        ("Do: ", "launch candidate: low organic subsidy and positive margin.")]),
    ("Tab 4: does the bundle grow demand?", "tab4_bundle_lab.png", (60, 140, 1540, 930), [
        ("Ask: ", "how much of Game Night is cannibalized?"),
        ("See: ", "ratio 0.42, and margin turns positive above about $5.90."),
        ("Do: ", "price where margin is positive, not where uptake is highest.")]),
    ("Tab 5: what is the best ladder?", "tab5_offer_optimizer.png", (60, 120, 1540, 860), [
        ("Ask: ", "which threshold and reward maximize margin under the subsidy limit?"),
        ("See: ", "1,000 candidates; the frontier shows margin against subsidy."),
        ("Do: ", "take the best feasible point to a live test.")]),
    ("Tab 6: from offer to verdict", "tab6_end_to_end_flow.png", (60, 140, 1540, 1000), [
        ("Ask: ", "can each verdict be traced and checked?"),
        ("See: ", "metrics by stage and six examples with model and true margin."),
        ("Do: ", "review the misses before trusting similar calls.")]),
]
for i, (title, source, box, items) in enumerate(TABS, 1):
    s = new_slide(title, subtitle="Streamlit workbench")
    picture(s, asset(f"screenshots/{source}", f"tab{i}", box), 0.6, 1.55, 8.4, 4.75, title)
    card(s, 9.25, 1.55, 3.45, 4.75)
    bullets(s, 9.45, 1.8, 3.1, 4.4, items, 16, 18)

# ================================================================== 7 scenarios
section("7. Scenarios", "Six offers told as stories: the screenshot, then the stage metrics")
STORIES = {
    "multi_tier_1": ("A three-tier ladder for Budget Stretchers",
                     "Most already clear tier 1; the offer lifts tier 1 from 54% to 76% in the model.",
                     "Launch by the model, a slight loss in truth: the true stretch is smaller than estimated.",
                     "Test against a control before rollout."),
    "multi_tier_2": ("Spend $60 get $9 for Organic Heavy Buyers",
                     "97.5% already qualify, so the $9 goes to spend that happens anyway.",
                     "Rejected, and truth agrees almost to the cent.", "Raise the threshold or drop the segment."),
    "basket_1": ("A 2% reward on 4 household items",
                 "A small, cheap push that lifts qualification by about 5 points.",
                 "Launch by the model on 8 cents; truth is a 3 cent loss.", "Treat as break-even, not as a win."),
    "basket_2": ("25% off household items for Organic Heavy Buyers",
                 "Generous discount to shoppers who already buy more than the hurdle.",
                 "Rejected, and truth agrees.", "Do not use deep discounts on organic qualifiers."),
    "bundle_1": ("Clean Home trio for Organic Heavy Buyers",
                 "Few buy all three today, so the bundle creates new purchases.",
                 "Launch; cannibalization is low and truth agrees.", "Launch and monitor the ratio."),
    "bundle_2": ("Pasta Dinner trio for Organic Heavy Buyers",
                 "More than a third already buy all three separately.",
                 "Rejected: the discount mostly reprices existing demand.", "Offer it to segments that do not yet "
                 "buy the combination."),
}
for number, (label, f) in enumerate(zip(short_names, ordered), 1):
    head, situation, outcome, action = STORIES[f["slug"]]
    s = new_slide(f"Scenario {number}: {head}", subtitle=f["title"])
    color = RED if f["verdict"] == "REJECT" else (GREEN if f["correct"] else AMBER)
    card(s, 0.6, 1.55, 12.1, 0.55, color)
    text(s, 0.8, 1.55, 11.7, 0.55, f"{f['verdict']}  \u00b7  model {money(f['result']['expected'], 3)}  \u00b7  truth "
         f"{money(f['result']['true'], 3)}  \u00b7  {'same sign' if f['correct'] else 'the model is wrong here'}", 16,
         WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
    picture(s, flow_chart_crop(f["slug"]), 0.6, 2.3, 8.4, 2.55, f"{head}: chart from the End-to-End Flow tab", True)
    if f["slug"].startswith("bundle"):
        figures = [(metric(f, 5, "Units sold"), "Bundle units per shopper"),
                   (metric(f, 5, "Change in"), "Change in separate units"),
                   (metric(f, 5, "Cannibalization"), "Cannibalization ratio")]
    else:
        figures = [(metric(f, 3, "Tier 1: already"), "Already qualify without the offer"),
                   (metric(f, 5, "Margin on extra"), "Margin on extra spend"),
                   (metric(f, 5, "Expected reward"), "Reward cost per shopper")]
    for i, (value, label_) in enumerate(figures):
        stat(s, 0.6 + i * 2.85, 4.95, 2.7, value, label_, color, 1.35)
    card(s, 9.25, 2.3, 3.45, 4.0)
    bullets(s, 9.45, 2.5, 3.1, 3.7, [("Situation: ", situation), ("Result: ", outcome), ("Action: ", action)], 14, 12)

    s = new_slide(f"Scenario {number}: stage metrics", subtitle=f"{label}: all six stages")
    for column, stages in enumerate(((1, 2, 3), (4, 5, 6))):
        rows = [["Metric", "Value"]]
        for stage in stages:
            keep = rows_of(f, stage)
            if stage == 1:
                keep = [r for r in keep if r[0] not in ("Shoppers scored",)][:3]
            if stage == 3:
                keep = [r for r in keep if "median marginal" not in r[0]][:5]
            if stage == 4:
                keep = [r for r in keep if "Fitted" not in r[0]][:6]
            if stage == 6:
                keep = [r for r in keep if r[0] in ("Verdict", "Reason") or r[0].startswith("Guardrail")]
            rows.append([f"{stage}. {STAGES[stage - 1]}", ""])
            rows += keep
        x = 0.6 + column * 6.15
        table(s, x, 1.5, 5.95, rows, [3.3, 2.65], 11, min(0.3, 5.4 / len(rows)))
        shape = s.shapes[-1].table
        for r, row in enumerate(rows):
            if r and row[1] == "":
                shape.cell(r, 0).merge(shape.cell(r, 1))
                cell = shape.cell(r, 0)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb("CBE6E8")
                cell.text_frame.paragraphs[0].runs[0].font.bold = True

# ================================================================== 8 limits
section("8. Limits and next steps", "What not to conclude, and what to do next")
s = new_slide("Read these before trusting the numbers")
bullets(s, 0.6, 1.4, 12.1, 4.8, [
    ("Synthetic data: ", "results show the method recovers a known truth, not how real shoppers behave."),
    ("Optimism: ", "extra spend is overstated, so small positive margins can be losses."),
    ("Probabilities: ", "mid-range qualification probabilities run high."),
    ("Accuracy gap: ", "the monotone network is less accurate than unconstrained trees."),
    ("Edge of data: ", "optimized rewards sit at the 2% lower limit; some best ladders start at the $25 floor."),
    ("Bundle price advantage: ", "can exceed the bundle price for strongly co-purchased items; it is descriptive."),
    ("Specified OSR understates subsidy: ", "the probabilistic version is reported beside it."),
], 17, 12)
s = new_slide("Next steps")
for i, (head, body) in enumerate((
        ("Run a randomized test", "Hold out a control group for any spend or basket offer the model approves."),
        ("Reduce the bias", "Blend the mover estimate with exposed-minus-baseline where an offer has history."),
        ("Improve qualification", "Try monotone boosted trees to close the accuracy gap without losing monotonicity."),
        ("Use real data", "Re-fit on POS history and repeat the comparisons before commercial use."))):
    y = 1.45 + i * 1.2
    card(s, 0.6, y, 12.1, 1.0)
    circle(s, 0.85, y + 0.22, 0.56, i + 1)
    text(s, 1.65, y + 0.12, 10.8, 0.35, head, 18, NAVY, True)
    text(s, 1.65, y + 0.55, 10.8, 0.35, body, 14, INK)

# ================================================================== appendix
section("Appendix", "Configuration, interfaces, departures and diagnostics")
s = new_slide("A1. Configuration", subtitle="config/config.yaml")
table(s, 0.6, 1.5, 12.1, [["Area", "Setting"],
                          ["Seed", str(CFG["seed"])],
                          ["Baseline", ", ".join(f"{k} {v}" for k, v in CFG["baseline"].items())],
                          ["Hurdle network", ", ".join(f"{k} {v}" for k, v in CFG["hurdle"].items())],
                          ["Nested logit", ", ".join(f"{k} {v}" for k, v in CFG["nested_logit"].items())],
                          ["Economics", ", ".join(f"{k} {v}" for k, v in CFG["economics"].items())],
                          ["Guardrails", ", ".join(f"{k} {v}" for k, v in G.items())],
                          ["Optimizer", ", ".join(f"{k} {v}" for k, v in CFG["optimizer"].items())]], [2.2, 9.9], 13,
      0.55, True)

s = new_slide("A2. REST endpoints", subtitle="Flask with Flasgger, Swagger UI at /apidocs")
table(s, 0.6, 1.55, 12.1, [["Method and path", "Returns"], ["GET /health", "Status, device and loaded models"],
                           ["POST /api/v1/decompose-offer", "Threshold distance, marginal rate, complexity, advantage"],
                           ["POST /api/v1/predict-hurdle", "Qualification, bunching, expansion, OSR, margin"],
                           ["POST /api/v1/predict-bundle", "Choice shares, inclusive values, cannibalization"],
                           ["POST /api/v1/optimize-offer", "Best thresholds and rewards under an OSR limit"]], [4.5, 7.6],
      14, 0.55, True)
s = new_slide("A2. Swagger UI", subtitle="The endpoints as shown at /apidocs")
picture(s, asset("screenshots/swagger_apidocs.png", "swagger", (0, 0, 4000, 900)), 0.6, 1.5, 12.1, 5.1, "Swagger UI")

s = new_slide("A3. Departures from the specification", subtitle="Each is deliberate and documented")
table(s, 0.6, 1.5, 12.1, [["Topic", "Change", "Reason"],
                          ["BCR formula", "\u2212\u0394Q_separate / \u0394Q_bundle", "The original divides by zero at "
                                                                              "pure cannibalization"],
                          ["Nested logit", "No-purchase option added", "Without it, demand cannot grow"],
                          ["Shopper tastes", "Segment and affinity terms", "Per shopper and item is not estimable"],
                          ["Qualification", "No-offer probability floor", "An offer cannot lower ordinary chances"],
                          ["Extra spend", "Counted for moved shoppers", "Redeemers include those who did nothing new"],
                          ["OSR", "Probabilistic version added", "The indicator form understates subsidy"]],
      [2.3, 3.9, 5.9], 13, 0.55, True)

s = new_slide("A4. Calibration and margin frontier")
picture(s, asset("plots/hurdle_calibration_curve.png", "calibration"), 0.6, 1.3, 5.95, 5.0, "Calibration curve")
picture(s, asset("plots/margin_vs_osr_frontier.png", "frontier"), 6.75, 1.3, 5.95, 5.0,
        "Best margin under each subsidy limit by segment")

s = new_slide("A5. Offer features")
picture(s, asset("feature_visualizations/hurdle_complexity_heatmap.png", "complexity"), 0.6, 1.4, 5.0, 4.8,
        "Hurdle complexity score")
picture(s, asset("feature_visualizations/marginal_discount_curve.png", "discount_curve"), 5.8, 1.4, 6.9, 4.8,
        "Marginal discount rate")

s = new_slide("A6. Reproduce", subtitle="From the project root")
table(s, 0.6, 1.6, 12.1, [["Step", "Command"], ["Full pipeline", "bash scripts/run_e2e.sh"],
                          ["Model comparison only", "python -m src.model_comparison"],
                          ["Tests", "python -m pytest tests"],
                          ["API", "python -m src.api.app"],
                          ["Workbench", "streamlit run src/ui/streamlit_app.py --server.port 8502"],
                          ["This deck", "python presentation/build_deck.py"]], [3, 9.1], 14, 0.55, True)

# ================================================================== glossary
section("Glossary", "Abbreviations and domain terms")
ABBR = [("AOV", "Average order value", "Mean money spent per basket"),
        ("AUC", "Area under the ROC curve", "How well a model ranks qualifiers above non-qualifiers; 1 is perfect"),
        ("BCE", "Bunching calibration error", "Gap between predicted and observed share just above the threshold"),
        ("BCR", "Bundle cannibalization ratio", "Separate-item units lost per unit sold in a bundle"),
        ("GM", "Gross margin", "Selling price minus cost of goods"),
        ("\u0394GM", "Incremental gross margin", "Extra margin caused by the offer, after reward"),
        ("OSR", "Organic subsidy rate", "Share of reward money paid for behaviour that would happen anyway"),
        ("PMI", "Pointwise mutual information", "How much more often items are bought together than by chance"),
        ("SKU", "Stock keeping unit", "One sellable item"),
        ("POS", "Point of sale", "Till transaction data"),
        ("MDN", "Mixture density network", "Network that predicts a full probability distribution"),
        ("NLL", "Negative log likelihood", "Fit of predicted probabilities to choices; lower is better"),
        ("MAE / RMSE", "Mean absolute / root mean squared error", "Typical size of a prediction error"),
        ("R\u00b2", "Coefficient of determination", "Share of variation the model explains"),
        ("API", "Application programming interface", "Programmatic access to the models"),
        ("GPU / CUDA", "Graphics processor / its compute platform", "Hardware used for training and search"),
        ("SHAP", "Shapley additive explanations", "Contribution of each feature to a prediction"),
        ("XGBoost", "Extreme gradient boosting", "Tree ensemble used for the baseline")]
for part in range(2):
    s = new_slide(f"Abbreviations ({part + 1} of 2)")
    table(s, 0.6, 1.4, 12.1, [["Term", "Stands for", "Meaning"]] +
          [list(r) for r in ABBR[part * 9:part * 9 + 9]], [1.7, 3.8, 6.6], 13, 0.45, True)
TERMS = {
    "Domain terms: offers and behaviour": [
        ("Conditional offer", "A reward paid only if the shopper meets a condition."),
        ("Hurdle / threshold", "The spend or unit count that unlocks the reward."),
        ("Multi-tier offer", "Several thresholds with rising rewards; the highest reached is paid."),
        ("Category basket offer", "A discount for buying a number of items in one category."),
        ("Fixed-price bundle", "A set of items sold together for one price."),
        ("Redemption", "The shopper meets the condition and receives the reward."),
        ("Bunching", "Baskets piling up just above a threshold."),
        ("Organic qualifier", "A shopper who would clear the threshold without any offer."),
        ("Stretch", "Extra spend a shopper adds to reach a threshold.")],
    "Domain terms: economics and method": [
        ("Baseline", "What the shopper would buy with no offer."),
        ("Incrementality", "The part of sales caused by the offer."),
        ("Cannibalization", "A promotion taking sales from products or prices already being paid."),
        ("Category expansion", "Demand that did not exist without the offer."),
        ("Marginal discount rate", "Reward divided by the extra spend needed to earn it."),
        ("Price sensitivity", "How strongly a higher price reduces the chance of buying."),
        ("Nest / inclusive value", "A group of similar options, and how attractive the group is as a whole."),
        ("Control group", "Shoppers deliberately shown no offer, used as the comparison."),
        ("Holdout", "Later data kept back to test the models."),
        ("Synthetic truth", "The generating rules of the simulated data, used to check estimates.")],
}
for title, terms in TERMS.items():
    s = new_slide(title)
    table(s, 0.6, 1.35, 12.1, [["Term", "High-level definition"]] + [list(t) for t in terms], [3.2, 8.9], 14,
          min(0.48, 5.4 / (len(terms) + 1)), True)

# ------------------------------------------------------------------ table of contents (needs final numbering)
slides = list(prs.slides)
entries = [(name, slides.index(items[0]) + 1, items) for name, items in SECTIONS if name != "Opening"]
for i, (name, first, items) in enumerate(entries):
    y = 1.35 + i * 0.56
    card(contents, 0.6, y, 12.1, 0.47)
    text(contents, 0.85, y, 4.6, 0.47, name, 16, NAVY, True, anchor=MSO_ANCHOR.MIDDLE)
    topic = [sl.shapes.title.text for sl in items[1:]]
    summary = {"7. Scenarios": "Six offer stories with screenshots and stage metrics",
               "6. Workbench story": "Six app tabs as an analyst's journey"}.get(
        name, "; ".join(t.split(":")[0] for t in topic[:3]))
    text(contents, 5.0, y, 6.6, 0.47, summary if len(summary) <= 80 else summary[:77].rsplit(" ", 1)[0] + "...", 12,
         MUTED, anchor=MSO_ANCHOR.MIDDLE)
    link = text(contents, 11.7, y, 0.8, 0.47, str(first), 16, TEAL, True, PP_ALIGN.RIGHT, MSO_ANCHOR.MIDDLE)
    link.click_action.target_slide = items[0]

# ------------------------------------------------------------------ PowerPoint sections
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
root = prs.part._element
ext_list = root.find(qn("p:extLst"))
if ext_list is None:
    ext_list = etree.SubElement(root, qn("p:extLst"))
ext = etree.SubElement(ext_list, qn("p:ext"), uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
lst = etree.SubElement(ext, f"{{{P14}}}sectionLst", nsmap={"p14": P14})
ids = {slide.slide_id for slide in slides}
for name, items in SECTIONS:
    node = etree.SubElement(lst, f"{{{P14}}}section", name=name, id="{" + str(uuid.uuid4()).upper() + "}")
    members = etree.SubElement(node, f"{{{P14}}}sldIdLst")
    for slide in items:
        assert slide.slide_id in ids
        etree.SubElement(members, f"{{{P14}}}sldId", id=str(slide.slide_id))
for slide in slides:
    for shape in list(slide.placeholders):
        if not shape.has_text_frame or not shape.text_frame.text:
            shape._element.getparent().remove(shape._element)

prs.save(DECK)
print(f"saved {DECK.name}: {len(slides)} slides")
