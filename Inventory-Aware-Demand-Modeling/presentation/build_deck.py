"""Build the end-to-end slide deck from the artifacts in outputs/.

Run from the project root after run_e2e.sh and collect_metrics.py:

    python presentation/build_deck.py

Needs python-pptx, Pillow, lxml, matplotlib and pandas. Every metric is read
from outputs/; the narrative text is written here.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from lxml import etree
from PIL import Image, ImageChops
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
HERE = ROOT / "presentation"
ASSETS = HERE / "assets"
DECK = HERE / "Inventory-Aware-Pricing_End-to-End.pptx"
ASSETS.mkdir(exist_ok=True)


def load(name):
    return json.loads((OUT / "metrics" / name).read_text(encoding="utf-8"))


SUMMARY, FLOWS, CMP = load("benchmark_summary.json"), load("flow_examples.json"), load("model_comparison.json")
CFG = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
PRIMARY = SUMMARY["primary_regime"]
SCORES = SUMMARY["regimes"][PRIMARY]["models"]
REGIMES = list(SUMMARY["regimes"])

NAVY, INK, MUTED, BLUE, ORANGE, GREEN, SOFT, LINE, WHITE = (
    "102A43", "191919", "5F6C7B", "257DE0", "F47230", "00896B", "EEF3F9", "CBD6E2", "FFFFFF")
MODELS = ["naive_xgb", "drop_oos_xgb", "uncensored_poisson", "censored_poisson", "censored_negbin", "oracle"]
NAMES = {"naive_xgb": "Naive XGBoost", "drop_oos_xgb": "Drop-OOS XGBoost", "uncensored_poisson": "Uncensored Poisson",
         "censored_poisson": "Censored Poisson", "censored_negbin": "Censored NegBin", "oracle": "Oracle"}
COLORS = {"naive_xgb": "F47230", "drop_oos_xgb": "F2A600", "uncensored_poisson": "6A4CE2",
          "censored_poisson": "00B894", "censored_negbin": "257DE0", "oracle": "666666"}
STAGES = FLOWS["stages"]


def rgb(value):
    return RGBColor.from_string(value)


# ------------------------------------------------------------------ theme and primitives
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def set_theme():
    part = prs.slide_master.part.part_related_by(RT.THEME)
    theme = etree.fromstring(part.blob)
    colors = {"dk1": INK, "lt1": WHITE, "dk2": NAVY, "lt2": SOFT, "accent1": BLUE, "accent2": ORANGE,
              "accent3": "00B894", "accent4": "F2A600", "accent5": "6A4CE2", "accent6": "C62F35",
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


set_theme()
TITLE_ONLY, BLANK = prs.slide_layouts[5], prs.slide_layouts[6]
SECTIONS = []  # (title, summary, slide, [slide titles])


def text(slide, x, y, w, h, content, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, space=6, italic=False, font=None):
    """Text box; `content` is a string or a list, where (head, body) tuples bold the head."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = anchor
    for i, item in enumerate(content if isinstance(content, list) else [content]):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        if bullets:
            props = para._p.get_or_add_pPr()
            props.set("marL", "228600")
            props.set("indent", "-228600")
            etree.SubElement(props, qn("a:buFont"), typeface="Arial")
            etree.SubElement(props, qn("a:buChar"), char="•")
        runs = [(f"{item[0]}: ", True), (item[1], False)] if isinstance(item, tuple) else [(item, bold)]
        for value, strong in runs:
            run = para.add_run()
            run.text = value
            run.font.size, run.font.bold, run.font.italic = Pt(size), strong, italic
            run.font.color.rgb = rgb(color)
            if font:
                run.font.name = font
    return box


def rect(slide, x, y, w, h, fill=SOFT, line=None, shape=MSO_SHAPE.RECTANGLE):
    box = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = rgb(fill)
    if line:
        box.line.color.rgb = rgb(line)
    else:
        box.line.fill.background()
    box.shadow.inherit = False
    return box


def label(shape, value, size=14, color=INK, bold=False):
    frame = shape.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0.08)
    frame.text = value
    for para in frame.paragraphs:
        para.alignment = PP_ALIGN.CENTER
        for run in para.runs:
            run.font.size, run.font.bold = Pt(size), bold
            run.font.color.rgb = rgb(color)


def footer(slide):
    """Slide number as a live field, bottom right."""
    box = text(slide, 12.3, 7.08, 0.65, 0.25, "", size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    para = box.text_frame.paragraphs[0]
    for child in list(para._p):
        if child.tag != qn("a:pPr"):
            para._p.remove(child)
    field = etree.SubElement(para._p, qn("a:fld"), id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}", type="slidenum")
    etree.SubElement(field, qn("a:rPr"), lang="en-US", sz="1100")
    etree.SubElement(field, qn("a:t")).text = str(len(prs.slides))


def new_slide(title, subtitle=None, notes=None):
    slide = prs.slides.add_slide(TITLE_ONLY)
    holder = slide.shapes.title
    holder.left, holder.top, holder.width, holder.height = Inches(0.5), Inches(0.28), Inches(12.33), Inches(0.65)
    frame = holder.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = 0
    frame.text = title
    para = frame.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    para.runs[0].font.size, para.runs[0].font.bold = Pt(28), True
    para.runs[0].font.color.rgb = rgb(NAVY)
    if subtitle:
        text(slide, 0.5, 0.98, 12.33, 0.35, subtitle, size=15, color=MUTED)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    footer(slide)
    if SECTIONS:
        SECTIONS[-1][3].append(title)
    return slide


def divider(title, summary):
    slide = prs.slides.add_slide(BLANK)
    rect(slide, 0, 0, 13.333, 7.5, fill=NAVY)
    number = len(SECTIONS) + 1
    text(slide, 0.9, 2.0, 3, 0.9, f"{number:02d}", size=54, color="7FB6F5", bold=True, font="Cambria")
    text(slide, 0.9, 3.0, 11.5, 0.9, title, size=40, color=WHITE, bold=True, font="Cambria")
    text(slide, 0.9, 4.15, 10.5, 1.2, summary, size=18, color="D6E4F5")
    SECTIONS.append((title, summary, slide, []))


def table(slide, x, y, w, rows, widths=None, size=13, row_h=0.36, highlight=(), first_bold=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    grid = shape.table
    style = shape._element.graphic.graphicData.tbl
    style.tblPr.set("bandRow", "0")
    widths = widths or [1] * len(rows[0])
    for column, share in zip(grid.columns, widths):
        column.width = Emu(int(Inches(w) * share / sum(widths)))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = grid.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if r == 0 else "DCEAFB" if r in highlight else SOFT if r % 2 == 0 else WHITE)
            cell.text = str(value)
            for run in cell.text_frame.paragraphs[0].runs:
                run.font.size = Pt(size)
                run.font.bold = r == 0 or (first_bold and c == 0)
                run.font.color.rgb = rgb(WHITE if r == 0 else INK)
    return shape


def chart(slide, x, y, w, h, categories, series, title, fmt="#,##0", colors=None, legend=False,
          labels=True, horizontal=False, per_point=None, kind=None):
    """Native clustered bar or line chart. `series` is [(name, values)]."""
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, [float(v) for v in values])
    kind = kind or (XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED)
    frame = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data)
    frame.name = title
    plot_chart = frame.chart
    plot_chart.has_title = True
    plot_chart.chart_title.text_frame.text = title
    run = plot_chart.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold, run.font.color.rgb = Pt(14), True, rgb(NAVY)
    plot_chart.font.size, plot_chart.font.color.rgb = Pt(11), rgb(MUTED)
    plot_chart.has_legend = legend
    if legend:
        plot_chart.legend.position, plot_chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    axis = plot_chart.value_axis
    axis.has_major_gridlines = True
    axis.major_gridlines.format.line.color.rgb = rgb("E3E8EF")
    axis.tick_labels.number_format, axis.tick_labels.number_format_is_linked = fmt, False
    axis.format.line.fill.background()
    if horizontal:
        plot_chart.category_axis.reverse_order = True
        axis.visible = False
        axis.has_major_gridlines = False
    plot_chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    palette = colors or [BLUE, ORANGE, "00B894", "6A4CE2", "F2A600", "666666"]
    is_line = kind == XL_CHART_TYPE.LINE
    for i, series_obj in enumerate(plot_chart.plots[0].series):
        color = rgb(palette[i % len(palette)])
        if is_line:
            series_obj.format.line.color.rgb, series_obj.format.line.width = color, Pt(2)
            series_obj.smooth = False
            series_obj.marker.style = None
        else:
            series_obj.format.fill.solid()
            series_obj.format.fill.fore_color.rgb = color
            series_obj.invert_if_negative = False
    if per_point:
        for point, value in enumerate(per_point):
            mark = plot_chart.plots[0].series[0].points[point].format.fill
            mark.solid()
            mark.fore_color.rgb = rgb(value)
        for dpt in plot_chart.plots[0].series[0]._element.findall(qn("c:dPt")):
            flag = dpt.find(qn("c:invertIfNegative"))
            if flag is None:
                flag = etree.Element(qn("c:invertIfNegative"))
                dpt.find(qn("c:idx")).addnext(flag)
            flag.set("val", "0")
    if not is_line:
        plot_chart.plots[0].gap_width = 60
        plot_chart.plots[0].overlap = -5
        if labels:
            plot = plot_chart.plots[0]
            plot.has_data_labels = True
            plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
            plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
            plot.data_labels.font.size, plot.data_labels.font.color.rgb = Pt(11), rgb(INK)
    return plot_chart


def model_bars(slide, x, y, w, h, values, title, fmt="0.0", models=MODELS):
    """One horizontal bar per model, colored the same way everywhere."""
    return chart(slide, x, y, w, h, [NAMES[m] for m in models], [("value", [values[m] for m in models])],
                 title, fmt=fmt, horizontal=True, per_point=[COLORS[m] for m in models])


def picture(slide, path, x, y, w, h, alt):
    """Fit an image inside the box, centred, keeping its aspect ratio."""
    with Image.open(path) as image:
        ratio = image.width / image.height
    width, height = (w, w / ratio) if w / h < ratio else (h * ratio, h)
    shape = slide.shapes.add_picture(str(path), Inches(x + (w - width) / 2), Inches(y + (h - height) / 2),
                                     Inches(width), Inches(height))
    shape._element.nvPicPr.cNvPr.set("descr", alt)
    return shape


def crop(source, name, box):
    """Crop a screenshot (left, top, right, bottom in its own pixels) and trim white margins."""
    with Image.open(source) as image:
        part = image.convert("RGB").crop(box)
    diff = ImageChops.difference(part, Image.new("RGB", part.size, (255, 255, 255))).getbbox()
    if diff:
        part = part.crop((max(diff[0] - 10, 0), max(diff[1] - 10, 0),
                          min(diff[2] + 10, part.width), min(diff[3] + 10, part.height)))
    path = ASSETS / f"{name}.png"
    part.save(path, optimize=True)
    return path


def equation(name, lines, size=20):
    path = ASSETS / f"eq_{name}.png"
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, "\n".join(f"${line}$" for line in lines), fontsize=size, color="#191919", linespacing=2.0)
    fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    return path


def takeaway(slide, message, y=6.4, h=0.55):
    box = rect(slide, 0.5, y, 12.33, h, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    label(box, message, size=15, color=WHITE, bold=True)


def cards(slide, items, x, y, w, h, gap=0.25, value_size=34):
    """Stat callouts: [(value, caption, color)]."""
    each = (w - gap * (len(items) - 1)) / len(items)
    for i, (value, caption, color) in enumerate(items):
        left = x + i * (each + gap)
        rect(slide, left, y, each, h, fill=SOFT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(slide, left + 0.1, y + 0.08, each - 0.2, h * 0.55, value, size=value_size, color=color, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font="Cambria")
        text(slide, left + 0.1, y + h * 0.62, each - 0.2, h * 0.36, caption, size=13, color=MUTED, align=PP_ALIGN.CENTER)


def blocks(slide, items, x, y, w, h, columns=2, gap=0.25, head_size=16, body_size=13):
    """Grid of tinted panels: [(head, body, color)]."""
    rows = (len(items) + columns - 1) // columns
    cw, ch = (w - gap * (columns - 1)) / columns, (h - gap * (rows - 1)) / rows
    for i, (head, body, color) in enumerate(items):
        left, top = x + (i % columns) * (cw + gap), y + (i // columns) * (ch + gap)
        rect(slide, left, top, cw, ch, fill=SOFT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        dot = rect(slide, left + 0.18, top + 0.18, 0.36, 0.36, fill=color, shape=MSO_SHAPE.OVAL)
        label(dot, str(i + 1), size=12, color=WHITE, bold=True)
        text(slide, left + 0.68, top + 0.18, cw - 0.85, 0.4, head, size=head_size, color=NAVY, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
        text(slide, left + 0.2, top + 0.68, cw - 0.4, ch - 0.78, body, size=body_size, space=3)


def pipeline(slide, y, headlines, h=1.35, current=None, x=0.5, w=12.33):
    """The six stages as chevrons with one line of detail under each."""
    each = w / len(STAGES)
    for i, (name, detail) in enumerate(zip(STAGES, headlines)):
        on = current is None or current == i
        shape = rect(slide, x + i * each, y, each + 0.05, 0.72, fill=NAVY if on else "A8B7C9",
                     shape=MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON)
        label(shape, f"{i + 1}. {name}", size=12, color=WHITE, bold=True)
        shape.text_frame.margin_left = shape.text_frame.margin_right = Inches(0.16)
        text(slide, x + i * each + 0.1, y + 0.85, each - 0.2, h - 0.85, detail, size=13, align=PP_ALIGN.CENTER)


def money(v, d=0):
    return f"{'-' if v < 0 else ''}${abs(v):,.{d}f}"


def pct(v, d=1):
    return f"{v:.{d}f}%"


def signed(v, d=1):
    return f"{v:+.{d}f}%"


ours, naive, oracle = SCORES["censored_negbin"], SCORES["naive_xgb"], SCORES["oracle"]
head = SUMMARY["headline"]
FLOW_BY_KEY = {f["key"]: f for f in FLOWS["flows"]}
STAGE_METRICS = CMP["stages"]

# ================================================================== title, contents, summary
slide = prs.slides.add_slide(BLANK)
rect(slide, 0, 0, 13.333, 7.5, fill=NAVY)
text(slide, 0.9, 1.5, 11.5, 1.9, "Inventory-Aware Demand Modeling and Scarcity-Constrained Pricing", size=42,
     color=WHITE, bold=True, font="Cambria")
text(slide, 0.9, 3.7, 11.5, 0.5, "End-to-end flow, model comparison, metrics and scenarios", size=22, color="7FB6F5")
text(slide, 0.9, 4.45, 11.5, 1.2,
     [f"Synthetic retail benchmark: {CFG['simulation']['n_skus']} SKUs, {CFG['simulation']['n_days']} days, "
      f"censorship regimes {', '.join(r + '%' for r in REGIMES)}",
      f"Computed on {SUMMARY['gpu'] or SUMMARY['device']}"], size=16, color="D6E4F5")

toc = new_slide("Table of contents", "Click a section to jump to it")

s = new_slide("Executive summary", f"Censored NegBin against naive XGBoost, {PRIMARY}% censored regime",
              notes="All results are from a simulator whose demand has the same form as the censored model.")
cards(s, [(pct(head["elasticity_mape_censored"]), f"elasticity error (naive {pct(head['elasticity_mape_naive'])})", BLUE),
          (pct(head["oos_wape_censored"]), f"demand error on stockout days (naive {pct(head['oos_wape_naive'])})", BLUE),
          (signed(head["gross_margin_lift_pct"]), f"gross margin vs naive (oracle {signed(oracle['margin_lift_pct'])})", GREEN),
          (pct(ours["stockout_rate"]), f"stockout days (naive {pct(naive['stockout_rate'])})", ORANGE)],
      0.5, 1.55, 12.33, 1.45)
text(s, 0.5, 3.35, 12.33, 2.8, [
    ("Problem", "a stockout hides demand, so models trained on sales under-estimate how strongly price and promotions move it."),
    ("Method", "treat stockout days as right-censored observations, then price limited stock with a shadow price."),
    ("Result", f"elasticity is recovered closely and margin comes within {oracle['margin_lift_pct'] - ours['margin_lift_pct']:.1f} points of the oracle."),
    ("Trade-off", "the higher margin comes with more stockout days, because more of the stock is sold."),
    ("Caveat", "synthetic data that matches the model's assumptions; this is not evidence of field performance."),
], size=17, bullets=True, space=10)
takeaway(s, "Modelling censorship matters more than the choice between Poisson and Negative Binomial")

# ================================================================== 1. problem and flow
divider("Business problem and end-to-end flow", "Why stockouts mislead demand models, and the six-stage flow that corrects for it")

s = new_slide("Stockouts hide demand", "When the shelf empties, sales record the stock and not what customers wanted")
gap, flow, lo = max(
    (sum(d - y for d, y in zip(h["demand_true"][i:i + 30], h["sales"][i:i + 30])), f["key"], i)
    for f in FLOWS["flows"] for h in [f["series"]["history"]] for i in range(len(h["day"]) - 29))
series, window = FLOW_BY_KEY[flow]["series"]["history"], slice(lo, lo + 30)
chart(s, 0.5, 1.45, 8.6, 4.75, [str(d) for d in series["day"][window]],
      [("True demand", series["demand_true"][window]), ("Recorded sales", series["sales"][window])],
      f"{FLOW_BY_KEY[flow]['sku_id']}: demand and sales over 30 test days ({gap:,.0f} units hidden)",
      colors=[INK, ORANGE], legend=True, kind=XL_CHART_TYPE.LINE)
text(s, 9.45, 1.7, 3.4, 4.4, [
    ("Censored day", "stock ran out, so true demand is at least the number sold."),
    ("Bias", f"naive training under-predicts demand on those days by {abs(naive['oos_bias_pct']):.0f}%."),
    ("Where it bites", "promotions cause stockouts, so the deepest discounts are the most censored."),
    ("Consequence", "elasticity looks weak, the price is set wrong and stock is misallocated."),
], size=15, space=14)
takeaway(s, "Sales are a lower bound on demand whenever the shelf was empty")

s = new_slide("The end-to-end flow at a glance", "Six stages from raw sales to a checked price decision")
pipeline(s, 1.6, ["Sales, stock, price, promotions and censoring flags",
                  "Censored likelihood recovers latent demand and elasticity",
                  "Expected demand at any price over the horizon",
                  "Value of one more unit of stock",
                  "Price per SKU within bounds",
                  "Replay against true demand: margin and stockouts"], h=2.0)
table(s, 0.5, 4.0, 12.33, [
    ["Loop", "Stages", "Runs", "What it produces"],
    ["Offline training", "1 to 2", "When new sales history arrives", "Model checkpoints and elasticities"],
    ["Decision", "3 to 5", "Per SKU, per pricing horizon", "Forecast, shadow price, price schedule"],
    ["Verification", "6", "Simulator only", "Realized margin, stockout rate, sell-through"],
], widths=[2, 1, 3, 4], size=14, row_h=0.45)
takeaway(s, "The shadow price is the link between the demand forecast and the stock you actually hold")

s = new_slide("Flow documentation", "What each stage takes in, does and writes out")
table(s, 0.5, 1.45, 12.33, [
    ["Stage", "Input", "Processing", "Output", "Code"],
    ["1. Sales and stock history", "Price, promo, inventory, sales", "Flag censored days; build features", "Training table", "src/data"],
    ["2. Demand recovery", "Training table", "Maximize censored likelihood; fit baselines", "Elasticities, checkpoints", "src/models"],
    ["3. Horizon forecast", "Checkpoints, calendar, promo plan", "Evaluate demand on prices", "Demand curve D(p)", "src/pipeline/inference.py"],
    ["4. Shadow price", "D(p), stock, cost, bounds", "Batched bisection on λ", "λ*, status", "src/optimization"],
    ["5. Price decision", "λ*", "Closed-form best price", "Price schedule", "src/optimization"],
    ["6. Ground-truth check", "Prices, true demand", "Simulate with common random draws", "Margin, stockouts", "src/evaluation"],
], widths=[2.3, 2.4, 3.2, 2.1, 2.1], size=13, row_h=0.56, first_bold=True)
takeaway(s, "Every stage writes to outputs/, so each number in this deck can be traced to a file")

s = new_slide("System architecture", "A batch pipeline writes artifacts; one serving layer reads them")
for i, (name, detail, color) in enumerate([
        ("Batch pipeline", "train_and_evaluate.py\nflow.py", NAVY), ("Artifacts", "outputs/models\nmetrics, plots", "3E5C76"),
        ("Inference service", "inference.py\n(one shared layer)", BLUE), ("Flask API", "4 endpoints\nSwagger /apidocs", "00896B"),
        ("Streamlit UI", "6 tabs\nport 8501", "6A4CE2")]):
    box = rect(s, 0.5 + i * 2.52, 1.7, 2.15, 1.35, fill=color, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    label(box, f"{name}\n{detail}", size=13, color=WHITE)
    box.text_frame.paragraphs[0].runs[0].font.bold = True
    if i < 4:
        rect(s, 2.68 + i * 2.52, 2.24, 0.31, 0.27, fill=LINE, shape=MSO_SHAPE.RIGHT_ARROW)
table(s, 0.5, 3.45, 12.33, [
    ["Command", "What it does"],
    ["bash run_e2e.sh", "Install, train, build flows, start API and UI, test, screenshot, update README"],
    ["python -m src.pipeline.train_and_evaluate", "Data, five models, optimization, evaluation, plots"],
    ["python -m src.pipeline.flow", "Six example decisions and stage metrics"],
    ["python -m api.app  /  streamlit run ui/streamlit_app.py", "Serve the API and the workbench"],
    ["python -m pytest -q tests", "29 tests: likelihood math, optimizer conditions, flows, API"],
], widths=[5, 7], size=13, row_h=0.42)

s = new_slide("Data: a simulator with known ground truth", "True demand and elasticity are known, so every model can be scored")
blocks(s, [
    ("Assortment", f"{CFG['simulation']['n_skus']} SKUs in {len(CFG['simulation']['categories'])} categories, {CFG['simulation']['n_days']} days each. Elasticity between {CFG['simulation']['elasticity_range'][0]} and {CFG['simulation']['elasticity_range'][1]}.", BLUE),
    ("Demand", "Negative Binomial around a log-linear mean in price, promotion depth, display, feature and seasonality.", "00896B"),
    ("Inventory", "Weekly order-up-to replenishment sized on non-promotional demand, so promotions empty the shelf.", ORANGE),
    ("Evaluation split", "75% of days train, 10% validation, 15% test, in time order. History features are frozen at the training cut-off.", "6A4CE2"),
], 0.5, 1.5, 7.4, 4.7, columns=2)
chart(s, 8.2, 1.5, 4.65, 4.7, [r + "% target" for r in REGIMES],
      [("Censored share", [SUMMARY["regimes"][r]["actual_rate"] * 100 for r in REGIMES])],
      "Censored SKU-days achieved (%)", fmt="0.0")
takeaway(s, "Three stockout severities test how each model degrades as censoring grows")

# ================================================================== 2. models
divider("The models", "Five demand models, an oracle ceiling, and the optimizer they all feed")

s = new_slide("Model landscape", "Each model differs from the next in one respect, so effects can be separated")
table(s, 0.5, 1.45, 12.33, [
    ["Model", "Type", "Treats a stockout day as", "Elasticity", "Question it answers"],
    ["Naive XGBoost", "Boosted trees, Poisson loss", "Ordinary sales", "Finite difference", "What do many pipelines get today?"],
    ["Drop-OOS XGBoost", "Boosted trees, Poisson loss", "Deleted row", "Finite difference", "Does discarding stockouts fix it?"],
    ["Uncensored Poisson", "PyTorch log-linear", "Ordinary sales", "Parameter β < 0", "What does censorship alone cost?"],
    ["Censored Poisson", "PyTorch log-linear", "Demand at least y", "Parameter β < 0", "What does the censored likelihood gain?"],
    ["Censored NegBin", "PyTorch log-linear", "Demand at least y", "Parameter β < 0", "Does over-dispersion matter?"],
    ["Oracle", "True simulator parameters", "Not needed", "True β", "What is the ceiling?"],
], widths=[2.4, 2.7, 2.4, 1.8, 3.3], size=13, row_h=0.55, first_bold=True, highlight=(5,))
takeaway(s, "Censored NegBin is the proposed model; Uncensored vs Censored Poisson isolates the likelihood")

s = new_slide("Censored demand likelihood", "Exact probability on normal days, survival probability on stockout days")
picture(s, equation("likelihood", [
    r"y_{i,t}=\min(D_{i,t},\,I^{start}_{i,t})",
    r"\mu_{i,t}=\exp(\alpha_i+\beta_i\ln p_{i,t}+\gamma^\top x_{i,t}),\quad \beta_i=-\mathrm{softplus}(\tilde{\beta}_i)<0",
    r"\ln L=\sum_{s=0}\ln P(D=y\mid\mu,\phi)+\sum_{s=1}\ln P(D\geq y\mid\mu,\phi)",
]), 0.5, 1.5, 7.6, 3.2, "Demand mean and censored log likelihood")
table(s, 8.4, 1.55, 4.45, [["Symbol", "Meaning"], ["y", "Units sold"], ["D", "Latent demand"], ["s", "1 if censored"],
                          ["μ", "Expected demand"], ["α", "SKU baseline"], ["β", "Price elasticity (negative)"],
                          ["γ, x", "Effects and covariates"], ["φ", "Dispersion"]], widths=[1, 3], size=13)
text(s, 0.5, 5.0, 7.6, 1.2, ["On a stockout day the model is not told demand equalled sales. It is told demand was at least that large.",
                             "SKU intercepts and elasticities are shrunk toward the average (partial pooling)."],
     size=15, bullets=True)
takeaway(s, "One changed term in the likelihood is what removes the bias")

s = new_slide("Survival functions and numerical safety", "Two details that decide whether training is correct")
picture(s, equation("survival", [
    r"P_{Pois}(D\geq y\mid\mu)=\gamma(y,\mu)/\Gamma(y)",
    r"P_{NB}(D\geq y\mid\mu,\phi)=I_{\mu/(\mu+\phi)}(y,\phi)",
    r"\mathrm{Var}(D)=\mu+\mu^2/\phi",
]), 0.5, 1.5, 6.2, 3.0, "Survival functions for Poisson and Negative Binomial")
blocks(s, [
    ("Lower, not upper, gamma", "P(D ≥ y) is torch gammainc. gammaincc is its complement, P(D < y).", BLUE),
    ("No incomplete beta in PyTorch", "A vectorized continued fraction with a custom gradient, checked against SciPy.", "00896B"),
    ("Deep-tail underflow", "When y is far above μ a log-space series replaces the direct computation.", ORANGE),
], 7.0, 1.5, 5.85, 4.7, columns=1)
takeaway(s, "Tests compare these probabilities with direct summation before any model is trained")

s = new_slide("Baselines and fairness choices", "A comparison is only useful if the baselines are not handicapped")
blocks(s, [
    ("Richer features", "XGBoost also gets lagged sales and rolling stockout rate, frozen at the training cut-off.", ORANGE),
    ("Monotone in price", "Predicted demand may not rise when price rises, which stops nonsense optima.", "F2A600"),
    ("Prices inside the data", f"Bounds of {CFG['optimization']['price_min_ratio']} to {CFG['optimization']['price_max_ratio']} times reference. With wider bounds the trees are flat beyond their data and always price at the top.", BLUE),
    ("Same problem, same randomness", "Every model prices identical SKU, stock and cost problems and is replayed against the same demand draws.", "00896B"),
], 0.5, 1.5, 12.33, 4.7, columns=2, body_size=15)
takeaway(s, "XGBoost elasticity is nearly equal across SKUs, so part of its error is pooling and not censoring")

s = new_slide("The optimizer: pricing scarce stock", "A shadow price turns a stock limit into a surcharge on unit cost")
picture(s, equation("optimizer", [
    r"\max_{p_t}\ \sum_t (p_t-c)\,\hat{D}_t(p_t)\quad s.t.\ \sum_t \hat{D}_t(p_t)\leq I_{total}",
    r"L=\sum_t (p_t-c-\lambda)\,\hat{D}_t(p_t)+\lambda I_{total}",
    r"p^*=\mathrm{clip}(\beta(c+\lambda)/(1+\beta),\,p_{min},\,p_{max})",
    r"\lambda^*(\sum_t\hat{D}_t(p^*)-I_{total})=0",
]), 0.5, 1.45, 7.2, 3.9, "Constrained pricing problem, Lagrangian, best price and complementary slackness")
table(s, 8.0, 1.55, 4.85, [["Status", "Meaning", "λ"], ["Unconstrained", "Stock does not bind", "0"],
                          ["Scarce", "Price rises until demand = stock", "> 0"],
                          ["Rationed", "Short even at top price", "p max − c"]], widths=[1.6, 2.6, 0.9], size=13, row_h=0.62)
text(s, 0.5, 5.55, 12.33, 0.6, "All SKUs are solved together on the GPU. With constant elasticity and one stock pool, "
     "the optimal price is the same on every day of the horizon.", size=15)
takeaway(s, "λ answers: how much margin would one more unit of stock earn?")

# ================================================================== 3. stage by stage
divider("Stage-by-stage results", "Every model compared at every stage of the flow")


s = new_slide("Scorecard: all models across the flow", f"{PRIMARY}% censored regime; lower error and higher margin are better")
rows = [["Stage and metric"] + [NAMES[m] for m in MODELS]]
for name, getter in [
        ("2. Elasticity error", lambda m: pct(SCORES[m]["elasticity_mape"])),
        ("2. Stockout-day demand error", lambda m: pct(SCORES[m]["oos_wape"])),
        ("2. Stockout-day demand bias", lambda m: signed(SCORES[m]["oos_bias_pct"])),
        ("2. All test days demand error", lambda m: pct(SCORES[m]["all_wape"])),
        ("3. Horizon forecast error", lambda m: pct(STAGE_METRICS[m]["horizon_wape"])),
        ("4. Decisions rationed", lambda m: pct(STAGE_METRICS[m]["share_rationed"], 0)),
        ("4. Mean shadow price", lambda m: money(STAGE_METRICS[m]["mean_shadow_price"], 2)),
        ("5. Price / reference price", lambda m: f"{STAGE_METRICS[m]['price_ratio']:.2f}"),
        ("6. Gross margin per SKU", lambda m: money(SCORES[m]["gross_margin"])),
        ("6. Margin lift vs naive", lambda m: signed(SCORES[m]["margin_lift_pct"])),
        ("6. Stockout days", lambda m: pct(SCORES[m]["stockout_rate"])),
        ("6. Stock sold", lambda m: pct(SCORES[m]["sell_through"], 0))]:
    rows.append([name] + [getter(m) for m in MODELS])
table(s, 0.5, 1.45, 12.33, rows, widths=[3, 1.5, 1.6, 1.7, 1.6, 1.6, 1.2], size=13, row_h=0.365, first_bold=True)
takeaway(s, "The two censored models track the oracle at every stage; the others drift from stage 2 onward", y=6.5, h=0.5)

s = new_slide("Stage 1: sales and stock history", "Censoring is concentrated where discounts are deepest")
picture(s, OUT / "feature_visualizations" / "stockout_censorship_heatmap.png", 0.5, 1.45, 8.0, 4.7,
        "Heatmap of censored share by category and promotion depth")
stage = FLOWS["overall"][0]["metrics"]
text(s, 8.8, 1.7, 4.05, 4.3, [(m, v) for m, v in stage] + [
    ("Pattern", "censoring roughly triples from no promotion to 40% off."),
    ("Same for all models", "every model starts from this table; they differ in how they read the flag."),
], size=15, space=16)
takeaway(s, "Dropping or ignoring censored days removes exactly the days that reveal price response")

s = new_slide("Stage 2: demand recovery during promotional stockouts", "Test window of the SKU with the most promotion stockouts")
picture(s, OUT / "plots" / "demand_censorship_recovery.png", 0.5, 1.4, 12.33, 4.85,
        "True demand, sales and three model forecasts over 60 days")
takeaway(s, "On shaded days sales fall far below demand; the censored model is not dragged down with them")

s = new_slide("Stage 2: elasticity recovery", "Estimated against true elasticity, one point per SKU")
picture(s, OUT / "plots" / "elasticity_recovery_comparison.png", 0.5, 1.45, 12.33, 3.1,
        "Scatter of estimated against true elasticity for three models and error by true elasticity")
model_bars(s, 0.5, 4.55, 12.33, 1.75, {m: SCORES[m]["elasticity_mape"] for m in MODELS}, "Elasticity error, all models (MAPE %)",
           models=MODELS[:5])
takeaway(s, "Only the censored likelihood follows the diagonal across the whole range")

s = new_slide("Stage 2: demand accuracy, all models", f"{PRIMARY}% censored regime, test window")
model_bars(s, 0.5, 1.45, 6.1, 4.75, {m: SCORES[m]["oos_wape"] for m in MODELS}, "Error on stockout days (WAPE %)")
model_bars(s, 6.75, 1.45, 6.1, 4.75, {m: SCORES[m]["oos_bias_pct"] for m in MODELS}, "Bias on stockout days (%)")
takeaway(s, "The oracle also shows error here: what remains is random demand noise, not model error")

s = new_slide("Stage 2: what drives demand", "Learned covariate effects against truth, and what XGBoost relies on")
picture(s, OUT / "feature_visualizations" / "feature_importance_and_drivers.png", 0.5, 1.45, 12.33, 4.75,
        "Covariate effects for true, censored and uncensored models, and XGBoost feature importance")
takeaway(s, "Ignoring censorship doubles the promotion effect and flips the weekend effect")

s = new_slide("Stage 3: horizon forecast", f"{CFG['optimization']['horizon_days']}-day demand at reference price, all SKUs")
model_bars(s, 0.5, 1.45, 6.1, 4.75, {m: STAGE_METRICS[m]["horizon_wape"] for m in MODELS}, "Forecast error (WAPE %)")
model_bars(s, 6.75, 1.45, 6.1, 4.75, {m: STAGE_METRICS[m]["horizon_bias"] for m in MODELS}, "Forecast bias (%)")
takeaway(s, "At the reference price both censored models are within a few percent of true demand")

s = new_slide("Stage 4: shadow price and decision status", "200 SKUs at three stock levels, 600 decisions per model")
chart(s, 0.5, 1.45, 8.2, 4.75, [NAMES[m] for m in MODELS],
      [(n, [STAGE_METRICS[m][k] for m in MODELS]) for n, k in
       (("Unconstrained", "share_unconstrained"), ("Scarce", "share_scarce"), ("Rationed", "share_rationed"))],
      "Share of decisions by status (%)", fmt="0", colors=["9BB8D9", BLUE, NAVY], legend=True)
model_bars(s, 8.9, 1.45, 3.95, 4.75, {m: STAGE_METRICS[m]["mean_shadow_price"] for m in MODELS},
           "Mean shadow price ($)", fmt="0.00")
takeaway(s, "A model that under-states elasticity cannot tell when price can clear the stock")

s = new_slide("Stage 4: shadow price against stock", "One SKU across abundant, moderate and scarce stock")
picture(s, OUT / "plots" / "shadow_price_efficient_frontier.png", 0.5, 1.4, 12.33, 4.85,
        "Price, inventory depletion, shadow price and margin frontier")
takeaway(s, "λ is zero until stock binds, then rises steeply as stock shrinks")

s = new_slide("Stage 5: price decision", "Average chosen price relative to reference price")
model_bars(s, 0.5, 1.45, 8.2, 4.75, {m: STAGE_METRICS[m]["price_ratio"] for m in MODELS}, "Price / reference price", fmt="0.00")
text(s, 9.0, 1.7, 3.85, 4.3, [
    ("Oracle", f"{STAGE_METRICS['oracle']['price_ratio']:.2f} is the right average level."),
    ("Under-stated elasticity", "naive and uncensored models think customers barely react, so they price too high."),
    ("Censored models", "land within a few cents per dollar of the oracle."),
], size=15, space=16)
takeaway(s, "Pricing too high leaves stock unsold, which is why the baselines show fewer stockouts and less margin")

s = new_slide("Stage 6: margin and stockouts across regimes", "Replayed against true demand with common random draws")
picture(s, OUT / "plots" / "margin_lift_by_oos_regime.png", 0.5, 1.4, 8.3, 4.85,
        "Gross margin and stockout rate by model and regime")
text(s, 9.1, 1.6, 3.75, 4.5, [
    ("Margin", "censored models stay near the oracle at every severity."),
    ("Drop-OOS", "helps over naive but stays well short."),
    ("Uncensored Poisson", "can do worse than naive."),
    ("Stockouts", "higher for the best models because they sell more of the stock."),
], size=15, space=16)
takeaway(s, "If availability matters in itself, add a stockout penalty to the objective")

# ================================================================== 4. metrics
divider("Metrics: overall, stage and flow level", "The same results at three levels of detail, and across censorship regimes")

s = new_slide("Overall metrics", f"Across all SKUs, {PRIMARY}% censored regime")
cards(s, [(money(ours["gross_margin"]), "margin per SKU-horizon, censored NegBin", BLUE),
          (money(naive["gross_margin"]), "naive XGBoost", ORANGE),
          (money(oracle["gross_margin"]), "oracle ceiling", "666666")], 0.5, 1.5, 12.33, 1.3)
model_bars(s, 0.5, 3.0, 6.1, 3.25, {m: SCORES[m]["gross_margin"] for m in MODELS}, "Gross margin per SKU ($)", fmt="#,##0")
model_bars(s, 6.75, 3.0, 6.1, 3.25, {m: SCORES[m]["stockout_rate"] for m in MODELS}, "Stockout days (%)")
takeaway(s, "Read margin and stockouts together: they move in opposite directions")

overall = FLOWS["overall"]
for part, indexes in enumerate(((0, 1, 2), (3, 4, 5)), start=1):
    s = new_slide(f"Stage-level metrics ({part} of 2)", "Censored model against naive and oracle at each stage")
    rows = [["Stage", "Metric", "Value"]]
    for i in indexes:
        rows += [[f"{i + 1}. {overall[i]['name']}", m, v] for m, v in overall[i]["metrics"]]
    table(s, 0.5, 1.45, 12.33, rows, widths=[2.6, 5.3, 4.4], size=13, row_h=min(0.5, 4.8 / len(rows)), first_bold=True)

s = new_slide("Flow-level metrics: six example decisions", "Two SKUs per solver outcome")
rows = [["Flow", "SKU", "Stock", "λ*", "Price", "Scarcity-aware", "Ignores stock", "Naive", "Oracle"]]
for f in FLOWS["flows"]:
    out = f["series"]["outcomes"]
    rows.append([f"{f['scenario']} {f['number']}", f["sku_id"], f"{f['inventory']:,.0f}", money(f["shadow_price"], 2),
                 money(out["censored"]["price"], 2)] + [money(out[k]["gross_margin"]) for k in ("censored", "blind", "naive", "oracle")])
table(s, 0.5, 1.4, 12.33, rows, widths=[1.5, 1.3, 0.8, 0.9, 0.9, 1.6, 1.5, 1.1, 1.1], size=13, row_h=0.36, first_bold=True)
chart(s, 0.5, 4.05, 12.33, 2.35, [f"{f['scenario']} {f['number']}" for f in FLOWS["flows"]],
      [(n, [f["series"]["outcomes"][k]["gross_margin"] for f in FLOWS["flows"]]) for n, k in
       (("Scarcity-aware", "censored"), ("Ignores stock", "blind"), ("Naive", "naive"), ("Oracle", "oracle"))],
      "Realized margin ($)", colors=[BLUE, "6A4CE2", ORANGE, "666666"], legend=True, labels=False)
takeaway(s, "Respecting the stock limit is worth the most when stock is short", y=6.45, h=0.5)

for metric, title, fmt_fn in [
        ("gross_margin", "Flow-level comparison: margin for every model", lambda v: money(v["gross_margin"])),
        ("price", "Flow-level comparison: price chosen by every model", lambda v: money(v["price"], 2)),
        ("elasticity", "Flow-level comparison: elasticity used by every model", lambda v: f"{v['elasticity']:.2f}"),
        ("horizon_demand", "Flow-level comparison: horizon demand at reference price", lambda v: f"{v['horizon_demand']:,.0f}")]:
    s = new_slide(title, "Same SKU, stock and demand draws for every model")
    rows = [["Flow (SKU)"] + [NAMES[m] for m in MODELS]]
    for key, f in CMP["flows"].items():
        scenario, number = key.split("_")
        rows.append([f"{scenario} {number} ({f['sku_id']})"] + [fmt_fn(f["models"][m]) for m in MODELS])
    table(s, 0.5, 1.45, 12.33, rows, widths=[2.6, 1.5, 1.6, 1.7, 1.6, 1.6, 1.1], size=14, row_h=0.5, first_bold=True)
    note = {"gross_margin": "Rationed flows do not separate the models: all charge the maximum price",
            "price": "Under-stated elasticity shows up directly as higher prices",
            "elasticity": "The baselines compress elasticity into a narrow band; the censored models spread it like the truth",
            "horizon_demand": "Demand forecasts feed the shadow price, so errors here carry into the decision"}[metric]
    takeaway(s, note)

s = new_slide("Sensitivity to censorship severity", "How each model degrades as more days are censored")
for i, (key, title) in enumerate([("elasticity_mape", "Elasticity error (%)"), ("oos_wape", "Stockout-day error (%)"),
                                  ("gross_margin", "Gross margin ($)")]):
    chart(s, 0.5 + i * 4.15, 1.45, 4.0, 4.75, [r + "%" for r in REGIMES],
          [(NAMES[m], [SUMMARY["regimes"][r]["models"][m][key] for r in REGIMES]) for m in MODELS],
          title, fmt="#,##0" if key == "gross_margin" else "0", colors=[COLORS[m] for m in MODELS],
          legend=True, labels=False)
takeaway(s, "Naive and uncensored errors grow with censoring; the censored models stay almost flat")

# ================================================================== 5. workbench
divider("The workbench, screen by screen", "The Streamlit app and API as a guided walk through the flow")
SHOTS = OUT / "screenshots"
for file, box, title, subtitle, notes, message in [
        ("tab1_overview.png", (60, 110, 1440, 620), "Screen 1: overview", "Headline metrics, compute device and architecture",
         ["Start here: three headline numbers and the pipeline diagram.", "The GPU badge shows where inference runs."],
         "The first screen answers: did it work, and by how much?"),
        ("tab2_demand_recovery.png", (60, 290, 1440, 1150), "Screen 2: demand recovery explorer",
         "Pick a SKU and see stock, sales, flags and recovered demand",
         ["Dotted line: stock at start of day.", "When stock hits zero, sales drop while the estimate holds."],
         "This is stages 1 and 2 for any SKU"),
        ("tab3_shadow_price.png", (60, 290, 1440, 1030), "Screen 3: shadow price simulator",
         "Move stock, cost, horizon and promotion lift; prices update live",
         ["Blue: scarcity-aware.", "Orange dashed: ignores stock and runs out early."],
         "This is stages 4 and 5 as a what-if tool")]:
    s = new_slide(title, subtitle)
    picture(s, crop(SHOTS / file, "screen_" + file[:-4], box), 0.5, 1.45, 9.0, 4.75, title)
    text(s, 9.8, 1.8, 3.05, 4.2, notes, size=15, bullets=True, space=14)
    takeaway(s, message)

s = new_slide("Screen 4: benchmark evaluation", "Compare models across stockout regimes: filter the table, switch the chart metric")
picture(s, crop(SHOTS / "tab4_benchmarks.png", "benchmarks_table", (60, 270, 1440, 1055)), 0.5, 1.45, 7.6, 4.75,
        "Table of metrics by regime and model")
picture(s, crop(SHOTS / "tab4_benchmarks.png", "benchmarks_chart", (60, 1150, 1440, 1500)), 8.3, 2.4, 4.55, 2.4,
        "Elasticity error by regime and model")
takeaway(s, "This is stage 6 across the whole assortment")

s = new_slide("Screen 5: API playground", "Edit a JSON request and read the response")
picture(s, crop(SHOTS / "tab5_api_playground.png", "api_request", (60, 270, 1440, 610)), 0.5, 1.6, 7.0, 2.2, "Request editor")
picture(s, crop(SHOTS / "tab5_api_playground.png", "api_response", (60, 580, 800, 1390)), 7.9, 1.4, 4.95, 4.85, "JSON response")
text(s, 0.5, 4.3, 6.9, 1.8, ["Choose an endpoint, edit the body and send it.",
                             "The optimize endpoint returns λ*, status, both schedules and the margin lift."],
     size=16, bullets=True, space=12)
takeaway(s, "The same service layer backs the UI and the API")

s = new_slide("API documentation: Swagger UI", "Served at /apidocs with rendered equations")
picture(s, crop(SHOTS / "swagger_apidocs.png", "swagger_equations", (0, 80, 1500, 910)), 0.5, 1.4, 7.0, 4.85,
        "Swagger page with equations")
picture(s, crop(SHOTS / "swagger_apidocs.png", "swagger_endpoints", (0, 1720, 1500, 2100)), 7.75, 1.9, 5.1, 2.0,
        "Swagger list of endpoints")
text(s, 7.75, 4.3, 5.1, 1.9, ["Each endpoint can be tried from the page.",
                              "Equations and the parameter glossary sit above the endpoints."], size=15, bullets=True, space=12)
takeaway(s, "Every formula is documented where the API is consumed")

# ================================================================== 6. scenarios
divider("Scenarios as stories", "Six decisions told with the screenshots of the End-to-End Flow tab")

s = new_slide("How the six scenarios were chosen", "Three solver outcomes, two SKUs each, selected from observable history")
blocks(s, [
    ("Ample stock", "Stock is 1.5 times forecast demand. The price should ignore inventory and λ should be zero.", "00896B"),
    ("Scarce stock", "Stock is half of forecast demand. Price can clear it, so λ is positive.", BLUE),
    ("Rationed", "Stock is half of demand even at the top price. Price alone cannot ration it.", ORANGE),
], 0.5, 1.5, 12.33, 2.4, columns=3, body_size=15)
table(s, 0.5, 4.2, 12.33, [["Flow", "SKU", "Chosen because"]] + [
    [f"{f['scenario']} {f['number']}", f["sku_id"],
     f"Eligible SKU with the {'most' if f['number'] == 1 else 'fewest'} censored training days"] for f in FLOWS["flows"]],
    widths=[2, 2, 8], size=13, row_h=0.3)
takeaway(s, "Ground truth plays no part in choosing the examples", y=6.5, h=0.5)

s = new_slide("The overall view of the flow tab", "Stage metrics for the whole assortment, then the six decisions")
picture(s, crop(SHOTS / "tab6_end_to_end_flow.png", "flow_overall_a", (60, 380, 1440, 1195)), 0.5, 1.45, 6.05, 4.75,
        "Overall metrics for stages 1 to 3 and the start of stage 4")
picture(s, crop(SHOTS / "tab6_end_to_end_flow.png", "flow_overall_b", (60, 1195, 1440, 1900)), 6.8, 1.45, 6.05, 4.75,
        "Overall metrics for stages 5 and 6 and the example decisions")
takeaway(s, "One screen summarizes all six stages before any single decision is opened")

STORY = {
    "ample": ("Plenty of stock", "Nothing needs rationing, so the right price is the ordinary margin-maximizing price."),
    "scarce": ("Demand could outrun stock", "Selling at the usual price would empty the shelf early, so each unit gets a shadow price."),
    "rationed": ("Stock is short at any allowed price", "Even the highest price leaves unmet demand, so the price goes to the ceiling."),
}
for f in FLOWS["flows"]:
    key, out, stages = f["key"], f["series"]["outcomes"], f["stages"]
    shot = SHOTS / f"flow_{key}.png"
    name = f"{f['scenario'].title()} {f['number']}, {f['sku_id']}"
    heading, plot_line = STORY[f["scenario"]]
    lift_blind = out["censored"]["gross_margin"] - out["blind"]["gross_margin"]
    lift_naive = out["censored"]["gross_margin"] - out["naive"]["gross_margin"]
    verdict = ("Stock does not bind, so respecting it changes nothing; any gap to naive comes from the demand model"
               if f["scenario"] == "ample" else
               f"Pricing the stock earns {money(lift_blind)} more than ignoring it over the horizon"
               if f["scenario"] == "scarce" else
               f"All scarcity-aware models price at the ceiling; ignoring stock loses {money(lift_blind)}")

    s = new_slide(f"{name}: the situation", heading)
    picture(s, crop(shot, f"{key}_diagram", (75, 425, 1425, 665)), 0.5, 1.4, 12.33, 1.75, f"Stage diagram for {name}")
    picture(s, crop(shot, f"{key}_history", (75, 700, 1425, 1095)), 0.5, 3.25, 8.7, 3.0, f"Sales and demand history for {name}")
    text(s, 9.45, 3.35, 3.4, 2.9, [plot_line, stages[0]["headline"].capitalize() + ".",
                                   f"Horizon stock: {f['inventory']:,.0f} units."], size=15, space=14)
    takeaway(s, f"Stage 2 finds {stages[1]['headline']}")

    s = new_slide(f"{name}: the decision", "Demand against price, stock depletion and realized margin")
    picture(s, crop(shot, f"{key}_curves", (75, 1135, 1425, 1530)), 0.5, 1.4, 12.33, 3.0, f"Demand curve and depletion for {name}")
    picture(s, crop(shot, f"{key}_margin", (75, 1555, 1425, 1890)), 0.5, 4.5, 7.6, 1.85, f"Realized margin by policy for {name}")
    cards(s, [(money(f["shadow_price"], 2), "shadow price λ*", BLUE), (money(out["censored"]["price"], 2), "price", NAVY),
              (money(lift_naive), "vs naive", GREEN)], 8.35, 4.6, 4.5, 1.65, gap=0.12, value_size=24)
    takeaway(s, verdict, y=6.45, h=0.5)

    s = new_slide(f"{name}: metrics at each stage", "The stage tables shown in the app")
    picture(s, crop(shot, f"{key}_tables", (75, 1900, 1425, 2620)), 0.5, 1.4, 12.33, 5.6, f"Stage metric tables for {name}")

s = new_slide("What the six stories say together", "Lessons across scenarios")
blocks(s, [
    ("Ample", "Elasticity alone decides the margin. A model that under-states it over-prices even with full shelves.", "00896B"),
    ("Scarce", "The shadow price and the demand model both matter: ignoring stock sells out early at too low a price.", BLUE),
    ("Rationed", "Every scarcity-aware model agrees. Better forecasts help replenishment here, not pricing.", ORANGE),
    ("Caution", "Six SKUs illustrate behaviour. Claims should rest on the assortment-wide metrics.", "6A4CE2"),
], 0.5, 1.5, 12.33, 4.7, columns=2, body_size=16)
takeaway(s, "Better demand models change decisions most when stock is ample or scarce, not when rationed")

# ================================================================== 7. limits
divider("Limits and next steps", "What the results do not show, and what to do before using them")
s = new_slide("Limits of this work", "Read these before quoting any number")
blocks(s, [
    ("Synthetic data", "The censored models share the simulator's functional form, which favours them.", ORANGE),
    ("Independent SKUs", "No substitution, cannibalization or cross-price effects.", BLUE),
    ("Constant elasticity", "Forces one price over the horizon; no time-varying markdown path.", "00896B"),
    ("Stockout cost", "Lost goodwill is not priced, so the optimizer accepts more stockouts.", "6A4CE2"),
    ("Business rules", "No price endings, MAP floors or change-frequency limits.", "F2A600"),
    ("Zero-stock days", "A day that opens with no stock carries no information about demand.", "666666"),
], 0.5, 1.5, 12.33, 4.7, columns=3, body_size=14)
takeaway(s, "The deck shows the method works when its assumptions hold")

s = new_slide("Recommended next steps", "In the order that reduces the most risk first")
table(s, 0.5, 1.5, 12.33, [
    ["Step", "Action", "What it tells you"],
    ["1", "Fit the models to real POS and inventory data (for example M5 or Favorita)", "Whether the assumptions hold"],
    ["2", "Back-test censoring by hiding known demand on in-stock days", "Accuracy without ground truth"],
    ["3", "Add a stockout penalty and business price rules", "A policy the business can accept"],
    ["4", "Add cross-price effects within categories", "Impact of substitution"],
    ["5", "Run a controlled store test before rollout", "Real margin effect"],
], widths=[0.8, 7.5, 4], size=15, row_h=0.6)

# ================================================================== appendix
divider("Appendix", "Configuration, API, full regime results and verification")

s = new_slide("Appendix A: parameter reference", "Symbols used in the model and optimizer")
table(s, 0.5, 1.4, 12.33, [
    ["Symbol", "Domain", "Units", "Business meaning"],
    ["y", "0, 1, 2, ...", "units", "Observed sales of a SKU on a day"], ["D", "0, 1, 2, ...", "units", "True latent demand"],
    ["I start, I end", "0, 1, 2, ...", "units", "Stock at start and end of day"], ["s", "0 or 1", "flag", "Right-censored day"],
    ["μ", "> 0", "units/day", "Expected unconstrained demand"], ["α", "real", "log units", "SKU baseline intercept"],
    ["β", "< 0", "none", "Own-price elasticity"], ["γ", "real vector", "log units", "Covariate effects"],
    ["φ", "> 0", "none", "Negative Binomial dispersion"], ["p, c", "> 0", "USD/unit", "Selling price and landed cost"],
    ["T", "1, 2, ...", "days", "Selling horizon"], ["I total", "≥ 0", "units", "Stock for the horizon"],
    ["λ", "≥ 0", "USD/unit", "Shadow price of stock"],
], widths=[2, 2, 1.8, 6.5], size=13, row_h=0.355, first_bold=True)

s = new_slide("Appendix B: configuration", "configs/config.yaml")
table(s, 0.5, 1.45, 6.05, [["Training", "Value"]] + [[k, v] for k, v in CFG["training"].items()], widths=[3, 2], size=13)
table(s, 6.8, 1.45, 6.05, [["Optimization", "Value"]] + [[k, v] for k, v in CFG["optimization"].items()], widths=[3, 2], size=13)

s = new_slide("Appendix C: REST API", "Flask on port 5000")
table(s, 0.5, 1.45, 12.33, [
    ["Endpoint", "Request", "Response"],
    ["GET /health", "none", "Status, device, GPU name, model versions"],
    ["POST /api/v1/predict-demand", "sku_id, prices, promo, day", "Demand curves: censored and naive, warnings"],
    ["POST /api/v1/optimize-price", "sku_id, inventory, horizon, unit_cost, bounds", "λ*, status, optimal and stock-blind schedules, lift"],
    ["GET /api/v1/metrics", "none", "Latest benchmark summary"],
], widths=[3.3, 4, 5], size=14, row_h=0.6, first_bold=True)
text(s, 0.5, 4.7, 12.33, 1.5, ["Invalid input returns 400 with a list of problems; an unknown SKU returns 404.",
                               "Requests are logged as JSON lines in outputs/logs/api.log."], size=15, bullets=True)

for regime in REGIMES:
    s = new_slide(f"Appendix D: full results, {regime}% censored regime",
                  f"Achieved censored share {SUMMARY['regimes'][regime]['actual_rate'] * 100:.1f}%")
    rows = [["Metric"] + [NAMES[m] for m in MODELS]]
    for name, key, fmt_fn in [("Elasticity error", "elasticity_mape", pct), ("Stockout-day error", "oos_wape", pct),
                              ("Stockout-day bias", "oos_bias_pct", signed), ("All-day error", "all_wape", pct),
                              ("Gross margin", "gross_margin", money), ("Margin lift", "margin_lift_pct", signed),
                              ("Stockout days", "stockout_rate", pct), ("Stock sold", "sell_through", pct),
                              ("Training seconds", "train_seconds", lambda v: f"{v:.1f}")]:
        rows.append([name] + [fmt_fn(SUMMARY["regimes"][regime]["models"][m][key]) for m in MODELS])
    table(s, 0.5, 1.45, 12.33, rows, widths=[2.4, 1.6, 1.7, 1.8, 1.7, 1.7, 1.2], size=13, row_h=0.45, first_bold=True)

s = new_slide("Appendix E: verification and reproducibility", "What the automated tests check")
table(s, 0.5, 1.45, 12.33, [
    ["Area", "Check"],
    ["Likelihood", "Survival probabilities equal direct summation and SciPy; gradients match finite differences"],
    ["Models", "Elasticity stays negative; censored likelihood beats ignoring censorship on a controlled problem"],
    ["Optimizer", "λ never falls as stock falls; complementary slackness; beats a brute-force price grid"],
    ["Simulator", "Sales = min(demand, stock); censoring flag matches its definition"],
    ["Flows and API", "Each flow ends in its claimed status; all endpoints, including bad input"],
    ["Reproducibility", "Fixed seeds in the simulator, training and evaluation draws"],
], widths=[2.5, 9.8], size=14, row_h=0.58, first_bold=True)

# ================================================================== abbreviations and glossary
divider("Abbreviations and glossary", "Terms used in this deck, with the retail and domain meaning")


def term_slides(title, header, terms, per_slide, widths):
    pages = [terms[i:i + per_slide] for i in range(0, len(terms), per_slide)]
    for number, page in enumerate(pages, start=1):
        slide = new_slide(f"{title} ({number} of {len(pages)})")
        table(slide, 0.5, 1.25, 12.33, [header] + [list(t) for t in page], widths=widths, size=13,
              row_h=5.6 / (per_slide + 1), first_bold=True)


term_slides("Abbreviations", ["Abbreviation", "Stands for", "Meaning here"], [
    ("AMP", "Automatic mixed precision", "Faster GPU arithmetic where precision allows"),
    ("API", "Application programming interface", "The Flask service other systems call"),
    ("CUDA", "Compute Unified Device Architecture", "NVIDIA's GPU computing platform"),
    ("GPU", "Graphics processing unit", "Hardware used for training and solving"),
    ("KKT", "Karush-Kuhn-Tucker", "Optimality conditions of a constrained problem"),
    ("KPI", "Key performance indicator", "Headline business measure"),
    ("MAP", "Minimum advertised price", "Supplier floor on advertised price"),
    ("MAPE", "Mean absolute percentage error", "Average relative error, used for elasticity"),
    ("NB / NegBin", "Negative Binomial", "Count distribution with variance above the mean"),
    ("NLL", "Negative log likelihood", "Training loss"),
    ("OOS", "Out of stock", "Shelf empty; demand is censored"),
    ("POS", "Point of sale", "Checkout sales records"),
    ("SKU", "Stock keeping unit", "One sellable product"),
    ("UI", "User interface", "The Streamlit workbench"),
    ("WAPE", "Weighted absolute percentage error", "Total absolute error divided by total demand"),
    ("XGBoost", "Extreme gradient boosting", "Tree ensemble used for baselines"),
], 8, [2.2, 4.1, 6])

term_slides("Glossary", ["Term", "High-level definition", "Why it matters here"], [
    ("Latent demand", "Units customers would have bought if stock were unlimited", "The quantity to forecast"),
    ("Right-censoring", "Knowing only that a value is at least a certain amount", "What a stockout day tells you"),
    ("Stockout", "Inventory reaches zero while customers still want the product", "Cause of censoring and lost sales"),
    ("Lost sales", "Demand that was not served because of a stockout", "Invisible in POS data"),
    ("Price elasticity", "Percentage change in demand for a 1% change in price", "Drives the optimal price"),
    ("Shadow price", "Margin one more unit of a scarce resource would earn", "Surcharge on cost when stock is short"),
    ("Complementary slackness", "Either stock is used up or its shadow price is zero", "Check that the solution is optimal"),
    ("Rationing", "Stock cannot cover demand even at the highest allowed price", "Price can no longer balance it"),
    ("Selling horizon", "Days until the next delivery or markdown", "Period the stock must last"),
    ("Replenishment (order-up-to)", "Periodic ordering that tops stock back to a target level", "Sets how often shelves run out"),
    ("Markdown", "A price reduction used to clear stock", "An alternative end-of-horizon lever"),
    ("Promotion depth", "Fraction taken off the regular price", "Lifts demand and raises stockout risk"),
    ("Display and feature", "In-store placement and advertising support", "Demand lift besides price"),
    ("Landed cost", "Purchase cost plus freight and duties per unit", "Floor for profitable pricing"),
    ("Gross margin", "Sales revenue minus cost of goods sold", "The objective being maximized"),
    ("Sell-through", "Share of available stock that was sold", "Shows leftover inventory"),
    ("Partial pooling", "Estimates for one product borrow strength from the others", "Stabilizes sparse SKUs"),
    ("Survival function", "Probability that demand is at least a value", "Likelihood of a censored day"),
    ("Over-dispersion", "Demand varies more than a Poisson model allows", "Why Negative Binomial is used"),
    ("Oracle", "A policy that knows the true demand parameters", "Upper bound for comparison"),
    ("Cannibalization", "A promotion takes sales from another product", "Not modelled; a known limit"),
], 7, [2.8, 5.8, 3.7])

# ================================================================== table of contents
for i, (title, summary, target, slides) in enumerate(SECTIONS):
    column, row = divmod(i, 5)
    left, top = 0.5 + column * 6.3, 1.55 + row * 1.05
    number = rect(toc, left, top, 0.7, 0.7, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    label(number, f"{i + 1:02d}", size=16, color=WHITE, bold=True)
    page = list(prs.slides).index(target) + 1
    link = text(toc, left + 0.9, top + 0.03, 4.5, 0.36, title, size=17, color=NAVY, bold=True)
    link.click_action.target_slide = target
    number.click_action.target_slide = target
    text(toc, left + 0.9, top + 0.42, 4.5, 0.3, f"Slide {page} onward", size=12, color=MUTED)

prs.save(DECK)
print(f"saved {DECK.name}: {len(prs.slides)} slides")
