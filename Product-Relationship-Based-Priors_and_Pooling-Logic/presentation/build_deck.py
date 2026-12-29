"""Build the Graph-CAR end-to-end slide deck from the artifacts in outputs/.

Run from the project root:  python presentation/build_deck.py
Needs python-pptx and Pillow. Metrics are read from outputs/; the scenario narration and
simulator settings are written here, so revisit them if screenshots or config change.
"""
import json
import re
import uuid
from pathlib import Path

from lxml import etree
from PIL import Image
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
DECK = HERE / "Graph-CAR_End-to-End.pptx"

INK, NAVY, WHITE, MUTED = "1B2433", "14213D", "FFFFFF", "5B6472"
BLUE, ORANGE, TEAL, VIOLET, SOFT, LINE = "257DE0", "F47230", "00917A", "6A4CE2", "F1F4F9", "D5DBE5"


def load(path):
    return json.loads((OUT / path).read_text(encoding="utf-8"))


S = load("metrics/benchmark_summary.json")
TAX_S = load("scenarios/taxonomy/metrics/benchmark_summary.json")
FLOWS = load("metrics/flow_examples.json")
CMP = load("metrics/model_comparison.json")
OPT = load("metrics/optimization_results.json")["results"]
CAR, TAX = S["models"]["graph_car"], S["models"]["taxonomy"]
AUDIT = load("logs/gpu_memory_audit.json")


def rgb(hex_):
    return RGBColor.from_string(hex_)


# ---------------------------------------------------------------------------- template setup
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def set_theme():
    part = prs.slide_master.part.part_related_by(RT.THEME)
    theme = etree.fromstring(part.blob)
    colors = {"dk1": INK, "lt1": WHITE, "dk2": NAVY, "lt2": SOFT, "accent1": BLUE, "accent2": ORANGE,
              "accent3": TEAL, "accent4": "F2A600", "accent5": VIOLET, "accent6": "EC4647",
              "hlink": BLUE, "folHlink": VIOLET}
    scheme = theme.find(".//" + qn("a:clrScheme"))
    for name, value in colors.items():
        node = scheme.find(qn(f"a:{name}"))
        for child in list(node):
            node.remove(child)
        etree.SubElement(node, qn("a:srgbClr"), val=value)
    for tag, face in (("a:majorFont", "Calibri"), ("a:minorFont", "Calibri")):
        theme.find(".//" + qn(tag)).find(qn("a:latin")).set("typeface", face)
    part._blob = etree.tostring(theme, xml_declaration=True, encoding="UTF-8", standalone=True)


def place(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)


def style_placeholder(ph, size, color, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE):
    body = ph.text_frame._txBody
    ph.text_frame.vertical_anchor = anchor
    lst = body.find(qn("a:lstStyle"))
    for child in list(lst):
        lst.remove(child)
    level = etree.SubElement(lst, qn("a:lvl1pPr"), algn={PP_ALIGN.LEFT: "l", PP_ALIGN.CENTER: "ctr"}[align],
                             marL="0", indent="0")
    etree.SubElement(level, qn("a:buNone"))
    run = etree.SubElement(level, qn("a:defRPr"), sz=str(size * 100), b="1" if bold else "0")
    fill = etree.SubElement(run, qn("a:solidFill"))
    etree.SubElement(fill, qn("a:schemeClr"), val=color)


def set_background(obj, scheme):
    bg = obj.background.fill
    bg.solid()
    bg.fore_color.theme_color = scheme


def setup_layouts():
    from pptx.enum.dml import MSO_THEME_COLOR

    for shape in prs.slide_master.placeholders:
        place(shape, 0.6, {1: 0.35, 2: 1.6}.get(int(shape.placeholder_format.type), 6.95), 12.1,
              {1: 0.85, 2: 5.0}.get(int(shape.placeholder_format.type), 0.35))
    title, section, only = prs.slide_layouts[0], prs.slide_layouts[2], prs.slide_layouts[5]
    ph = {p.placeholder_format.idx: p for p in title.placeholders}
    place(ph[0], 0.9, 1.7, 11.5, 2.0)
    place(ph[1], 0.9, 3.95, 11.5, 1.4)
    style_placeholder(ph[0], 44, "bg1", True, anchor=MSO_ANCHOR.BOTTOM)
    style_placeholder(ph[1], 20, "bg2", anchor=MSO_ANCHOR.TOP)
    set_background(title, MSO_THEME_COLOR.TEXT_2)
    ph = {p.placeholder_format.idx: p for p in section.placeholders}
    place(ph[0], 0.9, 2.3, 11.5, 1.5)
    place(ph[1], 0.9, 4.05, 11.5, 1.2)
    style_placeholder(ph[0], 40, "bg1", True, anchor=MSO_ANCHOR.BOTTOM)
    style_placeholder(ph[1], 18, "bg2", anchor=MSO_ANCHOR.TOP)
    set_background(section, MSO_THEME_COLOR.TEXT_2)
    ph = {p.placeholder_format.idx: p for p in only.placeholders}
    place(ph[0], 0.6, 0.3, 12.1, 0.8)
    style_placeholder(ph[0], 30, "tx2", True)
    for layout in (title, section, only):
        for p in layout.placeholders:
            if p.placeholder_format.idx in (10, 11, 12):
                place(p, 0.6 if p.placeholder_format.idx == 10 else 11.6, 6.98, 1.1, 0.35)


# ---------------------------------------------------------------------------- drawing helpers
def minus(value):
    """Typographic minus before a number, so it never wraps apart from its digits."""
    return re.sub(r"(?<![\w])-(?=\d)", "\u2212", str(value))

SECTIONS: list[tuple[str, list]] = []


def section(name):
    SECTIONS.append((name, []))


def new_slide(title, layout=5, subtitle=None, notes=None):
    slide = prs.slides.add_slide(prs.slide_layouts[layout])
    SECTIONS[-1][1].append(slide)
    slide.shapes.title.text = title
    if subtitle is not None and layout != 5:
        slide.placeholders[1].text = subtitle
    elif subtitle:
        text(slide, 0.6, 1.08, 12.1, 0.4, subtitle, 15, MUTED)
    if layout == 5:
        number = text(slide, 12.2, 7.05, 0.7, 0.3, "", 11, MUTED, align=PP_ALIGN.RIGHT)
        field = etree.SubElement(number.text_frame.paragraphs[0]._p, qn("a:fld"),
                                 id="{" + str(uuid.uuid4()).upper() + "}", type="slidenum")
        etree.SubElement(field, qn("a:rPr"), lang="en-US", sz="1100")
        etree.SubElement(field, qn("a:t")).text = str(len(prs.slides))
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def text(slide, x, y, w, h, content, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = anchor
    for i, line in enumerate(content.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = minus(line)
        font = run.font
        font.size, font.bold, font.italic, font.color.rgb = Pt(size), bold, italic, rgb(color)
    return box


def bullets(slide, x, y, w, h, items, size=15, color=INK, space=8):
    """items: strings, or (bold lead, rest)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, item in enumerate(items):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.22))))
        pPr.set("indent", str(-int(Inches(0.22))))
        etree.SubElement(pPr, qn("a:buChar"), char="•")
        lead, rest = item if isinstance(item, tuple) else ("", item)
        for chunk, bold in ((lead, True), (rest, False)):
            if chunk:
                run = p.add_run()
                run.text = minus(chunk)
                run.font.size, run.font.bold, run.font.color.rgb = Pt(size), bold, rgb(color)
    return box


def card(slide, x, y, w, h, fill=SOFT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb, s.line.width = rgb(line), Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def circle(slide, x, y, d, label, fill=BLUE, size=14):
    s = card(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
    frame = s.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = str(label)
    run.font.size, run.font.bold, run.font.color.rgb = Pt(size), True, rgb(WHITE)


def arrow(slide, x, y, w, h, down=False):
    card(slide, x, y, w, h, LINE, shape=MSO_SHAPE.DOWN_ARROW if down else MSO_SHAPE.RIGHT_ARROW)


def table(slide, x, y, w, rows, widths=None, size=12, row_h=0.32, header=NAVY, bold_first=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
    tbl = shape.table
    style = shape._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId"))
    style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # no style, no grid
    widths = widths or [1] * len(rows[0])
    for col, part in zip(tbl.columns, widths):
        col.width = Emu(int(Inches(w) * part / sum(widths)))
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(header if r == 0 else (SOFT if r % 2 == 0 else WHITE))
            cell.text = minus(value)
            font = cell.text_frame.paragraphs[0].runs[0].font if str(value) else None
            if font:
                font.size = Pt(size)
                font.color.rgb = rgb(WHITE if r == 0 else INK)
                font.bold = r == 0 or (bold_first and c == 0)
    return shape


def stat(slide, x, y, w, value, label, color=BLUE, h=1.65):
    card(slide, x, y, w, h)
    text(slide, x + 0.1, y + 0.16, w - 0.2, 0.7, value, 36, color, True, PP_ALIGN.CENTER)
    text(slide, x + 0.15, y + 0.92, w - 0.3, h - 1.0, label, 13, MUTED, align=PP_ALIGN.CENTER)


def picture(slide, path, x, y, w, h, alt):
    """Fit inside (x, y, w, h), centred, keeping aspect ratio."""
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                   Inches(pw), Inches(ph))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def asset(source, name, box=None, max_w=2000):
    """Crop/downscale a PNG from outputs/ into presentation/assets/."""
    ASSETS.mkdir(exist_ok=True)
    with Image.open(OUT / source) as im:
        im = im.convert("RGB")
        if box:
            im = im.crop(box)
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        path = ASSETS / f"{name}.png"
        im.save(path, optimize=True)
    return path


def bar_chart(slide, x, y, w, h, categories, series, title, fmt="0.000", horizontal=False, colors=(BLUE, ORANGE)):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    chart = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    chart.font.size, chart.font.color.rgb = Pt(12), rgb(INK)
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    run = chart.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold = Pt(14), True
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.visible = False
    chart.category_axis.format.line.color.rgb = rgb(LINE)
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if horizontal:
        chart.category_axis.reverse_order = True
        chart.value_axis.minimum_scale = 0
        chart.value_axis.maximum_scale = 1.12 * max(v for _, values in series for v in values)
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i])
        s.invert_if_negative = False
    chart.has_legend = len(series) > 1
    if chart.has_legend:
        chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    return chart


def takeaway(slide, content, y=6.35, color=NAVY):
    card(slide, 0.6, y, 12.1, 0.55, SOFT)
    text(slide, 0.8, y, 11.7, 0.55, content, 15, color, True, anchor=MSO_ANCHOR.MIDDLE)


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


# ---------------------------------------------------------------------------- front matter
set_theme()
setup_layouts()
graph, endo = S["graph"], S["endogeneity"]
band = 0.20
at_bound = {m: sum(abs(r["optimal_price"] / r["current_price"] - 1) > band - 0.005 for r in OPT[m]) for m in OPT}
losers = {m: sum(r["true_profit_lift"] < 0 for r in OPT[m]) for m in OPT}

section("Opening")
new_slide("Graph-CAR retail pricing engine", 0,
          "End-to-end flow, models, metrics and workbench scenarios\n"
          "Product-relationship priors for price elasticity, cold-start inference and price optimisation\n"
          "All results are from synthetic data")

toc_slide = new_slide("Table of contents")

section("1. Summary")
new_slide("1. Executive summary", 2, "What was built, what it shows and what it does not")
s = new_slide("The graph helps where a product has no sales history", subtitle="Headline results on 600 synthetic SKUs")
stat(s, 0.6, 1.7, 2.85, f"{CAR['cold_elasticity']['mae']:.3f}",
     f"Cold-start elasticity error (MAE), baseline {TAX['cold_elasticity']['mae']:.3f}")
stat(s, 3.68, 1.7, 2.85, f"{CAR['warm_elasticity']['mae']:.3f}",
     f"Warm elasticity error (MAE), baseline {TAX['warm_elasticity']['mae']:.3f}", TEAL)
stat(s, 6.76, 1.7, 2.85, f"{CAR['margin_lift']['true_demand_pct']:.1f}%",
     f"Margin lift on true demand, baseline {TAX['margin_lift']['true_demand_pct']:.1f}%", VIOLET)
stat(s, 9.84, 1.7, 2.85, f"{endo['pooled_control_function_elasticity']:.2f}",
     f"Corrected pooled elasticity; truth {endo['true_mean_elasticity']:.2f}, naive {endo['pooled_ols_elasticity']:.2f}",
     ORANGE)
bullets(s, 0.6, 3.7, 12.1, 2.5, [
    ("Cold start: ", "error is about a third lower than the taxonomy baseline."),
    ("Existing products: ", "no practical difference, because each has about 1,800 observations."),
    ("Caveat: ", "when the simulator makes elasticity follow the taxonomy, the baseline wins on cold start "
                 f"({TAX_S['models']['taxonomy']['cold_elasticity']['mae']:.3f} against "
                 f"{TAX_S['models']['graph_car']['cold_elasticity']['mae']:.3f})."),
    ("Margin lift: ", f"{at_bound['graph_car']} of 600 prices sit at the ±20% limit, so the guardrail drives most of it."),
], 17)
takeaway(s, "Recommendation: test both priors on real history before choosing; do not quote the margin lift as a business case")

s = new_slide("The problem and the approach", subtitle="Pricing needs an elasticity for every product, including new ones")
for i, (head, body, color) in enumerate((
        ("Problem", "A new SKU has no price or sales history, so its price sensitivity cannot be estimated directly. "
                    "Observed prices also react to demand, which biases naive estimates.", ORANGE),
        ("Idea", "Similar products behave alike. Build a similarity graph from text, baskets and attributes, and use "
                 "it as a Bayesian prior so each SKU borrows strength from its neighbours.", BLUE),
        ("Outcome", "An elasticity with an uncertainty range for every SKU, then a price that maximises expected "
                    "gross profit under margin and price-change limits.", TEAL))):
    x = 0.6 + i * 4.13
    card(s, x, 1.75, 3.85, 3.9)
    circle(s, x + 0.25, 2.0, 0.6, i + 1, color, 18)
    text(s, x + 0.25, 2.8, 3.4, 0.4, head, 20, NAVY, True)
    text(s, x + 0.25, 3.35, 3.4, 2.2, body, 15)
takeaway(s, "Compared against a standard Department > Category > Subcategory > SKU hierarchy", 6.0)

# ---------------------------------------------------------------------------- flow and documentation
section("2. End-to-end flow")
new_slide("2. End-to-end flow", 2, "One pipeline, two paths: products with history and new products")

STAGES = [("Data", "Panel, baskets, product text"), ("Graph", "Who is similar to whom"),
          ("Control function", "Remove price-demand bias"), ("Models", "Graph-CAR and taxonomy"),
          ("Elasticity", "Posterior and cold start"), ("Evaluate", "Accuracy and calibration"),
          ("Price", "Optimise and serve")]
s = new_slide("Seven stages from raw data to a recommended price")
for i, (name, desc) in enumerate(STAGES):
    x = 0.6 + i * 1.76
    card(s, x, 1.45, 1.55, 1.75)
    circle(s, x + 0.52, 1.6, 0.5, i + 1)
    text(s, x + 0.05, 2.2, 1.45, 0.35, name, 13, NAVY, True, PP_ALIGN.CENTER)
    text(s, x + 0.08, 2.55, 1.39, 0.6, desc, 11, MUTED, align=PP_ALIGN.CENTER)
    if i < 6:
        arrow(s, x + 1.57, 2.2, 0.17, 0.22)
table(s, 0.6, 3.55, 12.1, [
    ["Stage", "Warm SKU (has sales)", "Cold-start SKU (no sales)", "Artifact"],
    ["1 Data", "92 training weeks, 12 held out", "Description and attributes only", "outputs/data"],
    ["2 Graph", "Text + basket + attribute similarity", "Text + attribute only, weights re-normalised", "outputs/graph"],
    ["3 Control function", "First-stage residual per row", "Not applicable", "outputs/models"],
    ["4 Models", "Fitted jointly with NUTS", "Not used in fitting", "outputs/models"],
    ["5 Elasticity", "Posterior from own data plus prior", "CAR conditional from neighbours", "outputs/metrics"],
    ["6 Evaluate", "Holdout forecast, truth recovery", "Same, on 60 unseen SKUs", "outputs/metrics"],
    ["7 Price", "Current cost and shelf price", "List price and cost", "API, workbench"]],
      [1.6, 3, 3.2, 1.5], 12, 0.36, bold_first=True)

s = new_slide("Documentation map and how to reproduce", subtitle="Where each level of detail lives")
table(s, 0.6, 1.65, 7.6, [
    ["Document", "What it covers"],
    ["README.md", "Results, quick start, architecture, equations, visuals, example flows"],
    ["docs/METHODOLOGY.md", "Derivations of all five mathematical stages, implementation notes"],
    ["docs/ARCHITECTURE.md", "Modules, GPU execution, artifact schema"],
    ["docs/API_SPEC.md", "Five REST endpoints with payloads and curl examples"],
    ["presentation/", "This deck, its build scripts and a one-page flow summary"],
    ["configs/config.yaml", "Data size, graph weights, sampler and business limits"]], [2, 5], 13, 0.45,
      bold_first=True)
card(s, 8.6, 1.65, 4.1, 4.5)
text(s, 8.85, 1.85, 3.6, 0.4, "Run order (./run_e2e.sh)", 17, NAVY, True)
bullets(s, 8.85, 2.4, 3.65, 3.7, [
    "GPU audit", "Synthetic data", "Similarity graph", "First stage and feature charts",
    "Train both models", "Model plots and evaluation", "Taxonomy-driven sanity run",
    "Example flows, then tests", "API, workbench and screenshots"], 14, space=4)
takeaway(s, "Linux or WSL2 with an NVIDIA GPU; the script deletes and rebuilds outputs/ on every run")

s = new_slide("Architecture and where the GPU is used")
table(s, 0.6, 1.4, 12.1, [
    ["Component", "Technology", "Runs on", "Role"],
    ["Text embeddings", "sentence-transformers MiniLM", "GPU", "384-number vector per product"],
    ["Graph, PMI, Jaccard", "PyTorch", "GPU", "Similarity matrix W"],
    ["First stage, cross-products", "PyTorch float64", "GPU", "Bias correction and likelihood inputs"],
    ["Graph-CAR and baseline", "JAX, NumPyro (SVI then NUTS)", "GPU", "Posterior draws"],
    ["Price optimiser", "PyTorch grid search", "GPU", "Best price per SKU"],
    ["Serving", "Flask + Swagger, Streamlit", "GPU for inference", "API and workbench"],
    ["Data simulation, UMAP, charts", "NumPy, umap-learn, Matplotlib", "CPU", "Inputs and figures"]],
      [2.8, 3.3, 1.6, 4], 14, 0.45, bold_first=True)
stat(s, 0.6, 5.3, 3.8, "RTX 3090", "Device used for every run")
stat(s, 4.75, 5.3, 3.8, f"{AUDIT['peak_vram_mb'] / 1024:.2f} GB", "Peak video memory in any one stage", TEAL)
stat(s, 8.9, 5.3, 3.8, f"{S['gpu_training_wall_clock_s'] / 60:.0f} min", "Training both models, main scenario", VIOLET)

# ---------------------------------------------------------------------------- stage by stage
section("3. Stage by stage")
new_slide("3. Stage by stage", 2, "Purpose, inputs, outputs and metrics for each step")

s = new_slide("Stage 1: data with a known truth", subtitle="A simulator, so every estimate can be checked")
table(s, 0.6, 1.65, 5.6, [
    ["Metric", "Value"], ["SKUs (warm / cold-start)", f"{S['n_skus']} ({S['n_skus'] - S['n_cold']} / {S['n_cold']})"],
    ["Departments / categories / subcategories", "6 / 18 / 36"], ["Stores / weeks", "20 / 104"],
    ["Training rows", "993,600"], ["Holdout rows (last 12 weeks)", "129,600"], ["Cold-start rows", "124,800"],
    ["Baskets / basket lines", "200,000 / 775,238"], ["Hidden behavioural archetypes", "8"]], [3.6, 2], 13, 0.4)
text(s, 6.7, 1.65, 6, 0.4, "What makes it a fair test", 18, NAVY, True)
bullets(s, 6.7, 2.2, 6, 3.9, [
    ("Archetypes cut across the taxonomy: ", "for example bulk buyers exist in every department."),
    ("Models never see the archetype: ", "they observe it only through noisy text, tags and baskets."),
    ("Text is deliberately imperfect: ", "a description phrase matches the true archetype 75% of the time."),
    ("Price is endogenous: ", "it rises when a demand shock hits, as a real price setter would."),
    ("Cold-start SKUs are fully held out: ", "no sales and no baskets in training.")], 15)
takeaway(s, "Elasticity = percentage change in units for a 1% change in price; -2 means units fall about 2%")

s = new_slide("Stage 2: three signals make one similarity graph",
              subtitle="Weights 0.40 text, 0.35 basket, 0.25 attribute; each signal keeps its top 15 neighbours")
picture(s, asset("feature_visualizations/umap_product_graph_clusters.png", "umap"), 0.6, 1.55, 7.9, 4.7,
        "Two-dimensional map of product embeddings coloured by hidden archetype and by department")
table(s, 8.8, 1.65, 3.9, [
    ["Metric", "Value"], ["Edges", f"{graph['n_edges']:,}"], ["Density", pct(graph['density'])],
    ["Text / basket / attribute edges", " / ".join(f"{graph['edges_per_modality'][m]:,}" for m in ("emb", "pmi", "attr"))],
    ["Degree min / mean / max", f"{graph['degree_min']:.1f} / {graph['degree_mean']:.1f} / {graph['degree_max']:.1f}"],
    ["Cold-start mean degree", f"{graph['cold_degree_mean']:.1f}"], ["Symmetric", "Yes"]], [2.2, 2], 11, 0.45)
bullets(s, 8.8, 5.0, 3.9, 1.3, ["Cold SKUs have no baskets, so text and attribute weights are re-normalised."], 13)
takeaway(s, "The graph is built from warm SKUs only; cold SKUs are attached afterwards, so nothing leaks into fitting")

s = new_slide("Stage 3: removing the price-demand bias",
              subtitle="Instruments: wholesale cost, last week's price and a freight index")
bar_chart(s, 0.6, 1.6, 6.2, 4.5, ["Naive regression", "With control function", "True mean"],
          [("Pooled elasticity", [endo["pooled_ols_elasticity"], endo["pooled_control_function_elasticity"],
                                  endo["true_mean_elasticity"]])], "Pooled own-price elasticity", "0.00")
bullets(s, 7.2, 1.8, 5.5, 4.2, [
    ("Why: ", "prices go up when demand is strong, so a simple regression makes shoppers look insensitive."),
    ("How: ", "first predict price from cost-side variables; the leftover part carries the demand shock."),
    ("Then: ", "include that residual in the demand model, shared by both Bayesian models."),
    ("Instrument strength: ", f"F = {endo['instrument_F']:,.0f}, far above the usual threshold of 10. "
                              "It is this large because the data are simulated."),
    ("Limit: ", "first-stage uncertainty is not carried forward.")], 15)
takeaway(s, "Without the correction, average elasticity would be understated by about a factor of four")

s = new_slide("Stage 4: two models that differ only in the prior",
              subtitle="Same data, same likelihood, same bias correction, same sampler")
for i, (head, color, body) in enumerate((
        ("Graph-CAR", BLUE, [("Borrows from: ", "similar products anywhere in the catalogue."),
                             ("Prior: ", "Conditional Autoregressive on the similarity graph."),
                             ("Learns: ", "average elasticity, pooling strength (rho) and spread (tau)."),
                             ("New SKU: ", "weighted average of its neighbours, shrunk toward the mean."),
                             ("Uncertainty: ", "narrower when the product has many close neighbours.")]),
        ("Taxonomy baseline", ORANGE, [("Borrows from: ", "products in the same subcategory."),
                                       ("Prior: ", "Department > Category > Subcategory > SKU hierarchy."),
                                       ("Learns: ", "a mean per group and the spread at each level."),
                                       ("New SKU: ", "its subcategory's distribution."),
                                       ("Uncertainty: ", "set by the spread inside the group.")]))):
    x = 0.6 + i * 6.2
    card(s, x, 1.65, 5.9, 4.45)
    text(s, x + 0.3, 1.85, 5.3, 0.45, head, 22, color, True)
    bullets(s, x + 0.3, 2.5, 5.35, 3.5, body, 15)
takeaway(s, "Because only the prior differs, any gap in results is caused by how products are related")

s = new_slide("Stage 4: training health and hyperparameters",
              subtitle="4 chains, 1,000 warm-up and 1,000 samples each; 6,000-step SVI used as the starting point")
table(s, 0.6, 1.65, 7.2, [
    ["Diagnostic (target)", "Graph-CAR", "Taxonomy"],
    ["Max R-hat (below 1.01)", f"{CAR['convergence']['max_rhat']:.3f}", f"{TAX['convergence']['max_rhat']:.3f}"],
    ["Min effective sample size", f"{CAR['convergence']['min_ess_bulk']:.0f}", f"{TAX['convergence']['min_ess_bulk']:.0f}"],
    ["Divergences (0)", CAR['convergence']['divergences'], TAX['convergence']['divergences']],
    ["SVI seconds", f"{CAR['convergence']['svi_seconds']:.0f}", f"{TAX['convergence']['svi_seconds']:.0f}"],
    ["NUTS seconds", f"{CAR['convergence']['nuts_seconds']:.0f}", f"{TAX['convergence']['nuts_seconds']:.0f}"],
    ["SVI vs NUTS elasticity gap", f"{CAR['convergence']['svi_vs_nuts_beta_mae']:.4f}",
     f"{TAX['convergence']['svi_vs_nuts_beta_mae']:.4f}"]], [3.2, 2, 2], 13, 0.42, bold_first=True)
hp = CAR["hyperparameters"]
table(s, 8.1, 1.65, 4.6, [["Graph-CAR parameter", "Mean"], ["mu0 (average elasticity)", f"{hp['mu0']['mean']:.2f}"],
                          ["rho (pooling strength)", f"{hp['rho']['mean']:.2f}"], ["tau (spread)", f"{hp['tau']['mean']:.2f}"],
                          ["delta (bias correction)", f"{hp['delta']['mean']:.2f}"],
                          ["sigma (noise)", f"{hp['sigma']['mean']:.2f}"]], [3, 1], 13, 0.42)
bullets(s, 0.6, 4.95, 12.1, 1.2, [
    "rho near 1 means the data favour strong smoothing across neighbours.",
    "SVI matches NUTS on average estimates in seconds; NUTS is kept for the uncertainty ranges."], 15)
takeaway(s, "Both models converged with no divergences, so the comparison is between healthy fits")

s = new_slide("Stage 5: elasticity recovery on 60 unseen products",
              subtitle="Predicted against true elasticity; the dashed line is a perfect prediction")
picture(s, asset("plots/cold_start_recovery_scatter.png", "cold_scatter"), 0.6, 1.55, 9.0, 4.7,
        "Scatter of predicted versus true cold-start elasticity for both models")
table(s, 9.8, 1.8, 2.9, [["Cold-start", "CAR", "Tax."],
                         ["MAE", f"{CAR['cold_elasticity']['mae']:.3f}", f"{TAX['cold_elasticity']['mae']:.3f}"],
                         ["RMSE", f"{CAR['cold_elasticity']['rmse']:.3f}", f"{TAX['cold_elasticity']['rmse']:.3f}"],
                         ["Coverage", pct(CAR['cold_elasticity']['coverage90']), pct(TAX['cold_elasticity']['coverage90'])],
                         ["Interval width", f"{CAR['cold_elasticity']['mean_hdi_width']:.2f}",
                          f"{TAX['cold_elasticity']['mean_hdi_width']:.2f}"]], [1.4, 0.8, 0.8], 12, 0.4)
text(s, 9.8, 4.1, 2.9, 2.0, "Graph-CAR follows the truth, pulled toward the average at the extremes. "
     "The baseline predicts nearly the same value for every new product.", 14)
takeaway(s, "Graph-CAR intervals are narrower, and cover the truth 85% of the time against a 90% target")

s = new_slide("Stage 6: demand forecast on the holdout weeks",
              subtitle="Store-week units in the last 12 weeks; lower is better")
bar_chart(s, 0.6, 1.6, 6.0, 4.5, ["Warm SKUs", "Cold-start SKUs"],
          [("Graph-CAR", [CAR["warm_oos"]["wape"], CAR["cold_demand"]["wape"]]),
           ("Taxonomy", [TAX["warm_oos"]["wape"], TAX["cold_demand"]["wape"]])], "WAPE", "0.000")
bar_chart(s, 6.8, 1.6, 5.9, 4.5, ["Warm SKUs", "Cold-start SKUs"],
          [("Graph-CAR", [CAR["warm_oos"]["rmse"], CAR["cold_demand"]["rmse"]]),
           ("Taxonomy", [TAX["warm_oos"]["rmse"], TAX["cold_demand"]["rmse"]])], "RMSE (units)", "0.00")
takeaway(s, "Forecast error is dominated by week-to-week noise; the elasticity prior moves it only for new products")

s = new_slide("Stage 7: constrained price optimisation",
              subtitle="Maximise expected gross profit; price within ±20% of today; margin at least 15%")
picture(s, asset("plots/price_optimization_profit_curves.png", "profit_curves"), 0.6, 1.5, 8.7, 4.75,
        "Profit and demand curves with 90 percent bands for three warm and one cold-start product")
table(s, 9.5, 1.65, 3.2, [["Metric", "CAR", "Tax."],
                          ["Lift, model view", f"{CAR['margin_lift']['model_expected_pct']:.2f}%",
                           f"{TAX['margin_lift']['model_expected_pct']:.2f}%"],
                          ["Lift, true demand", f"{CAR['margin_lift']['true_demand_pct']:.2f}%",
                           f"{TAX['margin_lift']['true_demand_pct']:.2f}%"],
                          ["At price limit", at_bound["graph_car"], at_bound["taxonomy"]],
                          ["Lose true profit", losers["graph_car"], losers["taxonomy"]]], [1.6, 0.9, 0.9], 12, 0.42)
text(s, 9.5, 4.0, 3.2, 2.2, f"Oracle (true demand known): {S['oracle_margin_lift_pct']:.2f}%.\n"
     "When a price hits the limit, the business rule decides it, not the model.", 14)
takeaway(s, "Treat the lift as a simulator result: most recommendations are set by the guardrail")

# ---------------------------------------------------------------------------- model comparison
section("4. Model comparison")
new_slide("4. Model comparison", 2, "Every estimator in the flow, scored against the same truth")

s = new_slide("All models in the flow")
table(s, 0.6, 1.35, 12.1, [
    ["Model", "Stage", "Type", "Pooling", "Used for"],
    ["MiniLM text encoder", "Graph", "Pretrained neural network", "n/a", "Text similarity"],
    ["First-stage regression", "Control function", "Linear with fixed effects", "n/a", "Price-bias residual"],
    ["Per-SKU OLS", "Reference", "Linear regression", "None", "Shows the bias"],
    ["Per-SKU control function", "Reference", "Linear regression", "None", "Value of pooling"],
    ["Catalogue / department mean", "Reference", "Average", "Complete", "Cold-start floor"],
    ["Taxonomy baseline (SVI, NUTS)", "Models", "Bayesian hierarchy", "Within subcategory", "Benchmark"],
    ["Graph-CAR (SVI, NUTS)", "Models", "Bayesian spatial prior", "Across graph", "Proposed model"],
    ["Price optimiser", "Price", "Constrained search", "n/a", "Recommended price"]],
      [3.2, 2, 2.9, 2, 2], 13, 0.46, bold_first=True)
takeaway(s, "SVI = fast approximation; NUTS = full sampling used for reported uncertainty")

s = new_slide("Existing products: pooling matters, the choice of prior does not",
              subtitle="Mean absolute error of elasticity across 540 warm SKUs; lower is better")
labels = list(CMP["warm"])
bar_chart(s, 0.6, 1.5, 8.3, 4.75, labels, [("MAE", [CMP["warm"][k]["mae"] for k in labels])],
          "Warm elasticity MAE", "0.000", True)
table(s, 9.1, 1.7, 3.6, [["Model", "RMSE"]] + [[k.replace(" control function", " CF").replace(" (no correction)", "")
                                              .replace(" (no pooling)", "").replace(" baseline", ""),
                                              f"{CMP['warm'][k]['rmse']:.3f}"] for k in labels], [3, 1], 11, 0.45)
takeaway(s, "Bias correction cuts error from 1.38 to 0.16; pooling halves it again to 0.08")

s = new_slide("New products: only the graph beats a simple average",
              subtitle="Mean absolute error of elasticity across 60 cold-start SKUs; lower is better")
labels = list(CMP["cold"])
bar_chart(s, 0.6, 1.5, 8.3, 4.75, labels, [("MAE", [CMP["cold"][k]["mae"] for k in labels])],
          "Cold-start elasticity MAE", "0.000", True)
table(s, 9.1, 1.7, 3.6, [["Model", "RMSE"]] + [[k.replace(" of warm SKUs", "").replace(" baseline", ""),
                                              f"{CMP['cold'][k]['rmse']:.3f}"] for k in labels], [3, 1], 12, 0.45)
text(s, 9.1, 4.3, 3.6, 1.8, "A plain department average is slightly better than the full taxonomy hierarchy here, "
     "because the taxonomy carries little information about elasticity in this scenario.", 14)
takeaway(s, "Per-SKU models cannot be used at all for new products: they have no data")

s = new_slide("Sanity check: when the taxonomy is the truth, the baseline wins",
              subtitle="The same pipeline on a second dataset where elasticity follows the taxonomy")
tm = TAX_S["models"]
bar_chart(s, 0.6, 1.55, 7.6, 4.6, ["Archetype-driven (main)", "Taxonomy-driven (sanity)"],
          [("Graph-CAR", [CAR["cold_elasticity"]["mae"], tm["graph_car"]["cold_elasticity"]["mae"]]),
           ("Taxonomy", [TAX["cold_elasticity"]["mae"], tm["taxonomy"]["cold_elasticity"]["mae"]])],
          "Cold-start elasticity MAE")
table(s, 8.4, 1.8, 4.3, [["Sanity run", "CAR", "Tax."],
                         ["Warm MAE", f"{tm['graph_car']['warm_elasticity']['mae']:.3f}", f"{tm['taxonomy']['warm_elasticity']['mae']:.3f}"],
                         ["Cold WAPE", f"{tm['graph_car']['cold_demand']['wape']:.3f}", f"{tm['taxonomy']['cold_demand']['wape']:.3f}"],
                         ["True-demand lift", f"{tm['graph_car']['margin_lift']['true_demand_pct']:.2f}%",
                          f"{tm['taxonomy']['margin_lift']['true_demand_pct']:.2f}%"]], [2, 1, 1], 12, 0.42)
text(s, 8.4, 3.9, 4.3, 2.2, "The graph is an assumption about what makes products alike. It pays off when behaviour "
     "crosses category lines and costs accuracy when it does not.", 15)
takeaway(s, "Choose the prior by testing on real held-out launches")

s = new_slide("Comparison across the flow", subtitle="One row per stage; green marks the better model on that measure")
rows = [["Stage", "Measure", "Graph-CAR", "Taxonomy", "Reading"],
        ["Graph", "Uses similarity graph", "Yes", "No", "Structural difference"],
        ["Control function", "Correction shared", f"delta {hp['delta']['mean']:.2f}",
         f"delta {TAX['hyperparameters']['delta']['mean']:.2f}", "Identical"],
        ["Training", "Seconds", f"{CAR['train_seconds']:.0f}", f"{TAX['train_seconds']:.0f}", "Similar cost"],
        ["Training", "Min effective samples", f"{CAR['convergence']['min_ess_bulk']:.0f}",
         f"{TAX['convergence']['min_ess_bulk']:.0f}", "CAR mixes better"],
        ["Elasticity", "Warm MAE", "0.083", "0.085", "Tie in practice"],
        ["Elasticity", "Cold MAE", f"{CAR['cold_elasticity']['mae']:.3f}", f"{TAX['cold_elasticity']['mae']:.3f}", "CAR better"],
        ["Elasticity", "Cold 90% coverage", pct(CAR['cold_elasticity']['coverage90']),
         pct(TAX['cold_elasticity']['coverage90']), "Baseline nearer 90%"],
        ["Forecast", "Warm WAPE", f"{CAR['warm_oos']['wape']:.3f}", f"{TAX['warm_oos']['wape']:.3f}", "Tie"],
        ["Forecast", "Cold WAPE", f"{CAR['cold_demand']['wape']:.3f}", f"{TAX['cold_demand']['wape']:.3f}", "CAR better"],
        ["Price", "True-demand lift", f"{CAR['margin_lift']['true_demand_pct']:.2f}%",
         f"{TAX['margin_lift']['true_demand_pct']:.2f}%", "Marginal"]]
shape = table(s, 0.6, 1.6, 12.1, rows, [2, 2.6, 1.6, 1.6, 2.4], 13, 0.4, bold_first=True)
for r, c in ((4, 2), (6, 2), (7, 3), (9, 2), (10, 2)):
    cell = shape.table.cell(r, c)
    cell.fill.fore_color.rgb = rgb("CDEFE6")
takeaway(s, "The only large gap is cold-start elasticity")

# ---------------------------------------------------------------------------- metrics
section("5. Metrics")
new_slide("5. Metrics", 2, "Overall, flow level and stage level")

overall = [[r["Stage"], r["Metric"], r["Graph-CAR"], r["Taxonomy"]] for r in FLOWS["overall"]]
for part, chunk, label in ((1, overall[:13], "data to elasticity"), (2, overall[13:], "forecast, pricing, sanity check")):
    s = new_slide(f"Overall metrics by stage ({part} of 2)", subtitle=f"Stages: {label}")
    table(s, 0.6, 1.6, 12.1, [["Stage", "Metric", "Graph-CAR", "Taxonomy"]] + chunk, [2.4, 5, 2.4, 2.3], 12, 0.36)


def flow_stats(cold):
    out = {}
    for m in ("graph_car", "taxonomy"):
        rows_ = [r for r in OPT[m] if r["is_cold"] == cold]
        change = sum(r["optimal_price"] / r["current_price"] - 1 for r in rows_) / len(rows_)
        out[m] = (change, sum(abs(r["optimal_price"] / r["current_price"] - 1) > band - 0.005 for r in rows_) / len(rows_),
                  sum(r["true_profit_lift"] < 0 for r in rows_) / len(rows_))
    return out


warm_f, cold_f = flow_stats(False), flow_stats(True)
s = new_slide("Flow level: warm path against cold-start path", subtitle="The same stages, measured separately for each path")
rows = [["Flow metric", "Warm: Graph-CAR", "Warm: Taxonomy", "Cold: Graph-CAR", "Cold: Taxonomy"],
        ["SKUs", "540", "540", "60", "60"],
        ["Elasticity MAE", "0.083", "0.085", f"{CAR['cold_elasticity']['mae']:.3f}", f"{TAX['cold_elasticity']['mae']:.3f}"],
        ["90% interval coverage", pct(CAR['warm_elasticity']['coverage90']), pct(TAX['warm_elasticity']['coverage90']),
         pct(CAR['cold_elasticity']['coverage90']), pct(TAX['cold_elasticity']['coverage90'])],
        ["Mean interval width", f"{CAR['warm_elasticity']['mean_hdi_width']:.2f}", f"{TAX['warm_elasticity']['mean_hdi_width']:.2f}",
         f"{CAR['cold_elasticity']['mean_hdi_width']:.2f}", f"{TAX['cold_elasticity']['mean_hdi_width']:.2f}"],
        ["Forecast WAPE", f"{CAR['warm_oos']['wape']:.3f}", f"{TAX['warm_oos']['wape']:.3f}",
         f"{CAR['cold_demand']['wape']:.3f}", f"{TAX['cold_demand']['wape']:.3f}"],
        ["Average price change"] + [f"{100 * f[m][0]:+.1f}%" for f in (warm_f, cold_f) for m in ("graph_car", "taxonomy")],
        ["Share at price limit"] + [pct(f[m][1], 0) for f in (warm_f, cold_f) for m in ("graph_car", "taxonomy")],
        ["Share losing true profit"] + [pct(f[m][2], 0) for f in (warm_f, cold_f) for m in ("graph_car", "taxonomy")]]
table(s, 0.6, 1.65, 12.1, rows, [3, 2, 2, 2, 2], 13, 0.45, bold_first=True)
takeaway(s, "New products carry about four times the elasticity uncertainty of existing ones, so price them cautiously")

s = new_slide("Stage level: what each example measured", subtitle="Two warm and two cold-start products, stage by stage")
rows = [["Stage"] + [f"{f['label']} ({f['sku_id']})" for f in FLOWS["examples"]]]
for i, st_ in enumerate(FLOWS["examples"][0]["stages"]):
    rows.append([st_["title"]] + [f["stages"][i]["summary"].replace(", description and attributes only", "")
                                  .replace("not applicable, no observed prices", "not applicable")
                                  for f in FLOWS["examples"]])
table(s, 0.6, 1.65, 12.1, rows, [2.1, 2.5, 2.5, 2.5, 2.5], 13, 0.62, bold_first=True)
takeaway(s, "Examples chosen by estimated elasticity percentile (warm 10th and 90th, cold 25th and 75th), not by outcome")

# ---------------------------------------------------------------------------- example flows
section("6. Example flows")
new_slide("6. Example flows", 2, "Four products traced through the whole pipeline")
READING = {
    0: "Very price sensitive. Both models find the truth; a small price cut is near the best and adds little profit.",
    1: "Barely sensitive. The naive estimate even has the wrong sign. The price rises to the +20% limit.",
    2: "Never sold. Graph-CAR is much closer to the truth than the subcategory average, and forecasts better.",
    3: "Never sold. Both models overstate sensitivity. The price still rises to the limit and gains profit."}
KEYS = {"data": ["Training rows", "Mean weekly units per store", "Price variation (CV)", "List price"],
        "graph": ["Neighbours", "Weighted degree", "Weight in own department", "Weight on same hidden archetype"],
        "control": ["OLS elasticity (biased)", "With control function", "True elasticity", "First-stage residuals"],
        "elasticity": ["Graph-CAR 90% HDI", "Taxonomy 90% HDI", "Graph-CAR abs. error", "Taxonomy abs. error"],
        "forecast": ["Graph-CAR WAPE", "Taxonomy WAPE", "Graph-CAR RMSE", "Taxonomy RMSE"],
        "price": ["Price change", "Profit lift, model belief", "Profit lift, true demand", "At guardrail"]}
for n, flow in enumerate(FLOWS["examples"]):
    s = new_slide(f"{flow['label']}: {flow['name']}",
                  subtitle=f"{flow['sku_id']}, {flow['department']}, {'no sales history' if flow['is_cold'] else 'has sales history'}")
    for i, stage in enumerate(flow["stages"]):
        x, y = 0.6 + (i % 3) * 4.13, 1.6 + (i // 3) * 2.35
        card(s, x, y, 3.85, 2.2)
        circle(s, x + 0.15, y + 0.13, 0.42, i + 1, ORANGE if flow["is_cold"] else BLUE, 13)
        text(s, x + 0.68, y + 0.13, 3.05, 0.42, stage["title"], 14, NAVY, True, anchor=MSO_ANCHOR.MIDDLE)
        summary = stage["summary"].replace("Graph-CAR", "CAR")
        text(s, x + 0.18, y + 0.65, 3.55, 0.5, summary, 12, INK, True)
        pairs = [f"{k}: {stage['metrics'][k]}" for k in KEYS[stage["key"]] if k in stage["metrics"]]
        text(s, x + 0.18, y + 1.22, 3.55, 0.95, "\n".join(pairs), 11, MUTED)
    takeaway(s, READING[n], 6.38)

# ---------------------------------------------------------------------------- stories
section("7. Workbench scenarios")
new_slide("7. Workbench scenarios", 2, "A category manager's week, told with the application screens")
STORIES = [
    ("Monday: can I trust this model?", "tab1_overview.png", (60, 250, 1540, 815), "story_overview",
     "Before using any price, the manager checks how the model did against the baseline.",
     [("Screen: ", "Overview tab."), ("Sees: ", "cold-start error 0.383, warm forecast error 45%, 89.6% coverage."),
      ("Decides: ", "trust it mainly for new items; treat the margin lift carefully.")]),
    ("Tuesday: which products behave like this one?", "tab2_graph_explorer.png", (60, 250, 1540, 790), "story_graph",
     "A cereal line is under review and the manager wants its closest relatives.",
     [("Screen: ", "Graph Explorer."), ("Sees: ", "neighbours from other departments, and which signal links each."),
      ("Decides: ", "whether the links make business sense before relying on them.")]),
    ("Wednesday: how sure are we?", "tab3_elasticity_diagnostics.png", (60, 425, 1540, 985), "story_diag",
     "An analyst questions a sensitivity figure and asks for its range.",
     [("Screen: ", "Elasticity Diagnostics."), ("Sees: ", "wide ranges for new items, tight ranges for established ones."),
      ("Decides: ", "where a price test is worth running to narrow the range.")]),
    ("Thursday: we are launching a new granola", "tab4_cold_start_simulator.png", (60, 750, 1540, 1250), "story_cold",
     "No sales exist yet. The manager types a description, brand, pack and tags.",
     [("Screen: ", "Cold-Start Simulator."), ("Sees: ", "elasticity -1.72 (90% range -2.45 to -1.00) and close neighbours."),
      ("Watch: ", "the top neighbours share the brand but sit in Personal Care; check before accepting.")]),
    ("Friday: what price should we set?", "tab5_price_optimizer.png", (60, 440, 1540, 990), "story_price",
     "Cost has moved, and there is a margin floor and a limit on price changes.",
     [("Screen: ", "Price Optimizer."), ("Sees: ", "4.62 to 4.48, about 54 more units a week, profit +0.1%."),
      ("Decides: ", "the profit curve is flat here, so a change is optional.")]),
    ("Review: walk one product end to end", "tab6_end_to_end_flow.png", (60, 1305, 1540, 1655), "story_flow",
     "For the monthly review the manager shows how each number was produced.",
     [("Screen: ", "End-to-End Flow."), ("Sees: ", "four products side by side across six steps."),
      ("Decides: ", "which recommendations to accept and which to test first.")])]
for title, source, box, name, setup, points in STORIES:
    s = new_slide(title, subtitle=setup)
    path = asset(f"screenshots/{source}", name, box)
    picture(s, path, 0.6, 1.5, 12.1, 3.75, f"Workbench screenshot: {title}")
    for i, (lead, rest) in enumerate(points):
        x = 0.6 + i * 4.13
        card(s, x, 5.4, 3.85, 1.5)
        text(s, x + 0.2, 5.5, 3.45, 0.3, lead.strip(": "), 15, BLUE, True)
        text(s, x + 0.2, 5.85, 3.5, 1.0, rest[0].upper() + rest[1:], 14)

s = new_slide("Scenario summary: which screen answers which question")
table(s, 0.6, 1.4, 12.1, [
    ["Business question", "Screen", "Model output used", "Caution"],
    ["Is the model reliable?", "Overview", "Benchmark metrics", "Synthetic data"],
    ["What is similar to this item?", "Graph Explorer", "Similarity graph", "Check cross-category links"],
    ["How certain is the elasticity?", "Diagnostics", "Posterior ranges", "Ranges slightly narrow"],
    ["How will a new item respond?", "Cold-Start Simulator", "CAR conditional", "Wide range"],
    ["What price maximises profit?", "Price Optimizer", "Posterior profit curve", "Guardrail often binds"],
    ["How was this produced?", "End-to-End Flow", "All stage metrics", "Examples are illustrative"]],
      [3.6, 2.6, 2.8, 3], 14, 0.5, bold_first=True)

# ---------------------------------------------------------------------------- close
section("8. Conclusions")
s = new_slide("Limitations and next steps")
card(s, 0.6, 1.45, 5.9, 4.75)
text(s, 0.85, 1.65, 5.4, 0.45, "Limitations", 20, ORANGE, True)
bullets(s, 0.85, 2.3, 5.45, 3.8, [
    "Synthetic data; instrument assumptions hold by construction.", "Text embeddings only, no images.",
    "First-stage uncertainty is not propagated; intervals are somewhat narrow.",
    "Own-price effects only: no cannibalisation or cross-price effects.",
    "The CAR solver will not scale unchanged to very large catalogues.",
    "The API has no authentication and runs on localhost."], 15)
card(s, 6.8, 1.45, 5.9, 4.75)
text(s, 7.05, 1.65, 5.4, 0.45, "Suggested next steps", 20, TEAL, True)
bullets(s, 7.05, 2.3, 5.45, 3.8, [
    ("Validate on real data: ", "hold out past product launches and compare both priors."),
    ("Audit instruments: ", "check that cost and lagged price do not drive demand directly."),
    ("Review the guardrail: ", "it currently decides most prices."),
    ("Price-test cautiously: ", "start with items whose ranges are tight."),
    ("Extend: ", "add cross-price effects and image embeddings.")], 15)
takeaway(s, "Next decision: whether to fund a test on real transaction history")

# ---------------------------------------------------------------------------- appendix
section("9. Appendix")
new_slide("Appendix", 2, "Formulas, settings, interfaces, glossary and abbreviations")

FORMULAS = [
    ("A1. Formulas: graph, bias correction and demand", [
        ("Similarity fusion", "W_ij = Σ_m α̃_m W(m)_ij,   α̃_m = α_m / Σ_r α_r,   W ← (W + Wᵀ)/2,   W_ii = 0",
         "α_m base weight of signal m; only signals available for SKU i are summed."),
        ("Basket signal", "max(0, log[P(i,j) / (P(i)P(j))]) / (−log P(i,j))",
         "P(i,j) share of baskets containing both; kept when at least 5 baskets."),
        ("First stage", "v̂_ist = log P_ist − predicted log P_ist (cost, lagged price, freight, controls)",
         "v̂ is the control-function residual for SKU i, store s, week t."),
        ("Demand", "log(Q_ist + 1) ~ Normal(α_i + γ_s + β_i log(P_ist / P⁰_i) + δ v̂_ist + X_ist θ, σ²)",
         "Q units, α SKU level, γ store effect, β elasticity, P⁰ list price, X controls.")]),
    ("A2. Formulas: priors, cold start, pricing and accuracy", [
        ("CAR prior", "β ~ Normal(μ0·1, τ² (D − ρW)⁻¹),   μ0 ~ N(−1.5, 1), ρ ~ U(0, 0.99), τ ~ HalfNormal(0.5)",
         "D diagonal degree matrix; ρ pooling strength; τ spread."),
        ("Cold start", "β_u ~ Normal(μ0 + ρ Σ_j W̃_uj (β_j − μ0), τ²/d_u),   W̃_uj = W_uj / d_u",
         "u new SKU; j its warm neighbours; d_u total similarity."),
        ("Optimisation", "P* = argmax (1/S) Σ_s (P − c) E[Q(P) | draw s],   subject to (P − c)/P ≥ m_min",
         "c unit cost; S posterior draws; price within ±20% of current."),
        ("Accuracy", "WAPE = Σ|Q − Q̂| / ΣQ;   RMSE = √mean((Q − Q̂)²);   MAE_β = mean|β̂ − β_true|",
         "Coverage = share of true values inside the 90% interval.")])]
for title, blocks in FORMULAS:
    s = new_slide(title)
    for i, (name, formula, meaning) in enumerate(blocks):
        y = 1.35 + i * 1.38
        card(s, 0.6, y, 12.1, 1.22)
        text(s, 0.85, y + 0.12, 3, 0.35, name, 15, NAVY, True)
        text(s, 0.85, y + 0.48, 11.7, 0.35, formula, 15, INK)
        text(s, 0.85, y + 0.86, 11.7, 0.3, meaning, 12, MUTED)

s = new_slide("A3. Settings and hidden archetypes")
table(s, 0.6, 1.35, 5.6, [["Setting", "Value"], ["Embedding model", "all-MiniLM-L6-v2"],
                          ["Neighbours per signal", "15"], ["Minimum basket support", "5"],
                          ["Minimum neighbours (floor)", "3"], ["NUTS", "4 chains × (1,000 + 1,000)"],
                          ["SVI steps", "6,000"], ["Price limit / margin floor", "±20% / 15%"],
                          ["Price grid", "401 points plus refinement"], ["Random seed", "42"]], [3, 3], 12, 0.4)
table(s, 6.5, 1.35, 6.2, [["Archetype (hidden)", "Mean elasticity used to simulate"], ["Value staple", "-2.8"],
                          ["Stock-up bulk", "-2.4"], ["Family essentials", "-2.0"], ["Impulse treat", "-1.8"],
                          ["Seasonal entertaining", "-1.6"], ["Health conscious", "-1.3"], ["Premium loyal", "-0.8"],
                          ["Convenience grab", "-0.7"]], [3, 3], 12, 0.4)
text(s, 0.6, 5.55, 12.1, 0.6, "Each SKU's true elasticity is 85% its archetype and 15% its taxonomy group, plus noise, "
     "in the main scenario.", 14, MUTED)

s = new_slide("A4. API endpoints and files")
table(s, 0.6, 1.35, 12.1, [["Endpoint", "Returns"], ["GET /health", "GPU status, checkpoints, graph statistics"],
                           ["GET /api/v1/sku/<id>/neighbors", "Neighbours by signal and posterior elasticity"],
                           ["POST /api/v1/predict/demand", "Demand mean, P10, P50, P90"],
                           ["POST /api/v1/cold-start/infer", "Elasticity for a new product, optional price"],
                           ["POST /api/v1/optimize/price", "Constrained best price with expected units and profit"]],
      [4, 8], 13, 0.4, bold_first=True)
table(s, 0.6, 4.0, 12.1, [["Folder under outputs/", "Content"], ["data, graph, models", "Simulated data, similarity matrices, posterior draws"],
                          ["feature_visualizations, plots", "300 DPI charts"], ["metrics", "Benchmark, elasticities, optimisation and flow metrics"],
                          ["screenshots, logs", "Workbench captures; run, training, API and GPU logs"],
                          ["scenarios/taxonomy", "The sanity run"]], [4, 8], 13, 0.4, bold_first=True)

DOMAIN = [
    ("SKU", "One distinct sellable item, such as a specific brand and pack size."),
    ("Own-price elasticity", "Percentage change in units sold for a 1% change in that item's price."),
    ("Elastic / inelastic", "Sensitive (below -1) or insensitive (between -1 and 0) to price."),
    ("Cold start", "Estimating for a product that has no sales history."),
    ("Warm SKU", "A product with sales history used to fit the models."),
    ("Taxonomy", "The merchandising tree: department, category, subcategory."),
    ("Basket", "The set of items bought together on one receipt."),
    ("Gross margin", "(Price - cost) / price."),
    ("Guardrail", "A business limit on how far a price may move."),
    ("Promo", "A temporary promotion, here a discount of about 12% in price terms."),
    ("Cannibalisation", "One product's sales taking from another's; not modelled here."),
    ("Holdout", "Data hidden from training and used only to test.")]
STAT = [
    ("Prior / posterior", "Belief before seeing data / updated belief after seeing it."),
    ("Pooling", "Letting related items share information to steady estimates."),
    ("CAR", "A prior where each value is pulled toward its neighbours' values."),
    ("Hierarchical model", "Groups nested in groups, each drawn around its parent."),
    ("Endogeneity", "Price reacting to demand, which biases simple estimates."),
    ("Instrument", "A variable that moves price but not demand directly."),
    ("Control function", "Adding the first-stage residual to remove that bias."),
    ("Credible interval (HDI)", "Range holding the value with stated probability, here 90%."),
    ("Coverage", "How often the interval really contains the truth."),
    ("Embedding", "A list of numbers capturing the meaning of a text."),
    ("Similarity graph", "Products as points, links weighted by likeness."),
    ("Divergence", "A sampler warning that results may be unreliable.")]
for title, terms in (("A5. Glossary: retail and pricing terms", DOMAIN), ("A6. Glossary: modelling terms", STAT)):
    s = new_slide(title)
    table(s, 0.6, 1.35, 12.1, [["Term", "Meaning"]] + [list(t) for t in terms], [3, 9], 13, 0.4, bold_first=True)

ABBR = [("API", "Application Programming Interface"), ("CAR", "Conditional Autoregressive"), ("CF", "Control Function"),
        ("CPU / GPU", "Central / Graphics Processing Unit"), ("CUDA", "NVIDIA's GPU computing platform"),
        ("CV", "Coefficient of Variation"), ("DPI", "Dots Per Inch"), ("E2E", "End to End"),
        ("EDA", "Exploratory Data Analysis"), ("ELBO", "Evidence Lower Bound (SVI objective)"),
        ("ESS", "Effective Sample Size"), ("GMRF", "Gaussian Markov Random Field"), ("HDI", "Highest Density Interval")]
ABBR2 = [("MAE", "Mean Absolute Error"), ("MCMC", "Markov Chain Monte Carlo"), ("NUTS", "No-U-Turn Sampler"),
         ("OLS", "Ordinary Least Squares"), ("OOS", "Out Of Sample"), ("P10 / P50 / P90", "10th, 50th, 90th percentile"),
         ("PMI / PPMI", "(Positive) Pointwise Mutual Information"), ("R-hat", "Chain agreement statistic; near 1 is good"),
         ("RMSE", "Root Mean Squared Error"), ("SVI", "Stochastic Variational Inference"),
         ("UMAP", "Uniform Manifold Approximation and Projection"), ("VRAM", "Video (GPU) memory"),
         ("WAPE", "Weighted Absolute Percentage Error")]
s = new_slide("A7. Abbreviations")
for x, chunk in ((0.6, ABBR), (6.75, ABBR2)):
    table(s, x, 1.35, 5.95, [["Short", "Meaning"]] + [list(a) for a in chunk], [1.7, 4.3], 12, 0.37, bold_first=True)

# ---------------------------------------------------------------------------- contents and sections
entries = [(name, slides) for name, slides in SECTIONS if name != "Opening"]
for i, (name, slides) in enumerate(entries):
    col, row = divmod(i, 5)
    x, y = 0.6 + col * 6.2, 1.45 + row * 1.08
    box = card(toc_slide, x, y, 5.9, 0.92)
    box.click_action.target_slide = slides[0]
    circle(toc_slide, x + 0.2, y + 0.2, 0.52, "A" if name.startswith("9") else i + 1, BLUE, 15)
    label = text(toc_slide, x + 0.95, y + 0.14, 3.8, 0.38, name.split(". ", 1)[1], 18, NAVY, True)
    first = list(prs.slides).index(slides[0]) + 1
    text(toc_slide, x + 0.95, y + 0.54, 3.8, 0.3, f"{len(slides)} slide{'s' if len(slides) > 1 else ''}", 12, MUTED)
    text(toc_slide, x + 4.7, y + 0.28, 1.0, 0.38, str(first), 18, MUTED, align=PP_ALIGN.RIGHT)

P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
ext_lst = prs.part._element.find(qn("p:extLst"))
if ext_lst is None:
    ext_lst = etree.SubElement(prs.part._element, qn("p:extLst"))
ext = etree.SubElement(ext_lst, qn("p:ext"), uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
section_list = etree.SubElement(ext, f"{{{P14}}}sectionLst", nsmap={"p14": P14})
for name, slides in SECTIONS:
    node = etree.SubElement(section_list, f"{{{P14}}}section", name=name,
                            id="{" + str(uuid.uuid4()).upper() + "}")
    ids = etree.SubElement(node, f"{{{P14}}}sldIdLst")
    for slide in slides:
        etree.SubElement(ids, f"{{{P14}}}sldId", id=str(prs.slides._sldIdLst[list(prs.slides).index(slide)].id))

prs.save(DECK)
print(f"saved {DECK.relative_to(ROOT)} with {len(prs.slides)} slides")
