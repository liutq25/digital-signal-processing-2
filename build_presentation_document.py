from pathlib import Path
import json
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
ADV = ROOT / "results" / "advanced"
ASSETS = ROOT / "report_assets"
OUTPUT = ROOT / "项目实现与汇报详解.docx"
ASSETS.mkdir(exist_ok=True)

FONT_CN = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_CN_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
if FONT_CN.exists():
    font_manager.fontManager.addfont(str(FONT_CN))
    plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=str(FONT_CN)).get_name()]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "17365D"
BLUE = "2F75B5"
TEAL = "0F6B78"
PALE = "EAF2F8"
PALE2 = "F5F8FB"
GRAY = "666666"
LIGHT_BORDER = "D9D9D9"


def save_equation(name, latex, width=10.5, height=0.72):
    path = ASSETS / f"eq_{name}.png"
    fig = plt.figure(figsize=(width, height), facecolor="white")
    fig.text(0.5, 0.5, f"${latex}$", ha="center", va="center", fontsize=18, color="black")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.10, transparent=False)
    plt.close(fig)
    return path


def build_flowchart():
    path = ASSETS / "system_flow.png"
    fig, ax = plt.subplots(figsize=(13, 4.3), facecolor="white")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    boxes = [
        (0.25, 2.55, 1.65, 0.92, "含噪 RGB\n观测 y"),
        (2.18, 2.55, 1.75, 0.92, "去趋势与\n二维 Hann 窗"),
        (4.22, 2.55, 1.75, 0.92, "FFT 峰值检测\n给出频率初值"),
        (6.26, 2.55, 1.85, 0.92, "连续或二阶\n相位参数优化"),
        (8.40, 2.55, 1.85, 0.92, "加权最小二乘\n拟合 RGB 幅相"),
        (10.54, 2.55, 1.85, 0.92, "重建并减去\n周期干扰 s"),
        (7.15, 0.65, 1.75, 0.92, "Haar MAD\n估计残余 σ"),
        (9.35, 0.65, 1.75, 0.92, "RGB 与 σ 图\n输入 DRUNet"),
        (11.45, 0.65, 1.30, 0.92, "最终恢复\n图像"),
    ]
    for i, (x, y, w, h, label) in enumerate(boxes):
        color = "#DCEAF7" if i < 6 else "#DDF1ED"
        edge = "#2F75B5" if i < 6 else "#0F6B78"
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, linewidth=1.8))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=12, color="#152238")
    for i in range(5):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i+1][0]
        ax.annotate("", xy=(x2, 3.01), xytext=(x1, 3.01), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334E68"))
    ax.annotate("", xy=(8.02, 1.57), xytext=(11.46, 2.55), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334E68", connectionstyle="arc3,rad=-0.25"))
    ax.annotate("", xy=(9.35, 1.11), xytext=(8.90, 1.11), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334E68"))
    ax.annotate("", xy=(11.45, 1.11), xytext=(11.10, 1.11), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334E68"))
    ax.text(6.5, 4.0, "显式 DSP 干扰建模与学习型随机噪声先验协同", ha="center", va="center", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def build_metric_charts():
    linear = json.loads((ADV / "summary.json").read_text(encoding="utf-8"))["summary"]
    quadratic = json.loads((ADV / "quadratic_summary.json").read_text(encoding="utf-8"))
    holdout = json.loads((ADV / "holdout_summary.json").read_text(encoding="utf-8"))
    keys = ["gaussian", "grid", "offgrid", "clipped", "chirp"]
    labels = ["仅高斯", "整数条纹", "非整数条纹", "截断量化", "变频条纹"]
    series = {
        "单 CNN": [linear[k]["CNN"]["psnr"] for k in keys],
        "FFT 单点 + CNN": [linear[k]["Bin + CNN"]["psnr"] for k in keys],
        "连续一阶 + CNN": [linear[k]["Continuous + CNN"]["psnr"] for k in keys],
        "连续二阶 + CNN": [quadratic[k]["quadratic"] for k in keys],
    }
    path1 = ASSETS / "development_psnr.png"
    x = np.arange(len(keys)); width = 0.19
    colors = ["#A8B4C2", "#7DA7D9", "#2F75B5", "#0F6B78"]
    fig, ax = plt.subplots(figsize=(12, 5.6), facecolor="white")
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i-1.5)*width, vals, width, label=name, color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels); ax.set_ylabel("平均 PSNR  dB")
    ax.set_ylim(10, 35); ax.grid(axis="y", alpha=.2); ax.legend(ncol=2, frameon=False, loc="upper center")
    ax.set_title("50 个开发案例的配对结果", fontsize=16, weight="bold")
    fig.tight_layout(); fig.savefig(path1, dpi=220, bbox_inches="tight"); plt.close(fig)

    path2 = ASSETS / "holdout_psnr.png"
    names = ["输入", "单 CNN", "一阶 + CNN", "二阶 + CNN"]
    vals = [holdout["random_quadratic"][n] for n in ["Input", "CNN", "Linear", "Quadratic"]]
    fig, ax = plt.subplots(figsize=(10.5, 5.3), facecolor="white")
    bars = ax.bar(names, vals, color=["#A8B4C2", "#7DA7D9", "#2F75B5", "#0F6B78"], width=.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+.35, f"{v:.2f} dB", ha="center", fontsize=11, weight="bold")
    ax.set_ylim(10, 33); ax.set_ylabel("平均 PSNR  dB"); ax.grid(axis="y", alpha=.2)
    ax.set_title("20 个工程留出案例中的随机变频混合噪声", fontsize=16, weight="bold")
    fig.tight_layout(); fig.savefig(path2, dpi=220, bbox_inches="tight"); plt.close(fig)
    return path1, path2


def build_holdout_failure():
    path = ASSETS / "holdout_0048_failure.png"
    from demo_restoration import read
    from restoration import Restorer, estimate_sigma
    from spectral_estimation import estimate_interference
    from utils.metrics import calculate_psnr

    clean_path = sorted((ROOT / "data" / "test_clean").glob("*.png"))[48]
    clean = read(clean_path)
    scale = min(1, 256 / max(clean.shape[:2]))
    if scale < 1:
        clean = cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = clean.shape[:2]
    yy, xx = np.mgrid[:h, :w]; yy, xx = yy/h-.5, xx/w-.5
    index = 8
    rng = np.random.default_rng(20260915 + index)
    sigma = float(rng.uniform(.05, .20))
    noise = rng.normal(0, sigma, clean.shape).astype("float32")
    stripe = np.zeros_like(clean)
    for _ in range(1 + index % 3):
        ky, kx = rng.uniform(10, 35, 2) * rng.choice([-1, 1], 2)
        qyy, qxx = rng.uniform(-3, 3, 2); qxy = float(rng.uniform(-1.5, 1.5))
        phase = rng.uniform(-np.pi, np.pi, 3); amplitude = rng.uniform(.08, .20, 3)
        angle = 2*np.pi*(ky*yy+kx*xx+qyy*yy**2+qxx*xx**2+qxy*xx*yy)
        stripe += (amplitude*np.cos(angle[:, :, None]+phase)).astype("float32")
    y = clean + noise + stripe
    model = Restorer()
    outputs = {"参考图": clean, "观测图": y.clip(0, 1)}
    for label, order in [("一阶 + CNN", 1), ("二阶 + CNN", 2)]:
        filtered, _ = estimate_interference(y, phase_order=order)
        outputs[label] = model.denoise(filtered, estimate_sigma(filtered))
    psnr = {k: calculate_psnr(v, clean) for k, v in outputs.items() if k != "参考图"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), facecolor="#101827")
    for ax, (label, img) in zip(axes, outputs.items()):
        ax.imshow(img.clip(0, 1)); ax.axis("off")
        title = label if label == "参考图" else f"{label}\n{psnr[label]:.2f} dB"
        ax.set_title(title, color="white", fontsize=12)
    fig.suptitle("留出图 0048 失败案例  三组变频干扰只检测到一组", color="white", fontsize=15)
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)
    return path


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd"); tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=110, start=120, bottom=110, end=120):
    tc = cell._tc; tcPr = tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar"); tcPr.append(tcMar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}"); tcMar.append(node)
        node.set(qn("w:w"), str(v)); node.set(qn("w:type"), "dxa")


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = tblPr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders"); tblPr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        elem = OxmlElement(f"w:{edge}")
        elem.set(qn("w:val"), "single"); elem.set(qn("w:sz"), "6")
        elem.set(qn("w:space"), "0"); elem.set(qn("w:color"), LIGHT_BORDER)
        borders.append(elem)


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr(); tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true"); trPr.append(tblHeader)


def set_run_font(run, name="Microsoft YaHei", size=None, bold=None, color=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    if size is not None: run.font.size = Pt(size)
    if bold is not None: run.bold = bold
    if color is not None: run.font.color.rgb = RGBColor.from_string(color)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar"); fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText"); instrText.set(qn("xml:space"), "preserve"); instrText.text = " PAGE "
    fldChar2 = OxmlElement("w:fldChar"); fldChar2.set(qn("w:fldCharType"), "end")
    run._r.extend([fldChar1, instrText, fldChar2])


def keep_with_next(paragraph):
    pPr = paragraph._p.get_or_add_pPr(); keep = OxmlElement("w:keepNext"); pPr.append(keep)


def add_caption(doc, text):
    p = doc.add_paragraph(style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text); set_run_font(r, size=9, color=GRAY)
    keep_with_next(p)
    return p


def add_figure(doc, path, caption, width=6.9):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(3)
    shape = p.add_run().add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("descr", caption)
    shape._inline.docPr.set("title", caption)
    keep_with_next(p)
    add_caption(doc, caption)


def add_table(doc, headers, rows, widths=None, font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table); set_repeat_table_header(table.rows[0])
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]; cell.text = h; set_cell_shading(cell, NAVY)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER; set_cell_margins(cell)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs: set_run_font(r, size=font_size, bold=True, color="FFFFFF")
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value); cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cells[i])
            if ri % 2: set_cell_shading(cells[i], PALE2)
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs: set_run_font(r, size=font_size)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths): row.cells[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_bullets(doc, items, level=0):
    for item in items:
        p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(item); set_run_font(r, size=10.5)


def add_speaker_note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.right_indent = Cm(0.4)
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(7)
    r1 = p.add_run("汇报时可以这样讲  "); set_run_font(r1, size=10, bold=True, color=TEAL)
    r2 = p.add_run(text); set_run_font(r2, size=10, color="333333")


def add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    keep_with_next(p)
    return p


def add_body(doc, text, bold_lead=None):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.25
    if bold_lead and text.startswith(bold_lead):
        r = p.add_run(bold_lead); set_run_font(r, size=10.5, bold=True)
        text = text[len(bold_lead):]
    r = p.add_run(text); set_run_font(r, size=10.5)
    return p


def page_break(doc):
    doc.add_page_break()


def configure_doc():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5); section.page_height = Inches(11)
    section.top_margin = Inches(.65); section.bottom_margin = Inches(.62)
    section.left_margin = Inches(.72); section.right_margin = Inches(.72)
    section.header_distance = Inches(.25); section.footer_distance = Inches(.28)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Microsoft YaHei"; normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5); normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.22
    normal.paragraph_format.space_after = Pt(5)
    title = styles["Title"]
    title.font.name = "Microsoft YaHei"; title._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    title.font.size = Pt(27); title.font.bold = True; title.font.color.rgb = RGBColor(0, 0, 0)
    title_ppr = title._element.get_or_add_pPr()
    title_border = title_ppr.find(qn("w:pBdr"))
    if title_border is not None:
        title_ppr.remove(title_border)
    for name, size in (("Heading 1", 17), ("Heading 2", 13), ("Heading 3", 11.5)):
        st = styles[name]; st.font.name = "Microsoft YaHei"; st._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        st.font.size = Pt(size); st.font.bold = True; st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.space_before = Pt(11 if name == "Heading 1" else 8)
        st.paragraph_format.space_after = Pt(5)
    cap = styles["Caption"]
    cap.font.name = "Microsoft YaHei"; cap._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    cap.font.size = Pt(9); cap.font.color.rgb = RGBColor.from_string(GRAY)
    footer = section.footer
    add_page_number(footer.paragraphs[0])
    return doc


def main():
    flow = build_flowchart()
    dev_chart, hold_chart = build_metric_charts()
    failure = build_holdout_failure()
    eq_model = save_equation("model", r"y_c(u,v)=x_c(u,v)+\sum_{j=1}^{K}[a_{jc}\cos\phi_j(u,v)+b_{jc}\sin\phi_j(u,v)]+n_c(u,v)")
    eq_score = save_equation("score", r"R(k,l)=\frac{A(k,l)}{\operatorname{median}_{9\times 9}A(k,l)+\varepsilon}")
    eq_wls = save_equation("wls", r"\widehat C(f)=(B_f^{T}WB_f)^{-1}B_f^{T}WY")
    eq_obj = save_equation("objective", r"\widehat f=\arg\min_f\left\|W^{1/2}(Y-B_f\widehat C(f))\right\|_F^2")
    eq_quad = save_equation("quad", r"\phi(\xi,\eta)=2\pi[k_x\xi+k_y\eta+q_{xx}\xi^2+q_{yy}\eta^2+q_{xy}\xi\eta]")
    eq_if = save_equation("if", r"f_x=\frac{k_x+2q_{xx}\xi+q_{xy}\eta}{W},\qquad f_y=\frac{k_y+2q_{yy}\eta+q_{xy}\xi}{H}")
    eq_mad = save_equation("mad", r"d=\frac{y_{00}-y_{01}-y_{10}+y_{11}}{2},\qquad \widehat\sigma=\frac{\operatorname{median}|d-\operatorname{median}(d)|}{0.67448975}")

    doc = configure_doc()

    # Cover
    p = doc.add_paragraph(style="Title"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("基于多项式相位干扰估计与噪声条件卷积网络的图像混合噪声去除")
    p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p2.add_run("数字信号处理课程大作业  项目实现说明与汇报讲稿"); set_run_font(r, size=15, bold=True, color=NAVY)
    p3 = doc.add_paragraph(); p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p3.add_run("DSP 建模  连续频率估计  二阶相位扩展  DRUNet 去噪"); set_run_font(r, size=11, color=GRAY)
    add_figure(doc, ADV / "quadratic_chirp.jpg", "核心展示  一阶相位模型失败时 二阶相位模型将 15.26 dB 提升至 29.71 dB", width=7.0)
    add_table(doc, ["代表实验", "基线", "最终结果", "平均提升"], [
        ["非整数频率条纹", "FFT 单点 + CNN  17.86 dB", "连续一阶 + CNN  29.16 dB", "+11.30 dB"],
        ["变频条纹", "连续一阶 + CNN  15.22 dB", "连续二阶 + CNN  27.68 dB", "+12.46 dB"],
        ["留出集随机变频", "单 CNN  17.24 dB", "连续二阶 + CNN  29.50 dB", "+12.26 dB"],
    ], widths=[1.55, 1.9, 1.9, 1.2], font_size=9)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("实验于 2026 年 9 月 20 日在 CPU 环境完整复现"); set_run_font(r, size=9.5, color=GRAY)

    page_break(doc)
    add_heading(doc, "1 项目结论与汇报主线", 1)
    add_body(doc, "本项目解决的是随机噪声与周期条纹同时存在的混合退化问题。单独使用通用 CNN 时，网络能够抑制宽带随机噪声，却往往保留强烈的规则条纹；只在二维 FFT 上削弱整数频点，又会在真实频率落在两个 DFT 频点之间时留下明显的频谱泄漏。最终方案将两类噪声分开建模：DSP 前端负责解释并重建周期干扰，噪声条件 CNN 负责剩余的宽带随机噪声。")
    add_body(doc, "项目最重要的技术递进不是简单增加网络层数，而是从 FFT 单频点基线升级到连续一阶相位估计，再扩展到二阶多项式相位。每一步都对应一个明确的失败现象：整数频点方法无法覆盖旁瓣；一阶固定频率模型无法描述空间变频条纹；二阶模型通过瞬时空间频率随位置变化来解决这类案例。")
    add_heading(doc, "建议的上台叙事", 2)
    add_bullets(doc, [
        "先展示被条纹完全覆盖的输入图，再展示最终恢复图，让观众先看到问题难度与视觉差异。",
        "随后解释为什么单 CNN 和 FFT 单点方法仍失败，把方法升级与可见现象直接对应起来。",
        "用变量投影说明我们不是依赖干净参考图寻找频率，而是只从观测图估计频率、幅度和相位。",
        "最后用 50 个开发案例与 20 个留出案例证明结果不是单张图偶然成功，并主动展示 0048 失败案例。",
    ])
    add_speaker_note(doc, "我们的工作重点不是重新发明 CNN，而是让可解释的数字信号处理模型负责结构化干扰，让 CNN 负责随机噪声。相同 CNN 下，只改变前端估计方法，非整数条纹平均提升 11.30 dB，这说明主要增益确实来自 DSP 模型。")
    add_heading(doc, "文档使用方式", 2)
    add_body(doc, "第 2 至第 8 节适合准备技术讲解，第 9 至第 11 节用于实验展示，第 12 节给出十分钟汇报稿，第 13 节整理老师可能追问的问题。正式上台时无需逐字朗读，可围绕图 1、图 4、图 7、图 8 和表 4 展开。")

    page_break(doc)
    add_heading(doc, "2 任务建模与方法选择", 1)
    add_heading(doc, "2.1 混合噪声模型", 2)
    add_body(doc, "对每个颜色通道 c，将观测图像表示为干净图像、周期干扰与随机噪声之和。不同颜色通道共享空间频率，因为条纹的几何方向通常一致；但各通道的幅度和相位可以不同，从而表达彩色条纹。")
    add_figure(doc, eq_model, "公式 1  RGB 混合噪声模型", width=6.8)
    add_body(doc, "其中 y 是观测图，x 是待恢复图像，n 近似为高斯随机噪声，周期项由若干组正弦和余弦构成。a 与 b 同时编码幅度和相位。若写成 A cos(φ-θ)，则 A 等于 sqrt(a²+b²)，θ 等于 atan2(b,a)。")
    add_heading(doc, "2.2 为什么采用 DSP 与 CNN 协同", 2)
    add_table(doc, ["方法", "擅长处理", "主要问题", "在本项目中的角色"], [
        ["FFT 单点抑制", "整数频点的窄带干扰", "非整数频率产生泄漏", "可解释基线"],
        ["连续相位估计", "固定频率的离散条纹", "不能表达变频条纹", "默认 DSP 前端"],
        ["二阶相位估计", "瞬时频率线性变化", "参数更多且可能过拟合", "进阶变频模式"],
        ["DRUNet", "宽带随机噪声与自然图像先验", "对强规则条纹泛化较弱", "后级随机噪声恢复"],
    ], widths=[1.25, 1.85, 1.75, 1.75], font_size=8.8)
    add_body(doc, "这种分工保留了传统 DSP 的可解释性，也利用 CNN 的非线性图像先验。系统按顺序处理，不把一次 CNN 前向传播描述成某个已知正则项的精确近端算子，也不声称整个流程具有统一能量函数的严格收敛证明。")

    page_break(doc)
    add_heading(doc, "3 完整系统流程", 1)
    add_figure(doc, flow, "图 1  从观测图到最终恢复图的完整处理流程", width=7.0)
    add_heading(doc, "3.1 推理阶段逐步说明", 2)
    add_table(doc, ["步骤", "输入与操作", "输出", "实现位置"], [
        ["1", "读取 RGB 浮点图像并检查尺寸与有限值", "归一化观测 y", "demo_restoration.py"],
        ["2", "平面去趋势并乘二维 Hann 窗", "稳定的检测图", "spectral_estimation.py"],
        ["3", "FFT 与局部中值背景比较", "候选共轭峰", "estimate_interference"],
        ["4", "L-BFGS-B 优化连续或二阶相位", "kx ky 与 q 参数", "estimate_interference"],
        ["5", "加权最小二乘拟合 RGB cos sin 系数", "周期干扰估计 s", "estimate_interference"],
        ["6", "从原观测减去估计干扰", "剩余随机噪声图", "estimate_interference"],
        ["7", "对角 Haar 高频系数 MAD", "噪声水平 σ", "estimate_sigma"],
        ["8", "RGB 与常量 σ 图拼成四通道输入", "DRUNet 恢复图", "Restorer.denoise"],
    ], widths=[.48, 2.75, 1.35, 1.75], font_size=8.3)
    add_body(doc, "检测阶段使用 Hann 窗，但最终恢复并不会把加窗图直接除窗。估计到相位参数后，程序在完整原始坐标上重建周期干扰并从原观测中减去，因此不会在图像边缘出现除以接近零窗值的问题。")
    add_speaker_note(doc, "这里最容易讲错的是窗函数。Hann 窗只帮助检测频率，不是最终滤波输出。真正被减掉的是在完整坐标上重新生成的正弦干扰。")

    page_break(doc)
    add_heading(doc, "4 频谱峰检测与非整数频率问题", 1)
    add_heading(doc, "4.1 有限采样为什么产生频谱泄漏", 2)
    add_body(doc, "有限尺寸图像相当于无限信号乘以矩形窗，空间域相乘会在频域产生卷积。当条纹在图像宽度或高度内不是整数个周期时，它的能量不会只落在一对 DFT 频点，而会扩散成主瓣与旁瓣。只衰减幅值最大的频点只能消除一小部分能量。")
    add_figure(doc, ADV / "window_leakage.png", "图 2  非整数频率泄漏以及矩形窗与 Hann 窗的差异", width=7.0)
    add_body(doc, "Hann 窗降低旁瓣，使候选峰更容易稳定定位，但同时会拓宽主瓣。它改善的是检测稳定性，不会突破有限长度带来的理论分辨率限制。相邻频率过近时仍可能无法分离。")
    add_heading(doc, "4.2 局部背景归一化", 2)
    add_body(doc, "程序对加窗后的 RGB 频谱幅度取通道均值，再用 9×9 局部中值估计频谱背景。峰值分数定义为频谱幅度与局部背景的比值。")
    add_figure(doc, eq_score, "公式 2  频谱异常峰的启发式显著度", width=4.7)
    add_body(doc, "候选点必须同时满足四个条件：分数大于 18、位于 5×5 局部极大值、距离直流频率足够远、没有落在已选峰及其共轭峰附近。最多估计 6 组干扰。分数 18 是固定经验阈值，不应称为严格的统计 p 值。")

    page_break(doc)
    add_heading(doc, "5 连续频率估计与变量投影", 1)
    add_heading(doc, "5.1 将参数分成线性与非线性两组", 2)
    add_body(doc, "给定一组候选频率 f 后，常数项、水平趋势、垂直趋势以及 cos 和 sin 的 RGB 系数都是线性的，可以一次求解。频率本身进入三角函数，是非线性参数。变量投影的核心是先解析求出线性系数，再只优化少量非线性参数。")
    add_figure(doc, eq_wls, "公式 3  给定频率后的加权最小二乘解", width=5.2)
    add_body(doc, "设计矩阵 B 包含 1、x-0.5、y-0.5、cosφ 和 sinφ。前三列吸收缓慢的亮度变化，避免天空渐变或照明趋势被误解释为周期干扰。权重矩阵 W 来自二维 Hann 窗。实现中使用线性方程求解，不显式计算矩阵逆。")
    add_figure(doc, eq_obj, "公式 4  消去线性变量后的连续频率目标函数", width=5.6)
    add_body(doc, "外层采用有界 L-BFGS-B 优化。在 FFT 初值附近正负 0.8 个频点内搜索 kx 与 ky，最多迭代 30 次。为了控制计算量，频率优化使用约 2 万个确定性抽样像素；得到频率后，再在全图上重新拟合 RGB 幅相。")
    add_heading(doc, "5.2 顺序估计与停止条件", 2)
    add_body(doc, "每估计出一组干扰，程序立即在全图上重建并减去它，然后重新计算剩余图像的频谱，继续寻找下一组峰。若没有任何候选峰则直接停止。这个过程是顺序参数估计，可能积累误差；它不是所有频率的联合全局优化，也不保证达到全局最优。")
    add_speaker_note(doc, "变量投影可以用一句话解释：把容易求的幅度和相位系数交给最小二乘，只让数值优化器搜索真正困难的频率参数，因此比把所有参数一起盲目优化更稳定。")

    page_break(doc)
    add_heading(doc, "6 二阶相位模型与空间变频条纹", 1)
    add_body(doc, "一阶相位对应整幅图频率不变的平行条纹。对于条纹间距随位置变化的 chirp 或部分摩尔纹，频谱能量会进一步展宽，一阶模型即使找到中心频率，也无法在整幅图上对齐相位。因此项目将相位扩展为以图像中心为原点的二阶多项式。")
    add_figure(doc, eq_quad, "公式 5  二阶多项式相位模型", width=6.0)
    add_figure(doc, eq_if, "公式 6  二阶相位对应的瞬时空间频率", width=6.2)
    add_body(doc, "kx 与 ky 表示图像中心的周期数；qxx 与 qyy 表示频率沿各轴线性变化；qxy 表示横纵坐标的耦合。q 全为零时模型退化为固定频率。程序将非线性变量从 2 个增加到 5 个，q 的搜索范围固定为 [-6,6]，最大迭代数提高到 60。")
    add_figure(doc, ADV / "quadratic_chirp.jpg", "图 3  一阶模型无法对齐变频条纹 二阶模型恢复到 29.71 dB", width=7.0)
    add_body(doc, "二阶模型不是默认替代一阶模型。固定频率场景中，多余自由度会带来约 0.02 至 0.07 dB 的平均损失，耗时也更高。因此真实图片默认使用 continuous，一旦已知存在变频条纹再显式选择 quadratic。")

    page_break(doc)
    add_heading(doc, "7 噪声水平估计与 CNN 后端", 1)
    add_heading(doc, "7.1 Haar MAD 噪声估计", 2)
    add_body(doc, "去除周期干扰后，程序用每个不重叠 2×2 区域的对角 Haar 高频系数估计随机噪声。该滤波器四个系数的平方和为 1，所以独立同分布高斯噪声通过滤波后仍保持方差 σ²。中位数绝对偏差对少量边缘和异常值比标准差更稳健。")
    add_figure(doc, eq_mad, "公式 7  对角 Haar 高频系数与 MAD 噪声估计", width=6.4)
    add_body(doc, "估计值以 [0,1] 归一化范围表示，例如 25/255 约为 0.098。细密纹理、JPEG 压缩、相关噪声和像素截断都会使高频系数不再由噪声主导，因此接口允许人工传入 sigma。")
    add_heading(doc, "7.2 DRUNet 输入与推理", 2)
    add_body(doc, "CNN 使用公开 DRUNet 彩色模型。输入包含 RGB 三通道与一张常量噪声水平图，共四通道；输出为三通道 RGB。网络采用 U-Net 形多尺度残差结构，通道数依次为 64、128、256、512，每层级 4 个残差块。推理前将尺寸复制填充到 8 的倍数，输出后裁回原尺寸。")
    add_table(doc, ["项目", "本实现"], [
        ["模型", "DRUNet color  UNetRes"],
        ["输入输出", "RGB + sigma map  四通道输入  三通道输出"],
        ["权重", "公开预训练 drunet_color.pth"],
        ["权重 SHA256", "479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4"],
        ["推理模式", "model.eval  requires_grad False  torch.inference_mode"],
        ["当前环境", "PyTorch 2.12.0 CPU  四线程"],
    ], widths=[1.45, 5.15], font_size=8.6)
    add_body(doc, "汇报时必须说明网络和权重来自公开 DPIR 项目，本课程没有从头训练 DRUNet。可归属于本项目的工作是混合噪声建模、连续和二阶相位估计器、频域检测、噪声估计、组合接口、实验设计与结果分析。")

    page_break(doc)
    add_heading(doc, "8 代码组织与复现方式", 1)
    add_table(doc, ["文件", "作用", "汇报时对应内容"], [
        ["spectral_estimation.py", "连续与二阶相位估计", "DSP 核心创新"],
        ["restoration.py", "频点基线  Haar MAD  DRUNet 封装", "完整恢复接口"],
        ["demo_restoration.py", "图片读取  参数解析  结果保存", "现场演示入口"],
        ["benchmark_advanced.py", "50 个开发案例", "一阶模型消融"],
        ["benchmark_chirp.py", "50 个一阶二阶配对案例", "二阶模型验证"],
        ["validate_holdout.py", "20 个工程留出案例", "冻结参数后的验证"],
        ["test_restoration.py", "9 个核心测试", "正确性保障"],
        ["build_course_results.py", "汇总表与展示页", "汇报材料生成"],
    ], widths=[1.75, 2.85, 2.0], font_size=8.5)
    add_heading(doc, "现场演示命令", 2)
    commands = [
        'python demo_restoration.py --noisy "输入图片.png" --method continuous --out results/demo_linear',
        'python demo_restoration.py --noisy "变频条纹.png" --method quadratic --out results/demo_quadratic',
        'python -m unittest test_restoration -v',
    ]
    for cmd in commands:
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(.55); p.paragraph_format.space_after = Pt(5)
        r = p.add_run(cmd); set_run_font(r, name="Consolas", size=9, color=NAVY)
    add_body(doc, "现场不建议重新运行全部 120 条评测，因为 CPU 环境需要数分钟。最稳妥的方式是先打开 results/advanced/course_showcase.html 展示完整结果，再运行一张 256 像素左右的图片作为实时演示。模型首次加载也应提前完成一次，避免系统缓存和杀毒扫描影响现场节奏。")
    add_heading(doc, "输入参数解释", 2)
    add_table(doc, ["参数", "含义", "建议"], [
        ["--method continuous", "连续固定频率模型", "默认选择"],
        ["--method quadratic", "二阶变频模型", "明确看到变频条纹时使用"],
        ["--no-periodic", "关闭周期干扰估计", "只有随机噪声或正常周期纹理时使用"],
        ["--sigma 25", "手动指定 25/255 噪声", "自动估计偏差较大时调整"],
    ], widths=[1.55, 2.3, 2.75], font_size=8.8)

    add_heading(doc, "9 实验设计与评价口径", 1)
    add_heading(doc, "9.1 开发集", 2)
    add_body(doc, "开发集包含 5 张自然图、2 档高斯噪声和 5 种条件，共 50 个配对案例。图像长边缩放到 256。两档标准差分别为 25/255 与 50/255，每档使用一个固定种子。五种条件为纯高斯、整数频率条纹、非整数频率条纹、非整数条纹加截断量化、空间变频 chirp。")
    add_heading(doc, "9.2 工程留出集", 2)
    add_body(doc, "留出集使用另外 10 张图，每张生成一个纯高斯案例和一个随机二阶相位混合噪声案例，共 20 个案例。随机噪声标准差在 0.05 至 0.20 之间；周期干扰包含 1 至 3 组，RGB 幅度、相位、中心频率和二阶系数均随机产生。算法参数冻结后运行。")
    add_heading(doc, "9.3 公平比较原则", 2)
    add_bullets(doc, [
        "所有方法接收同一观测图，使用同一个 DRUNet 权重。",
        "干净参考图只用于计算 PSNR 与 SSIM，不输入恢复算法。",
        "输入与输出在评分前统一截断到 [0,1]。",
        "合成真值频率只用于计算误差，不用于估计器初始化。",
        "失败案例不删除，摩托车和留出图 0048 都计入平均值。",
    ])
    add_heading(doc, "9.4 指标含义", 2)
    add_body(doc, "PSNR 反映像素均方误差，单位为 dB，越高越好；SSIM 衡量局部亮度、对比度和结构相似性，越接近 1 越好。由于显著条纹会影响大范围像素，本项目的 PSNR 差异与视觉差异一致。运行时间仅代表当前 CPU、四线程和长边 256 的设置。")
    add_speaker_note(doc, "重点强调配对实验：同一张干净图、同一份噪声、同一个 CNN，只替换前端方法。这样 11 dB 以上的差异才能归因到连续频率估计，而不是图像或网络不同。")

    page_break(doc)
    add_heading(doc, "10 实验结果与视觉证据", 1)
    add_figure(doc, dev_chart, "图 4  50 个开发案例的平均 PSNR", width=7.0)
    add_table(doc, ["条件", "单 CNN", "FFT 单点 + CNN", "连续一阶 + CNN", "连续二阶 + CNN"], [
        ["仅随机噪声", "29.19", "29.19", "29.19", "29.19"],
        ["整数频率条纹", "15.29", "29.18", "29.15", "29.08"],
        ["非整数频率条纹", "15.31", "17.86", "29.16", "29.13"],
        ["截断与量化", "15.80", "18.25", "26.60", "26.58"],
        ["空间变频条纹", "15.27", "15.27", "15.22", "27.68"],
    ], widths=[1.45, 1.0, 1.4, 1.4, 1.4], font_size=8.5)
    add_body(doc, "整数频率条件下，FFT 单点方案已足够准确，复杂模型没有额外收益。非整数频率条件下，连续一阶相对 FFT 单点平均提升 11.30 dB，10 个案例全部提升，频率误差中位数为 0.008 个 DFT bin。变频条件下，一阶模型没有改善，而二阶模型平均提升 12.46 dB。")

    page_break(doc)
    add_heading(doc, "10.1 非整数频率代表案例", 2)
    add_figure(doc, ADV / "offgrid.jpg", "图 5  单 CNN 和 FFT 单点仍保留条纹 连续频率估计恢复至 29.70 dB", width=7.1)
    add_body(doc, "输入中两组条纹的频率不落在整数 DFT 网格上。单 CNN 将随机颗粒变弱，却把规则条纹当作图像结构保留下来；FFT 单点只压制峰值中心，泄漏旁瓣仍形成明显网格；连续估计恢复真实小数频率后，可以在空间域重建完整条纹。")
    add_speaker_note(doc, "展示局部眼睛区域时最直观。请引导观众比较输入、单 CNN、FFT 单点和最终结果中网格残留，而不是只念 PSNR。")
    page_break(doc)
    add_heading(doc, "10.2 截断与量化代表案例", 2)
    add_figure(doc, ADV / "clipped.jpg", "图 6  像素截断和 8 bit 量化破坏线性模型后 连续估计仍明显改善", width=7.1)
    add_body(doc, "截断会把超出 [0,1] 的像素压在边界，使正弦波形产生谐波并破坏零均值加性模型，因此最终结果从非截断的约 29 dB 降至 26.60 dB。这张图说明方法具有一定鲁棒性，同时也清楚展示物理模型的边界。")

    page_break(doc)
    add_heading(doc, "10.3 DSP 阶段与频谱变化", 2)
    add_figure(doc, ADV / "spectral_process.png", "图 7  CNN 之前的 DSP 输出及相同色阶频谱", width=7.0)
    add_body(doc, "左列观测图的频谱存在成对异常亮点。中列只处理单一 DFT 频点，空间域仍能看到条纹，频谱峰附近也保留泄漏能量。右列连续参数估计减去了完整正弦模型，异常谱能量明显下降，但随机颗粒仍存在，随后由 CNN 处理。")
    add_heading(doc, "10.4 纯高斯旁路", 2)
    add_figure(doc, ADV / "gaussian.jpg", "图 8  没有周期条纹时检测器不修改频谱 三种 CNN 输出一致", width=7.0)
    add_body(doc, "开发集 10 个纯高斯案例和留出集 10 个纯高斯案例均未检测到周期峰。连续与二阶前端直接旁路，输出与单 CNN 一致。这验证了阈值 18 在当前受控自然图集合中的保守性。")

    page_break(doc)
    add_heading(doc, "11 留出验证与失败边界", 1)
    add_figure(doc, hold_chart, "图 9  留出集随机二阶混合噪声的平均 PSNR", width=6.8)
    add_table(doc, ["留出条件", "输入", "单 CNN", "一阶 + CNN", "二阶 + CNN"], [
        ["纯高斯", "18.82", "30.35", "30.35", "30.35"],
        ["随机变频混合噪声", "14.67", "17.24", "17.99", "29.50"],
    ], widths=[1.75, 1.1, 1.25, 1.35, 1.35], font_size=9)
    add_body(doc, "另外 10 张图没有用于本轮估计器开发。二阶模型在随机一至三组变频干扰下平均达到 29.50 dB，接近这些图在纯高斯噪声下的 30.35 dB。这个结果支持方法对预定义合成分布具有泛化能力，但无法保证公开 DRUNet 的训练数据与这些图片完全独立。")
    page_break(doc)
    add_heading(doc, "11.1 必须展示的失败案例", 2)
    add_figure(doc, failure, "图 10  留出图 0048 的三组干扰只检测到一组 二阶结果为 16.89 dB", width=7.0)
    add_body(doc, "0048 图像包含复杂自然纹理和三组变频干扰。全局 FFT 检测器只找到一组候选峰，后续二阶拟合无法恢复没有被初始化的两组干扰。这说明系统瓶颈不只在参数优化，也在全局峰值检测。适合继续研究的方向是多窗口一致性检测或短时二维傅里叶分析。")
    add_heading(doc, "11.2 正常周期纹理的不可辨识性", 2)
    add_body(doc, "如果一张无噪声图本身包含强周期纹理，仅凭单张观测无法知道它是图像内容还是外加干扰。负对照实验中，估计器删除了正常正弦纹理，输出相对参考只有 16.99 dB，被删除信号 RMS 为 0.141。因此真实应用应允许关闭周期处理、显示检测置信度或由用户确认。")
    add_speaker_note(doc, "主动展示失败案例会增强可信度。我们不是声称解决所有摩尔纹，而是给出模型何时有效、为什么失败，以及下一步该改检测器还是改相位模型。")

    page_break(doc)
    add_heading(doc, "12 创新点与课程价值", 1)
    add_heading(doc, "12.1 可以合理主张的贡献", 2)
    add_bullets(doc, [
        "建立随机噪声与结构化周期干扰的显式分解，并给出 DSP 与 CNN 的清晰分工。",
        "实现从二维 FFT 峰值初始化到连续频率变量投影的完整估计流程，解决非整数频率泄漏。",
        "将二维 RGB 固定频率模型扩展为含交叉项的二阶多项式相位模型，处理一类空间变频条纹。",
        "使用 RGB 共享频率但幅相独立的模型，避免灰度化丢失彩色干扰信息。",
        "构造开发集、配对消融、工程留出集、截断鲁棒性与负对照，完整呈现成功与失败。",
        "提供可运行命令、固定随机种子、权重哈希、单元测试和原始逐案 JSON，保证结果可复现。",
    ])
    add_heading(doc, "12.2 不能夸大的内容", 2)
    add_table(doc, ["不建议的说法", "准确说法"], [
        ["我们发明了变量投影", "变量投影是经典方法 本项目将其用于二维 RGB 干扰估计"],
        ["我们设计并训练了 DRUNet", "使用作者公开预训练 DRUNet 并自行实现前端与评测"],
        ["可以去除所有摩尔纹", "可处理由低阶多项式相位描述的一部分条纹"],
        ["超过当前学术最优", "在本项目明确定义的合成条件下显著优于所设基线"],
        ["测试集完全独立", "估计器参数冻结后使用另外十张图 但未核验 CNN 训练集重合"],
    ], widths=[2.2, 4.25], font_size=8.8)
    add_body(doc, "课程作业的高级感不来自堆叠流行网络名称，而来自问题分解、数学推导、实现一致性、对照实验和对失败的解释。当前项目已经形成了从现象到模型、从模型到算法、从算法到证据的闭环。")

    page_break(doc)
    add_heading(doc, "13 十分钟上台汇报稿", 1)
    script = [
        ("0:00 至 0:50  问题与效果", "我们研究的是随机噪声和周期条纹同时存在的图像恢复。请先看这张输入图，随机颗粒和规则网格几乎覆盖了人物细节。普通 CNN 处理后随机噪声减弱，但条纹仍在；最终方法把 PSNR 从约 15 dB 提升到接近 30 dB。"),
        ("0:50 至 1:40  为什么单一方法不够", "CNN 擅长利用自然图像先验去除宽带噪声，但强周期条纹不符合其常见训练分布。传统 FFT 陷波对整数频点有效，可是频率落在 DFT 网格之间时会发生泄漏，只删除最大频点仍会留下条纹。"),
        ("1:40 至 2:30  总体结构", "因此我们把任务分成两个部分。DSP 前端从观测图检测和重建周期干扰；后端估计剩余随机噪声强度，并将 RGB 与噪声水平图输入 DRUNet。整个推理过程不需要干净参考图。"),
        ("2:30 至 4:10  连续频率估计", "我们先对去趋势图像乘 Hann 窗，再用局部频谱背景寻找异常共轭峰。FFT 只提供初值。给定频率后，RGB 的正弦余弦系数通过加权最小二乘求解；外层只优化频率，这就是变量投影。搜索范围限制在初值附近正负 0.8 个频点。"),
        ("4:10 至 5:10  二阶相位扩展", "固定频率模型在变频条纹上失败，所以我们加入 qxx、qyy 和 qxy，把瞬时频率建模为位置的一次函数。q 为零时退化为一阶模型。二阶模型在 chirp 条件下从 15.22 dB 提升到 27.68 dB，但固定频率时略有损失，因此没有无条件替换默认模型。"),
        ("5:10 至 6:00  CNN 后端", "周期干扰减去后，我们用对角 Haar 高频系数的 MAD 估计随机噪声标准差。DRUNet 接收 RGB 加 sigma map 四通道输入。网络使用公开预训练权重，我们的工作重点是前端估计、系统组合与实验。"),
        ("6:00 至 7:30  实验", "开发集包含 50 个配对案例。非整数条纹中，单点方法为 17.86 dB，连续方法为 29.16 dB，平均提高 11.30 dB。留出集另外使用十张图，随机变频混合噪声从输入 14.67 dB 恢复到 29.50 dB。"),
        ("7:30 至 8:30  图像证据", "从局部放大可以看到，单 CNN 和单点方案仍有规律网格；连续估计后只剩随机颗粒，再由 CNN 恢复。频谱图也显示共轭异常能量被明显消除。"),
        ("8:30 至 9:20  失败与边界", "我们保留了失败案例。留出图 0048 有三组变频干扰，但全局检测只找到一组，最终只有 16.89 dB。正常周期纹理也可能被误删，这是单张图像不可辨识的问题。"),
        ("9:20 至 10:00  结论", "项目的核心结论是：结构化干扰应先用显式信号模型估计，随机噪声再交给学习先验。一阶模型解决非整数频率，二阶模型解决一类空间变频条纹。未来可以用局部时频分析和多窗口一致性降低漏检与误检。"),
    ]
    for title, body in script:
        add_heading(doc, title, 2)
        add_body(doc, body)

    page_break(doc)
    add_heading(doc, "14 答辩高频问题", 1)
    qa = [
        ("这是不是只调用了一个预训练网络", "不是。网络本身是公开模型，需要如实引用；本项目自行完成混合噪声建模、二维峰值检测、连续和二阶相位变量投影、RGB 幅相拟合、Haar MAD、工程接口以及配对评测。相同 CNN 下替换前端带来 11 dB 以上差异。"),
        ("为什么不直接扩大 FFT 陷波范围", "宽陷波能够覆盖泄漏，但会同时删除更多自然图像频率。当前方案沿估计的相位模型重建并减去干扰，具有不同的偏差取舍。项目尚未完成与所有宽陷波设计的公平比较，因此不声称必然优于所有陷波器。"),
        ("频率是不是由合成真值直接提供", "不是。估计函数只接收观测图、固定阈值、最大峰数和相位阶数。真值参数只保存在实验记录中用于计算误差。"),
        ("二阶模型为什么能够处理 chirp", "二阶相位对位置求导后得到随位置线性变化的瞬时频率，因此可以描述条纹间距逐渐变化的情况。一阶相位求导后频率为常数。"),
        ("二阶模型一定比一阶好吗", "不一定。固定频率条件中二阶平均略低 0.02 至 0.07 dB，说明额外自由度可能拟合图像结构。因此默认使用一阶，变频条纹才选择二阶。"),
        ("为什么要在设计矩阵中加入平面趋势", "自然图像可能存在缓慢亮度渐变。若不吸收常数、水平和垂直趋势，这些低频内容可能污染正弦参数估计。"),
        ("为什么 RGB 共享频率但幅相独立", "同一条干扰的几何方向通常对三个颜色通道一致，而电子或显示链路可能令各通道强度和相位不同。该模型比先灰度化更完整。"),
        ("为什么使用 Hann 窗", "Hann 窗降低矩形截断造成的旁瓣，提高峰值初始化稳定性。它会拓宽主瓣，所以不应声称提高理论频率分辨率。"),
        ("结果是否代表真实手机去噪", "不能直接代表。当前结论适用于明确定义的高斯噪声和低阶相位条纹。真实手机图还含泊松噪声、去马赛克、JPEG 和曝光问题。"),
        ("为什么不把生成模型加进来", "课程目标是可解释 DSP 与 CNN 的结合。生成式模型可能创造不存在的细节，会改变忠实去噪的评价标准，也会分散当前主线。"),
        ("最主要的失败原因是什么", "当前瓶颈主要是全局峰值检测可能漏掉频谱很宽或较弱的变频干扰，其次是正常周期纹理与污染不可辨识。"),
        ("下一步最值得做什么", "优先做短时二维傅里叶或多窗口一致性检测，再进行全部频率的联合重估。若课程要求自训网络，再补轻量残差 CNN 的独立训练。"),
    ]
    for q, a in qa:
        p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(7); p.paragraph_format.space_after = Pt(3)
        r = p.add_run("问  " + q); set_run_font(r, size=10.5, bold=True, color=NAVY)
        add_body(doc, "答  " + a, bold_lead="答  ")

    page_break(doc)
    add_heading(doc, "15 演示检查清单与参考资料", 1)
    add_heading(doc, "15.1 上台前检查", 2)
    add_bullets(doc, [
        "提前打开 results/advanced/course_showcase.html 并确认浏览器缩放比例合适。",
        "将 offgrid.jpg、quadratic_chirp.jpg、spectral_process.png 单独加入 PPT，避免网页临时加载问题。",
        "演示前运行一次 demo_restoration.py，让模型权重进入系统缓存。",
        "准备一张 256 像素左右的备用输入图，避免高分辨率整图推理过慢。",
        "汇报中始终注明 DRUNet 为公开预训练模型，不把它描述为自行训练。",
        "若老师问真实图片误删问题，主动说明可使用 --no-periodic 或人工选择模式。",
    ])
    add_heading(doc, "15.2 已完成的复现验收", 2)
    add_table(doc, ["检查项", "结果"], [
        ["Python 编译检查", "通过"],
        ["核心单元测试", "9/9 通过"],
        ["开发集", "50 条记录重新生成"],
        ["一阶二阶配对", "50 条记录重新生成"],
        ["留出集", "20 条记录重新生成"],
        ["命令行推理", "continuous 与 quadratic 均成功输出"],
        ["展示页资源", "全部本地引用存在"],
    ], widths=[2.15, 4.3], font_size=9)
    page_break(doc)
    add_heading(doc, "15.3 参考资料", 2)
    refs = [
        "K. Zhang et al. Plug-and-Play Image Restoration with Deep Denoiser Prior  IEEE TPAMI  2022  arXiv 2008.13751",
        "Kai Zhang 等作者 DPIR 官方代码与 MIT 许可证  https://github.com/cszn/DPIR",
        "G. H. Golub and V. Pereyra  The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems  SIAM Journal on Numerical Analysis  1973",
        "OpenCV Periodic Noise Removing Filter  https://docs.opencv.org/4.5.2/d2/d0b/tutorial_periodic_noise_removing_filter.html",
        "SciPy Hann Window  https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.hann.html",
        "SciPy Minimize and Chirp documentation  https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(.45); p.paragraph_format.first_line_indent = Cm(-.45)
        r = p.add_run(f"[{i}] {ref}"); set_run_font(r, size=9.3)
    add_body(doc, "项目中的逐案实验数据保存在 results/advanced/metrics.json、quadratic_metrics.json 与 holdout_metrics.json。完整展示入口为 results/advanced/course_showcase.html。")

    # Metadata and final save.
    doc.core_properties.title = "基于多项式相位干扰估计与噪声条件卷积网络的图像混合噪声去除"
    doc.core_properties.subject = "数字信号处理课程大作业项目实现说明与汇报讲稿"
    doc.core_properties.keywords = "数字信号处理 图像去噪 多项式相位 变量投影 CNN DRUNet"
    doc.core_properties.author = "课程项目组"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
