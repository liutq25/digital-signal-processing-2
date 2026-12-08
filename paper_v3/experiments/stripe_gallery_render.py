"""Verify the stripe evaluation and build a local, self-contained image index."""
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fetch_paired_moire import digest, write_json
from paper_v3.experiments.stripe_gallery_bricker import psnr


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/my_stripe_collection"
KINDS = dict(regular="等距彩条", flicker="卷帘频闪", moire="类莫尔纹", gaussian="高斯噪声")
DATASETS = dict(real="Bricker 实拍", rifle="RIFLE 实拍")
LABELS = dict(input="处理前", output="处理后", reference="干净参考", cnn="仅 CNN")
REASONS = dict(failed_phase_lock_gate="相位一致性检查未通过", f0_out_of_band="频率超出范围")
PAPER, INK, MUTED, ACCENT = "#f4f7f7", "#182e3c", "#465c67", "#116c71"


def read(path):
    return json.loads(path.read_bytes())


def pixels(path):
    with Image.open(path) as im:
        if im.mode != "RGB" or im.format != "PNG":
            raise ValueError(f"Expected an RGB PNG: {path}")
        return np.asarray(im)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_row(folder, row, reference_hashes=None):
    target = pixels(folder / "reference.png")
    if reference_hashes:
        for label, pin in reference_hashes.items():
            require(digest(folder / f"{label}.png") == pin["sha256"], f"Source hash mismatch: {folder}/{label}")
        require(digest(folder / "output.png") == row["output_sha256"], f"Output hash mismatch: {folder}")
        require(target.shape[:2][::-1] == tuple(row["size"]), f"Unexpected recorded image size: {folder}")
    for label, score in row["psnr"].items():
        image = pixels(folder / f"{label}.png")
        require(image.shape == target.shape, f"Shape mismatch: {folder}/{label}")
        require(abs(psnr(image, target) - score) < 1e-8, f"PSNR mismatch: {folder}/{label}")
    if row["diagnostic"].get("accepted") is False:
        require(np.array_equal(pixels(folder / "input.png"), pixels(folder / "output.png")),
                f"Fallback changed pixels: {folder}")
    if row["diagnostic"].get("components") == 0:
        require(np.array_equal(pixels(folder / "cnn.png"), pixels(folder / "output.png")),
                f"Zero-component output differs from CNN: {folder}")
    require(abs(row["gain"] - row["psnr"]["output"] + row["psnr"]["input"]) < 1e-8,
            f"PSNR gain mismatch: {folder}")
    return target


def verify_real(key):
    base = OUT / key
    sources = read(base / "sources.json")
    record = read(base / "results.json")
    require(record["sources_sha256"] == digest(base / "sources.json"), f"Source manifest mismatch: {key}")
    require(record["estimator_sha256"] == digest(ROOT / "real_sensor_artifacts.py"), f"Estimator mismatch: {key}")
    rows = record["rows"]
    pins = {row["case"]: row["files"] for row in sources["rows"]}
    require(len(rows) == 40 and len(pins) == 40 and {r["case"] for r in rows} == pins.keys(),
            f"Expected 40 unique paired photographs or crops: {key}")
    if key == "rifle":
        require(len({r["parent_reference_sha256"] for r in sources["rows"]}) == 40,
                "Duplicate RIFLE parent reference")
    for row in rows:
        verify_row(base / "cases" / row["case"], row, pins[row["case"]])
    return rows


def verify_synthetic():
    base = OUT / "synthetic"
    record = read(base / "results.json")
    require(record["protocol_sha256"] == digest(base / "protocol.json"), "Synthetic protocol hash mismatch")
    protocol = read(base / "protocol.json")
    generator = ROOT / "paper_v3/experiments/stripe_gallery_synthetic.py"
    published = ROOT / "paper_v3/results/stripe_gallery"
    legacy = protocol["code_sha256"] == read(published / "synthetic/protocol.json")["code_sha256"]
    require(legacy or protocol["code_sha256"] == digest(generator), "Synthetic generator hash mismatch")
    require(record["weight_sha256"] == digest(ROOT / "results/factorial" / record["weight"]),
            "Synthetic checkpoint hash mismatch")
    spec = read(published / "synthetic_sources.json")
    expected_files = {f"data/exp9_bsds/test/{name}": pin for name, pin in spec["files"].items()}
    require(protocol["files"] == expected_files, "Synthetic base photo inventory mismatch")
    crops = {Path(name).stem: pin for name, pin in spec["crop_rgb_sha256"].items()}
    for source, expected in protocol["files"].items():
        require(digest(ROOT / source) == expected, f"Synthetic base photo hash mismatch: {source}")
    groups = record["groups"]
    require(groups.keys() == KINDS.keys(), "Unexpected synthetic conditions")
    require(len({r["parameters"]["seed"] for rows in groups.values() for r in rows}) == 40,
            "Expected 40 distinct synthetic seeds")
    for key, rows in groups.items():
        require(len(rows) == 10 and {r["case"] for r in rows} == crops.keys(),
                f"Expected ten different base photos: {key}")
        for row in rows:
            folder = base / "cases" / key / row["case"]
            target = verify_row(folder, row)
            require(target.shape == (256, 256, 3), f"Unexpected synthetic reference dimensions: {folder}")
            if sha256(target.tobytes()).hexdigest() != crops[row["case"]]:
                # Older local runs used the installed Pillow JPEG decoder.
                require(legacy, f"Synthetic reference crop hash mismatch: {folder}")
                with Image.open(ROOT / "data/exp9_bsds/test" / (row["case"] + ".jpg")) as im:
                    x, y = ((size - 256) // 2 for size in im.size)
                    crop = np.asarray(im.convert("RGB").crop((x, y, x+256, y+256)))
                require(np.array_equal(target, crop), f"Legacy reference differs from its base photo: {folder}")
    return groups


def verify():
    return {key: verify_real(key) for key in DATASETS}, verify_synthetic()


def statistics(rows):
    gains = [r["gain"] for r in rows]
    detail = [r["diagnostic"] for r in rows]
    mean_psnr = {name: fmean(r["psnr"][name] for r in rows) for name in rows[0]["psnr"]}
    return dict(n=len(rows), mean_gain_db=fmean(gains), median_gain_db=median(gains),
                min_gain_db=min(gains), max_gain_db=max(gains), improvements=sum(g > 1e-8 for g in gains),
                worse=sum(g < -1e-8 for g in gains), mean_psnr_db=mean_psnr,
                accepted=sum(d.get("accepted") is True for d in detail),
                fallback_reasons=Counter(d["reason"] for d in detail if d.get("accepted") is False),
                alignment_usable=sum(r.get("alignment", {}).get("usable", False) for r in rows),
                activated=sum(d.get("components", 0) > 0 for d in detail),
                mean_gain_over_cnn_db=(mean_psnr["output"] - mean_psnr["cnn"]) if "cnn" in mean_psnr else None)


def folder_for(key, row):
    if key in DATASETS:
        return OUT / key / "cases" / row["case"]
    return OUT / "synthetic" / "cases" / key / row["case"]


def font(size, bold=False):
    filename = "msyhbd.ttc" if bold else "msyh.ttc"
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / filename), size)


def sheet(path, title, subtitle, examples, columns, tile_width=256, tile_height=256):
    gutter, margin, start = 11, 24, 130
    step = tile_height + 62
    width = margin * 2 + tile_width * len(columns) + gutter * (len(columns) - 1)
    page = Image.new("RGB", (width, start + step * len(examples) + 5), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((margin, 17), title, fill=INK, font=font(29, True))
    draw.text((margin, 60), subtitle, fill=MUTED, font=font(15))
    for i, label in enumerate(columns):
        x = margin + i * (tile_width + gutter)
        draw.text((x, 98), LABELS[label], fill=ACCENT if label == "output" else INK, font=font(17, True))
    for i, (key, row, caption) in enumerate(examples):
        y = start + step * i
        draw.text((margin, y), caption, fill=INK, font=font(15, True))
        for j, label in enumerate(columns):
            x = margin + j * (tile_width + gutter)
            with Image.open(folder_for(key, row) / f"{label}.png") as im:
                if im.width > tile_width or im.height > tile_height:
                    im.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
                page.paste(im, (x + (tile_width - im.width) // 2, y + 23 + (tile_height - im.height) // 2))
            if label in row["psnr"]:
                score = f'{row["psnr"][label]:.2f} dB'
                if label == "output":
                    score += f'   ({row["gain"]:+.2f} dB)'
                draw.text((x, y + tile_height + 27), score,
                          fill=ACCENT if label == "output" else MUTED, font=font(14))
    page.save(path, optimize=True)


def figure_caption(key, row):
    if key in DATASETS:
        label = DATASETS[key]
        reason = row["diagnostic"]["reason"]
        suffix = REASONS.get(reason, "修正后评分下降" if row["gain"] < 0 else "应用修正")
        return f'{label}  {row["case"]}  ·  {suffix}'
    subtype = ""
    if key == "gaussian":
        subtype = "（方向相关）" if row["parameters"]["correlation_sigma_xy"] else "（独立）"
    elif key == "flicker" and not row["diagnostic"]["accepted"]:
        subtype = "（回退）"
    return f'{KINDS[key]}{subtype}  ·  图 {row["case"]}  ·  种子 {row["parameters"]["seed"]}'


def make_figures(real, groups):
    pick = {}
    for key, rows in groups.items():
        options = rows
        if key == "gaussian":
            options = [r for r in rows if r["parameters"]["correlation_sigma_xy"]]
        midpoint = median(r["gain"] for r in options)
        pick[key] = min(options, key=lambda r: abs(r["gain"] - midpoint))
        examples = [(key, r, figure_caption(key, r)) for r in rows]
        columns = ("input", "output", "reference") if key == "flicker" else ("input", "cnn", "output", "reference")
        for i in range(0, 10, 5):
            sheet(OUT / f"{key}_{i//5+1}.png", f"{KINDS[key]}  ·  第 {i+1}–{i+5} 组",
                  "BSDS500 底图上的受控仿真 · 同位置对照 · PSNR 越高越接近参考图",
                  examples[i:i+5], columns)
    sheet(OUT / "synthetic_overview.png", "四类退化的仿真对照", "每类选最接近该类增益中位数的一组，高斯组从方向相关的五组中选。",
          [(key, r, figure_caption(key, r)) for key, r in pick.items()], ("input", "output", "reference"))
    bricker_example = next(r for r in real["real"] if r["alignment"]["usable"])
    rifle_example = min(real["rifle"], key=lambda r: r["gain"])
    sheet(OUT / "real_overview.png", "两组实拍的处理边界", "Bricker 按编号取通过对齐诊断的第一组，RIFLE 取增益最低的一组。",
          [(key, r, figure_caption(key, r)) for key, r in (("real", bricker_example), ("rifle", rifle_example))],
          ("input", "output", "reference"), 320, 250)


STYLE = """
body{margin:0;background:#f4f7f7;color:#182e3c;font:16px/1.55 "Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:auto;padding:24px 18px 48px} h1,h2,h3,p{margin:.4em 0}
a{color:#116c71;text-underline-offset:.16em} nav{display:flex;flex-wrap:wrap;gap:9px 16px;margin:1em 0}
table{border-collapse:collapse;width:100%;background:#fff} td,th{padding:8px;border-bottom:1px solid #d9e3e5;text-align:left}
details{background:#fff;margin:14px 0;padding:12px 14px;border:1px solid #d9e3e5;border-radius:8px}
summary{cursor:pointer;font-weight:700} article{border-top:1px solid #d9e3e5;margin-top:12px;padding-top:12px}
figure{margin:0;min-width:0} figure img{display:block;width:100%;height:auto;border-radius:4px}
.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px}
.previews{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.table{overflow-x:auto} .meta{color:#465c67;font-size:.9em}.links{margin:8px 0}
"""


def card(key, row):
    folder = folder_for(key, row).relative_to(OUT).as_posix()
    images = []
    for label in ("input", "cnn", "output", "reference"):
        if label == "cnn" and "cnn" not in row["psnr"]:
            continue
        source = f"{escape(folder)}/{label}.png"
        score = f' · {row["psnr"][label]:.2f} dB' if label in row["psnr"] else ""
        images.append(f'<figure><a href="{source}"><img loading="lazy" src="{source}" alt="{LABELS[label]}"></a>'
                      f'<figcaption>{LABELS[label]}{score}</figcaption></figure>')
    caption = escape(figure_caption(key, row))
    return (f'<article><h3>{caption}</h3><p class="meta">输出 PSNR 变化 {row["gain"]:+.2f} dB</p>'
            f'<div class="images">{"".join(images)}</div></article>')


def gallery(real, groups, summary):
    labels = DATASETS | KINDS
    sections = []
    stats = []
    for key, rows in (real | groups).items():
        s = summary[key]
        stats.append(f'<tr><th>{labels[key]}</th><td>{s["n"]}</td><td>{s["improvements"]}</td>'
                     f'<td>{s["worse"]}</td><td>{s["mean_gain_db"]:+.2f} dB</td></tr>')
        links = (f'<p class="links"><a href="{key}/sources.json">配对来源</a> · '
                 f'<a href="{key}/results.json">逐图指标</a></p>') if key in DATASETS else (
            f'<p class="links"><a href="{key}_1.png">第 1–5 组对照图</a> · '
            f'<a href="{key}_2.png">第 6–10 组对照图</a></p>')
        sections.append(f'<details id="{key}"><summary>{labels[key]} · {len(rows)} 组</summary>'
                        f'{links}{"".join(card(key, r) for r in rows)}</details>')
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>条纹恢复对照图库</title><style>{STYLE}</style></head><body><main>
<h1>条纹恢复对照图库</h1>
<p>80 组公开实拍，40 组受控仿真。展开下方图组可以逐张比较，点击图片可看原始分辨率。</p>
<div class="table"><table><thead><tr><th>数据组</th><th>数量</th><th>PSNR 上升</th>
<th>PSNR 下降</th><th>平均 PSNR 变化</th></tr></thead><tbody>{"".join(stats)}</tbody></table></div>
<nav><a href="summary.json">汇总指标</a><a href="synthetic/protocol.json">仿真协议</a>
<a href="synthetic/results.json">仿真逐图指标</a>
<a href="https://huggingface.co/datasets/ZZH-qwq/Bricker">Bricker 来源</a>
<a href="https://github.com/libozhu03/RIFLE">RIFLE 来源</a>
<a href="https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html">BSDS500 底图来源</a></nav>
<div class="previews">
<figure><a href="synthetic_overview.png"><img src="synthetic_overview.png" alt="四类仿真的处理前后与参考"></a></figure>
<figure><a href="real_overview.png"><img src="real_overview.png" alt="两组实拍的失败情况"></a></figure></div>
<h2>逐图对照</h2>
{"".join(sections)}
</main></body></html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    real, groups = verify()
    summary = {key: statistics(rows) for key, rows in (real | groups).items()}
    make_figures(real, groups)
    write_json(OUT / "summary.json", summary)
    gallery(real, groups, summary)
    print("Verified 80 real pairs and 40 synthetic cases. Wrote image sheets and index.html.")
