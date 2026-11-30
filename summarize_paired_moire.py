"""Audit, summarize and illustrate the external paired evaluation."""
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits

from evaluate_paired_moire import (DATA, METHODS, OUT, ROOT, cv2, digest, lock_evaluation, pixels,
                                   read_pair, render_srgb, torch, write_json)
from restore_photo import restore_screen_moire


DOMAINS = {"uhdm": "UHDM 真实拍屏", "enrico_patterns": "Enrico 界面合成"}
NAMES = dict(input="输入", chroma_blur="色度高斯平滑", cnn="同一掩膜下仅用限幅 CNN", dsp="仅局部频谱处理",
             screen="局部频谱 + 限幅 CNN", standalone="独立 CNN（B）", previous_global="旧版全局频谱 + CNN（D）")


def comparisons(rows):
    rng = np.random.default_rng(511)
    indices = rng.integers(0, len(rows), size=(10000, len(rows)))
    means = {}
    contrasts = {}
    for method in METHODS:
        means[method] = {}
        for metric in ("psnr", "ssim", "edge_mae", "palette_mae"):
            values = [r["scores"][method][metric] for r in rows if r["scores"][method][metric] is not None]
            means[method][metric] = float(np.mean(values)) if values else None
    for a, b in ([(m,"input") for m in METHODS if m != "input"]
                 + [("screen",m) for m in METHODS if m not in ("screen","input")]):
        stats = {}
        for metric in ("psnr", "ssim"):
            delta = np.array([r["scores"][a][metric]-r["scores"][b][metric] for r in rows])
            stats[metric] = dict(mean=float(delta.mean()), median=float(np.median(delta)),
                ci95=np.quantile(delta[indices].mean(axis=1), [.025,.975]).tolist(),
                better=int((delta>0).sum()), tied=int((delta==0).sum()), worse=int((delta<0).sum()),
                min=float(delta.min()), max=float(delta.max()))
        contrasts[a+"-"+b] = stats
    ranks = sorted(rows, key=lambda r:(r["scores"]["screen"]["psnr"]-r["scores"]["input"]["psnr"],r["id"]))
    return dict(n=len(rows), means=means, contrasts=contrasts, worst=ranks[0]["id"],
                lower_median=ranks[(len(ranks)-1)//2]["id"], best=ranks[-1]["id"],
                accepted=sum(int(r["screen_record"]["accepted"]) for r in rows))


def audit_rows(domain, signature):
    folder = DATA/domain
    plan = json.loads((folder/"selection.json").read_bytes())
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if manifest["selection_sha256"] != digest(folder/"selection.json") or list(manifest["pairs"]) != plan["ids"]:
        raise ValueError("Pair selection differs")
    if len(plan["ids"]) != 30 or len(set(plan["ids"])) != 30:
        raise ValueError("Sample count differs")
    if domain == "enrico_patterns":
        if manifest["sources_sha256"] != digest(folder/"sources.json") or plan["design_sha256"] != digest(folder/"design.json"):
            raise ValueError("Synthetic source records differ")
        sources = json.loads((folder/"sources.json").read_bytes())
        if sources["generation_code_sha256"] != digest(ROOT/"prepare_screen_pairs.py"):
            raise ValueError("Synthetic generation code differs")
        for source in sources["records"].values():
            for part in ("layer", "screen"):
                if digest(ROOT/source[part]["path"]) != source[part]["sha256"]:
                    raise ValueError("Original downloaded UI/layer differs")
    rows = []
    stamp = dict(lock_sha256=signature, manifest_sha256=digest(folder/"manifest.json"), dataset=domain)
    for key in plan["ids"]:
        row = json.loads((OUT/domain/key/"scores.json").read_bytes())
        output = OUT/domain/key/"screen_srgb.png"
        pair = manifest["pairs"][key]
        if (row["run"] != stamp or row["id"] != key or digest(output) != row["restored_sha256"]
                or row["input_sha256"] != pair["moire"]["sha256"] or row["reference_sha256"] != pair["gt"]["sha256"]):
            raise ValueError(f"Result provenance differs for {key}")
        frame, profile, truth, box = read_pair(pair)
        obs = np.asarray(render_srgb(Image.fromarray(pixels(frame)), profile))
        with Image.open(output) as im:
            restored = np.array(im)
        if list(box) != row["crop"] or restored.shape != truth.shape:
            raise ValueError("Wrong native region")
        for method, raster in (("input",obs), ("screen",restored)):
            diff = raster.astype(np.float64) - pixels(truth)
            score = 10*np.log10(255**2 / np.mean(diff**2))
            if abs(score-row["scores"][method]["psnr"]) > .0001:
                raise ValueError(f"Exported pixels disagree with PSNR for {key} {method}")
        if key == plan["ids"][0]:
            api, _ = restore_screen_moire(frame)
            displayed = np.asarray(render_srgb(Image.fromarray(pixels(api)), profile))
            np.testing.assert_array_equal(displayed, restored)
        rows.append(row)
    for role in ("moire", "gt"):
        if len({p[role]["sha256"] for p in manifest["pairs"].values()}) != len(rows):
            raise ValueError("An exact source image repeats within this domain")
    return rows, manifest


def clean_controls(manifest):
    folder = OUT/"enrico_patterns"
    results = []
    for key, pair in manifest["pairs"].items():
        path = folder/key/"clean_control.json"
        signature = dict(reference_sha256=pair["gt"]["sha256"], lock_sha256=digest(OUT/"evaluation_lock.json"),
                         design_sha256=digest(DATA/"enrico_patterns/design.json"), scoring_code_sha256=digest(Path(__file__)))
        if path.is_file():
            result = json.loads(path.read_bytes())
            if result["source"] != signature:
                raise ValueError("Clean control source differs")
        else:
            crop = json.loads((folder/key/"scores.json").read_bytes())["crop"]
            with Image.open(ROOT/pair["gt"]["path"]) as im:
                ref = np.array(im.crop(tuple(crop)))
            restored, record = restore_screen_moire(ref.astype(np.float32)/255)
            err = np.abs(pixels(restored).astype(np.int16)-ref)
            result = dict(id=key, source=signature, crop=crop, exact=not bool(err.any()), rgb_mae=float(err.mean()),
                fraction_at_least_5=float((err.max(axis=2)>=5).mean()), accepted=bool(record["screen_moire"]["accepted"]))
            write_json(path, result)
        results.append(result)
    return dict(n=len(results), exact=sum(r["exact"] for r in results), accepted=sum(r["accepted"] for r in results),
        mean_rgb_mae=float(np.mean([r["rgb_mae"] for r in results])),
        mean_fraction_at_least_5=float(np.mean([r["fraction_at_least_5"] for r in results])),
        worst=max(results,key=lambda r:r["rgb_mae"]))


def paired_plot(rows_by_domain):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 11})
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.9), layout="constrained", sharex=True)
    for ax, (domain, rows) in zip(axes, rows_by_domain.items()):
        values = np.sort([r["scores"]["screen"]["psnr"]-r["scores"]["input"]["psnr"] for r in rows])
        idx = np.arange(1, len(values)+1)
        ax.axhline(0, color="#505866", linewidth=.9)
        colors = np.where(values>=0, "#187469", "#bd593a")
        ax.bar(idx, values, color=colors, width=.72, zorder=3)
        avg = values.mean()
        ax.axhline(avg, linestyle="--", linewidth=1.3, color="#4e5996", label=f"平均 {avg:+.3f} dB")
        ax.legend(frameon=False, loc="upper left")
        ax.set_ylabel("PSNR 变化（dB）")
        ax.set_title(DOMAINS[domain], loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        low, high = min(0.,values.min()), max(0.,values.max())
        margin = max(.04, .12*(high-low))
        ax.set_ylim(low-margin, high+2*margin)
    axes[-1].set_xlabel("图像对，按各组增益从低到高排列")
    axes[-1].set_xticks([1,5,10,15,20,25,30])
    fig.suptitle("局部频谱 + CNN 相对输入的逐图变化", fontweight="bold", fontsize=15)
    fig.savefig(OUT/"paired_gains.png", dpi=165, facecolor="white")
    plt.close(fig)


def examples(domain, stats, rows, manifest):
    font = ImageFont.truetype("msyh.ttc", 19)
    small = ImageFont.truetype("msyh.ttc", 16)
    title = ImageFont.truetype("msyhbd.ttc", 25)
    boxes = 320
    canvas = Image.new("RGB", (1040, 877), "#fafaf9")
    draw = ImageDraw.Draw(canvas)
    draw.text((24,15), DOMAINS[domain]+"　同位置原尺寸细节", fill="#192b38", font=title)
    draw.text((24,54), "图中展示评估区域中心 320 × 320 像素，分数取完整评估区域。", fill="#425260", font=small)
    for i, (label, key) in enumerate((("中位样本",stats["lower_median"]),("最低增益样本",stats["worst"]))):
        pair = manifest["pairs"][key]
        frame, profile, truth, _ = read_pair(pair)
        inp = render_srgb(Image.fromarray(pixels(frame)), profile)
        with Image.open(OUT/domain/key/"screen_srgb.png") as image:
            screen = image.copy()
        reference = Image.fromarray(pixels(truth))
        row = next(r for r in rows if r["id"]==key)
        baseline, method = (row["scores"][m]["psnr"] for m in ("input","screen"))
        yy = 85+391*i
        draw.text((24,yy), f"{label}　{key}　增益 {method-baseline:+.3f} dB", font=font, fill="#192b38")
        x, y = (inp.width-boxes)//2, (inp.height-boxes)//2
        for j, (tag, img) in enumerate(((f"输入  {baseline:.2f} dB",inp),
                                       (f"局部频谱 + CNN  {method:.2f} dB",screen),("配对参考",reference))):
            xx = 24+336*j
            canvas.paste(img.crop((x,y,x+boxes,y+boxes)), (xx,yy+35))
            draw.text((xx,yy+361), tag, fill="#364b57", font=small)
    canvas.save(OUT/(domain+"_examples.png"))


def main():
    signature = lock_evaluation()
    summaries, records = {}, {}
    for domain in DOMAINS:
        rows, manifest = audit_rows(domain, signature)
        records[domain] = rows
        summary = comparisons(rows)
        examples(domain, summary, rows, manifest)
        if domain == "enrico_patterns":
            summary["clean_controls"] = clean_controls(manifest)
        summary["per_pair"] = [{"id":r["id"], "scores":r["scores"]} for r in rows]
        summaries[domain] = summary
        print(f"Audited and summarized {domain}.", flush=True)
    paired_plot(records)
    write_json(OUT/"summary.json", dict(evaluation_lock_sha256=signature, summarizer_sha256=digest(Path(__file__)),
        bootstrap=dict(seed=511, draws=10000, unit="image pair", percentiles=[.025,.975]), datasets=summaries))


if __name__ == "__main__":
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
