"""Summarize paired effects by scene and render the prespecified median and worst cases."""
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from threadpoolctl import threadpool_limits

from compare_esdnet_captures import measure as capture_measure
from evaluate_moire_ablation import OLD_PHOTOS, evaluation_lock, inputs, pixel_hash
from fetch_paired_moire import digest, write_json
from prepare_moire_ablation import duplicate
from review_ui_moire import CASES
from train_moire_ablation import (ARMS, DATA, OUT, PLAN, ROOT, SEEDS, WEIGHTS, load_fits, observed_features,
                                  predict, restore_one, sources)


LABELS={"input":"拍摄输入","B_511":"微调前 CNN","bounded_ui":"原界面保字分支","esdnet":"公开 ESDNet",
        "synthetic_raw":"合成 · CNN","real_raw":"实拍 · CNN","mixed_raw":"混合 · CNN",
        "synthetic_fft":"合成 · 频谱 + CNN","real_fft":"实拍 · 频谱 + CNN","mixed_fft":"混合 · 频谱 + CNN"}
ORDER=["synthetic_raw","synthetic_fft","mixed_raw","mixed_fft","real_raw","real_fft"]


def boot(values):
    array=np.array(values,float)
    if not array.size or not np.isfinite(array).all():
        raise ValueError("Unrepresentable paired effect")
    rng=np.random.default_rng(511)
    ids=rng.integers(len(array),size=(10000,len(array)))
    return dict(mean=float(array.mean()),ci95=np.percentile(array[ids].mean(axis=1),[2.5,97.5]).tolist(),
                median=float(np.median(array)),minimum=float(array.min()),maximum=float(array.max()),
                positive=int((array>0).sum()),zero=int((array==0).sum()),negative=int((array<0).sum()),n=len(array))


def read_rows(domain,ids,lock):
    folder=OUT/"test"/domain
    actual={p.parent.name for p in folder.glob("*/scores.json")}
    if actual!=set(ids):
        raise ValueError(f"Missing or extra {domain} score rows")
    rows={}
    for key in ids:
        row=json.loads((folder/key/"scores.json").read_bytes())
        if row["domain"]!=domain or row["id"]!=key or row["evaluation_sha256"]!=lock:
            raise ValueError("Score provenance mismatch")
        expected={"input","B_511","bounded_ui"}|({"esdnet"} if domain=="uhdm" else set())
        if set(row["baselines"])!=expected or set(row["arms"])!=set(ARMS) or any(
            set(item)!=set(map(str,SEEDS)) for item in row["arms"].values()):
            raise ValueError("Missing method scores")
        rows[key]=row
    return rows


def value(row,method,metric,seed=None):
    if method in row["baselines"]:
        return row["baselines"][method][metric]
    values=[row["arms"][method][str(s)][metric] for s in ([seed] if seed else SEEDS)]
    if any(v is None for v in values):
        return None
    return float(np.mean(values))


def numeric(rows,method,metric,seed=None):
    vals=[value(row,method,metric,seed) for row in rows.values()]
    if metric=="edge_mae":
        vals=[v for v in vals if v is not None]
    if not vals or any(v is None for v in vals):
        raise ValueError(f"Missing {metric} value or perfect paired fit for {method}")
    return float(np.mean(vals))


def summarize(rows,domain,winner):
    metrics=(["rgb_mae","edge_mae","fraction_ge5","ssim"] if domain=="clean_ui" else
             ["psnr","ssim","rgb_mae","edge_mae","mean_color_rmse","spatial_rmse"])
    methods=list(next(iter(rows.values()))["baselines"])+ARMS
    means={k:{m:numeric(rows,k,m) for m in metrics} for k in methods}
    per_seed={k:{str(s):{m:numeric(rows,k,m,s) for m in metrics} for s in SEEDS} for k in ARMS}
    result=dict(n=len(rows),edge_scene_count=sum(r["edge_pixels"]>0 for r in rows.values()),means=means,per_seed=per_seed)
    if domain=="clean_ui":
        result["deploy_exact_scenes"]={k:sum(bool(value(row,k,"exact",511)) for row in rows.values()) for k in methods}
        return result
    contrasts={
        "real_minus_synthetic_fft":{"real_fft":1,"synthetic_fft":-1},
        "real_minus_synthetic_raw":{"real_raw":1,"synthetic_raw":-1},
        "mixed_minus_synthetic_fft":{"mixed_fft":1,"synthetic_fft":-1},
        "mixed_minus_real_fft":{"mixed_fft":1,"real_fft":-1},
        "source_fft_interaction":{"real_fft":1,"synthetic_fft":-1,"real_raw":-1,"synthetic_raw":1}}
    for regime in PLAN["factors"]["training_source"]:
        contrasts[regime+"_fft_minus_raw"]={regime+"_fft":1,regime+"_raw":-1}
    for k in ("input","B_511","bounded_ui")+(("esdnet",) if domain=="uhdm" else ()):
        contrasts["selected_minus_"+k]={winner:1,k:-1}
    effects={}
    for context,terms in contrasts.items():
        def effect(row,seed=None):
            return sum(mult*value(row,k,"psnr",seed) for k,mult in terms.items())
        ds={k:effect(row) for k,row in rows.items()}
        effects[context]=dict(**boot(list(ds.values())),scene=ds,
            seed_means={str(s):float(np.mean([effect(row,s) for row in rows.values()])) for s in SEEDS})
    result["contrasts"]=effects
    return result


def audit_data(splits,extra):
    seen={}
    counts={}
    for subset in ("train","val","test"):
        for key,r in splits[subset].items():
            hit=duplicate(r["reference_identity"],seen)
            if hit:
                raise ValueError(f"Repeated UHDM reference {key}, {hit}")
            seen[subset+"/"+key]=r["reference_identity"]
        counts[subset]=len(splits[subset])
    if counts!={"train":84,"val":28,"test":36}:
        raise ValueError("Unexpected real pair counts")
    if any(set(Counter(k.split("/")[0] for k in splits[stage]).values())!={n}
           for stage,n in (("train",3),("val",1))):
        raise ValueError("Incorrect capture-folder balance")
    exclude=json.loads((DATA/"candidate_order.json").read_bytes())["excluded_prior_test_ids"]
    if set(exclude)&splits["test"].keys() or len(extra["ui"])!=24:
        raise ValueError("Test split overlap or incorrect UI count")
    earlier=json.loads((ROOT/"data/paired_moire/uhdm/manifest.json").read_bytes())["pairs"]
    first=json.loads((ROOT/"data/uhdm_screen_test/sources.json").read_bytes())["files"]
    hashes={item["sha256"] for item in first.values()}
    for stage,rows in {"previous":earlier,**splits}.items():
        files=[pair[role]["sha256"] for pair in rows.values() for role in ("moire","gt")]
        if len(set(files))!=len(files) or hashes.intersection(files):
            raise ValueError(f"Repeated original captured or reference file in {stage}")
        hashes.update(files)
    layers=list(extra["train_layers"].values())+[r["layer"] for r in extra["ui"].values()]
    if len({l["sha256"] for l in layers})!=108 or set(extra["train_layers"])!=set(splits["train"]):
        raise ValueError("Generated layer overlap")
    for seed in SEEDS:
        record=json.loads((WEIGHTS/f"seed_{seed}.json").read_bytes())
        if record["steps"]!=480 or [t["step"] for t in record["trace"]]!=list(range(80,481,80)):
            raise ValueError("Some fits did not complete")
    input_rows=json.loads((OUT/"training_inputs.json").read_bytes())["scenes"]
    if set(input_rows)!=set(splits["train"]):
        raise ValueError("Actual cached training scenes differ from the frozen training split")
    severity={}
    for k in ("synthetic_raw","real_raw","synthetic_fft","real_fft"):
        vals=[row["input_psnr"][k] for row in input_rows.values()]
        severity[k]=dict(mean=float(np.mean(vals)),median=float(np.median(vals)),range=[min(vals),max(vals)])
    src=json.loads((DATA/"uhdm.json").read_bytes())
    return dict(real_counts=counts,distinct_real_files_including_earlier=len(hashes),
                excluded_earlier=len(exclude),rejects=src["excluded"],ui_rejects=extra["ui_excluded"],
                distinct_layers=len(layers),completed_fits=len(SEEDS)*len(ARMS),training_input_psnr=severity)


def draw_effects(stats):
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
    primary=stats["uhdm"]["contrasts"]["real_minus_synthetic_fft"]
    fig,(left,right)=plt.subplots(1,2,figsize=(12.6,4.6),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.09,right=.97,top=.79,bottom=.18,wspace=.30)
    ordered=sorted(primary["scene"].values())
    left.axhline(0,color="#777",lw=.9)
    left.bar(np.arange(1,len(ordered)+1),ordered,color=["#20776e" if v>=0 else "#ac503a" for v in ordered],width=.84)
    left.axhline(primary["mean"],ls="--",lw=1.4,color="#203547",label=f"平均 {primary['mean']:+.2f} dB")
    left.legend(frameon=False,loc="best")
    left.set_xticks([1,6,12,18,24,30,36])
    left.set(xlabel="按差值排序的 36 个新实拍场景",ylabel="实拍微调相对合成微调的 PSNR 差值（dB）")
    left.set_title("同一场景，开启局部频谱处理",loc="left",pad=11,fontweight="bold")
    xx=np.arange(3)
    for j,(mode,label,color) in enumerate((("raw","仅 CNN","#587286"),("fft","局部频谱 + CNN","#20776e"))):
        gain=[stats["uhdm"]["means"][reg+"_"+mode]["psnr"]-stats["uhdm"]["means"]["B_511"]["psnr"]
              for reg in ("synthetic","mixed","real")]
        right.bar(xx+(j-.5)*.37,gain,.36,label=label,color=color)
    right.axhline(0,color="#777",lw=.9)
    right.set(xticks=xx,xticklabels=["合成微调","混合微调","实拍微调"],ylabel="相对微调前 CNN 的平均增益（dB）")
    right.legend(frameon=False,loc="best",fontsize=9)
    right.set_title("相同网络和训练预算",loc="left",pad=11,fontweight="bold")
    fig.suptitle("训练数据如何影响拍屏恢复",x=.055,y=.97,ha="left",fontsize=19,fontweight="bold")
    fig.savefig(OUT/"paired_effects.png",dpi=155)
    plt.close(fig)


def font(sz,bold=False):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc",sz)


def build_images(primary,records,rows,choice):
    ordered=sorted(primary["scene"],key=lambda k:(primary["scene"][k],k))
    selected=choice["selected"]
    models=load_fits()
    cases={"median":ordered[(len(ordered)-1)//2],"worst":ordered[0]}
    panel=Image.new("RGB",(1198,698),"#fafaf9")
    draw=ImageDraw.Draw(panel)
    draw.text((17,10),"合成微调与实拍微调的原尺寸对照",font=font(25,True),fill="#1c3344")
    draw.text((17,48),"每格为相同位置的 272 × 272 原生像素。标题差值按三个训练种子求均值，图像来自预先指定的种子 511。",font=font(16),fill="#334d5c")
    for i,(which,key) in enumerate(cases.items()):
        rgb,gt,_=inputs("uhdm",records[key])
        feats=observed_features(rgb)
        dest=OUT/"examples"/which
        dest.mkdir(exist_ok=True,parents=True)
        images={"input":rgb,"synthetic_fft":predict(models["synthetic_fft",511],feats["fft"]),
                "real_fft":predict(models["real_fft",511],feats["fft"]),"reference":gt}
        if selected not in images:
            images[selected]=predict(models[selected,511],feats[selected.rsplit("_",1)[1]])
        for name,im in images.items():
            if name=="reference":
                expected=rows[key]["target_pixel_sha256"]
            elif name=="input":
                expected=rows[key]["baselines"][name]["pixel_sha256"]
            else:
                expected=rows[key]["arms"][name]["511"]["pixel_sha256"]
            if expected!=pixel_hash(im):
                raise ValueError("Example and scored raster differ")
            Image.fromarray(im).save(dest/(name+".png"))
        if which=="median":
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/"restored.png"
                restore_one(dest/"input.png",path)
                with Image.open(path) as im:
                    if pixel_hash(np.array(im))!=pixel_hash(images[selected]):
                        raise ValueError("Deployment and benchmark differ on identical input")
        top=78+i*306
        name="第 18 名（下中位）" if which=="median" else "最低差值"
        gain=primary["scene"][key]
        draw.text((17,top),f"{name}  ·  UHDM {key}  ·  实拍微调相对合成微调 {gain:+.2f} dB",font=font(17,True),fill="#233f4b")
        h,w=rgb.shape[:2]
        x,y=(w-272)//2,(h-272)//2
        for j,(method,label) in enumerate((("input","拍摄输入"),("synthetic_fft","合成微调"),("real_fft","实拍微调"),("reference","配对参考"))):
            left=17+j*295
            panel.paste(Image.fromarray(images[method]).crop((x,y,x+272,y+272)),(left,top+27))
            draw.rectangle((left,top+27,left+102,top+52),fill="#183441")
            draw.text((left+6,top+28),label,font=font(16),fill="white")
    panel.save(OUT/"paired_cases.png")
    return cases


def photo_image(captures):
    panel=Image.new("RGB",(1070,573),"#fafaf9")
    draw=ImageDraw.Draw(panel)
    draw.text((16,10),"微调对课堂照片小字的影响",font=font(24,True),fill="#183441")
    draw.text((16,49),"同一裁框，原尺寸显示。笔画梯度比以拍摄输入为 100%。",font=font(16),fill="#334d5c")
    for i,(key,rec) in enumerate(captures["rows"].items()):
        for j,(method,label) in enumerate((("input","原图"),("screen","原界面分支"),("selected",LABELS[captures["selected"]]))):
            path=(OUT/"captures"/key/"selected.png") if method=="selected" else OLD_PHOTOS/key/(method+".png")
            x,y=16+350*j,81+244*i
            ratio=rec["measurements"][method]["input_edge_gradient_ratio"]
            title="SQL" if key=="sql" else "文件列表"
            draw.text((x,y),f"{title} · {label}　{ratio:.1%}",font=font(15),fill="#183441")
            with Image.open(path) as im:
                panel.paste(im.crop(rec["figure"]),(x,y+30))
    panel.save(OUT/"capture_details.png")


def full_user_photos(captures):
    results={}
    for key,record in captures["rows"].items():
        source=ROOT/"results/photo_cases/inputs"/CASES[key]["source"]
        if digest(source)!=record["source_sha256"]:
            raise ValueError("Full-size capture differs from its registered input")
        folder=OUT/"captures"/key
        output=folder/"selected_full.png"
        restore_one(source,output)
        with Image.open(output) as full, Image.open(folder/"selected.png") as detail, Image.open(OLD_PHOTOS/key/"input.png") as observed:
            if full.mode!="RGB" or not full.info.get("icc_profile"):
                raise ValueError("Full photo should be an RGB PNG with its display profile")
            full_detail=np.array(full.crop(record["crop"]))
            diff=np.abs(np.subtract(full_detail,np.asarray(detail),dtype=np.int16))
            results[key]=dict(input_sha256=record["source_sha256"],output_sha256=digest(output),output_pixel_sha256=pixel_hash(np.asarray(full)),
                              dimensions=list(full.size),full_vs_crop_context_rgb_mae=float(diff.mean()),
                              measurements_on_registered_detail=capture_measure(np.asarray(observed),full_detail,record["flat"],record["text"]),
                              output=output.relative_to(OUT).as_posix())
    return results


def interval(effect):
    low,high=effect["ci95"]
    return f"{effect['mean']:+.3f} dB（95% 区间 {low:+.3f} 至 {high:+.3f}）"


def reports(report):
    s=report["domains"]
    pick=report["selection"]
    winner=pick["selected"]
    p=s["uhdm"]["contrasts"]["real_minus_synthetic_fft"]
    u=s["uhdm"]["contrasts"]
    direction=("区间完全位于零以上，支持在这批实拍样本上采用实拍微调。" if p["ci95"][0]>0 else
               "区间完全位于零以下，这批样本上合成微调占优。" if p["ci95"][1]<0 else
               "区间包含零，这组数据对两种来源的平均差异仍有不确定性。")
    lead=(f"同一轻量 CNN、同一批底图、相同训练步数，开启局部频谱处理后，实拍微调相对合成微调在 36 个新实拍场景上的平均差值为 "
          f"**{interval(p)}**。其中 {p['positive']} 个场景上升、{p['zero']} 个持平、{p['negative']} 个下降。{direction}")
    selected=s["uhdm"]["per_seed"][winner]["511"]
    mean=s["uhdm"]["means"]
    old=mean["input"]["psnr"]
    val_scores=pick["validation_mean_psnr"]
    deploy_text=(f"28 个验证场景选中 **{LABELS[winner]}**，三个训练种子的验证均值为 {val_scores[winner]:.3f} dB。"
                 f"预定交付的种子 511 在新实拍上达到 **{selected['psnr']:.3f} dB / SSIM {selected['ssim']:.4f}**，"
                 f"相对输入为 {selected['psnr']-old:+.3f} dB，相对微调前课程 CNN 为 {selected['psnr']-mean['B_511']['psnr']:+.3f} dB。")
    doc=["# 真实拍屏训练数据能改善多少",lead,deploy_text,
         "[汇报图页](index.html) · [新测试集逐图分数](test/uhdm/) · [统计明细与三种子结果](summary.json)",
         "## 训练和测试如何隔离",
         "从 UHDM 官方的 4,500 对训练样本中，在每个采集目录按事先确定的哈希顺序选 3 对训练、1 对验证，共 84 和 28 对。"
         "官方 500 对测试数据排除 33 对既往评估图和 2 个仅做过来源抽查的编号，从其余 465 对抽取 36 对。"
         "按裸文件 SHA-256 及整图和中心裁块的感知哈希筛查重复，后两项汉明距离均不超过 5 即视为近重复。"
         f"本轮实拍筛除 {len(report['audit']['rejects'])} 项，补足相同数量。全程使用原生中心裁块，长宽各最多 1,024 像素。"
         "验证目录与训练目录相同，官方测试承担主要泛化评估。[抽样规则](../../data/moire_training_ablation/design.json) · "
         "[实拍编号与排除记录](../../data/moire_training_ablation/uhdm.json) · [UHDM 作者项目页](https://xinyu-andy.github.io/uhdm-page/)",
         "每张 UHDM 干净训练裁块配两种输入。实拍输入来自原配对，合成输入使用独立公开图层，在线性光强上以 0.15 的幅度乘入。"
         "在两个输入上取相同位置和旋转翻转的 64 × 64 块，三种训练数据分别为全部合成、全部实拍、每批 4 实拍加 4 合成。"
         "每种训练方式再分别使用原始 RGB 或既有多尺度局部频谱处理。CNN 同时收到当前观测的 Haar 噪声估计，输出全幅 RGB 残差修正。"
         "6 组都从相同的 57,539 参数 B_511 权重开始，每组 3 个配对种子，各训练 480 步，每批 8 块、MSE、AdamW、余弦学习率。"
         "18 次训练都取末步权重。验证只挑选训练方案，交付种子预先定为 511。[训练锁定记录](training_lock.json) · [验证排名](selection.json)",
         "新 Enrico 界面和公开图层按独立顺序抽取，各 24 张，与既往 30 组界面、图层分离；图层也和本轮训练的 84 张分离。"
         "先合成原尺寸界面，再取中心裁块，同一干净界面额外作为负对照。17 张界面使用 1,024 × 1,024 裁块，另 7 张使用 540 × 960 全图。"
         "不同截图可能来自同一应用，该组测量特定生成方式下的界面迁移。"
         "[界面与纹理清单](../../data/moire_training_ablation/sources.json) · [Enrico 作者仓库](https://github.com/luileito/enrico) · "
         "[纹理数据来源](https://huggingface.co/datasets/99eren99/synthetic-moire-patterns)",
         "## 各方法的配对成绩",
         "原图与输出均在显示 sRGB 中按同尺寸原生像素评分。表内是每图等权的均值，训练组先在同图内平均三个配对种子。"
         "PSNR 与 SSIM 越高越好。外部 ESDNet 用作者发布的 UHDM 监督权重，含 5,934,156 个参数，约为课程 CNN 的 103 倍。"
         "训练数据量也有差异，因此将其作为实拍恢复的外部参照。",
         "| 方法 | 验证 PSNR | 实拍 PSNR | 实拍 SSIM | 合成界面 PSNR | 合成界面 SSIM |\n|---|---:|---:|---:|---:|---:|"]
    for k in ["input","B_511","bounded_ui",*ORDER,"esdnet"]:
        label=LABELS[k]+("（验证优胜）" if k==winner else "")
        mu=s["uhdm"]["means"][k]
        tv=f"{val_scores[k]:.3f}" if k in val_scores else "—"
        secondary=s["ui"]["means"].get(k)
        ui_psnr=f"{secondary['psnr']:.3f}" if secondary else "—"
        ui_ssim=f"{secondary['ssim']:.4f}" if secondary else "—"
        doc[-1]+=f"\n| {label} | {tv} | {mu['psnr']:.3f} | {mu['ssim']:.4f} | {ui_psnr} | {ui_ssim} |"
    differences=[("实拍 − 合成，开启频谱","real_minus_synthetic_fft"),("实拍 − 合成，关闭频谱","real_minus_synthetic_raw"),
                 ("混合 − 合成，开启频谱","mixed_minus_synthetic_fft"),("混合 − 实拍，开启频谱","mixed_minus_real_fft"),
                 ("开启 − 关闭频谱，合成微调","synthetic_fft_minus_raw"),("开启 − 关闭频谱，混合微调","mixed_fft_minus_raw"),
                 ("开启 − 关闭频谱，实拍微调","real_fft_minus_raw"),("训练来源与频谱的交互差值","source_fft_interaction")]
    doc+=["## 配对效应与种子敏感度",
          "主比较在开测前指定为“实拍微调 − 合成微调，均开启频谱”。同一张图先对三组训练种子的差值求平均，再按场景有放回抽样 10,000 次，报告百分位区间。"
          "种子改变样本顺序和增强，沿用同一网络初始化。其余比较为次要探索，区间逐项计算。交互差值为开启频谱时的来源差值减去关闭时的来源差值。",
          "| 36 个实拍场景上的比较 | 平均差和 95% 区间 | 种子 511 / 733 / 947（dB） |\n|---|---|---|"]
    for label,k in differences:
        row=u[k]
        seeds=" / ".join(f"{row['seed_means'][str(seed)]:+.3f}" for seed in SEEDS)
        doc[-1]+=f"\n| {label} | {interval(row)} | {seeds} |"
    cases=report["examples"]
    severity=report["audit"]["training_input_psnr"]
    fft=u["real_fft_minus_raw"]
    fft_statement=("在本轮实拍样本上，实拍微调后开启局部频谱有正向平均贡献。" if fft["ci95"][0]>0 else
                   "在本轮实拍样本上，实拍微调后关闭局部频谱的平均分更高。" if fft["ci95"][1]<0 else
                   "区间跨过零，实拍微调后增加局部频谱的平均贡献方向尚不确定。")
    doc += [f"同样使用实拍微调时，开启局部频谱相对关闭的差值为 {interval(fft)}。{fft_statement}",
          "![逐图差值与训练方式](paired_effects.png)",
          f"主差值中位数 {p['median']:+.3f} dB，范围 {p['minimum']:+.3f} 至 {p['maximum']:+.3f} dB。"
          f"下图为按预定规则得到的第 18 名 {cases['median']} 与最低差值 {cases['worst']}，每张展示同一 272 × 272 中心细节。"
          "整块 PNG 可用于放大核查。[中位样本所有输出](examples/median/) · [最低差值样本所有输出](examples/worst/)",
          "![两组公开实拍比较](paired_cases.png)",
          "## 恢复改善来自颜色还是局部细节",
          "对每张图计算相对干净参考的 RGB 残差。整图平均色差用三个通道平均残差的均方根表示。"
          "再从每个像素减去本图各通道的平均残差，计算剩余误差的均方根。两个量的平方相加等于该图的 RGB 均方误差。"
          "下表先逐图开方再取 36 图均值，单位均为 8 位色阶。剩余误差同时包含彩纹、模糊及对齐偏差。",
          "| 36 对实拍图 | 整图平均色差 | 减掉平均色差后的局部误差 |\n|---|---:|---:|"]
    for k in ("input","B_511","bounded_ui",winner,"esdnet"):
        mu=s["uhdm"]["per_seed"][k]["511"] if k in ARMS else s["uhdm"]["means"][k]
        label=LABELS[k]+("（交付种子 511）" if k==winner else "")
        doc[-1]+=f"\n| {label} | {mu['mean_color_rmse']:.2f} | {mu['spatial_rmse']:.2f} |"
    doc+=[
          "## 界面文字与颜色保真",
          "24 张干净界面按完全相同入口处理。RGB MAE 为 0 至 255 色阶绝对误差；边缘 MAE 只在干净参考亮度 Sobel 梯度达到 12 的像素上计算。"
          "明显改动指像素的任一通道至少变化 5 个色阶。下表为具体可部署的种子 511 和原分支。"
          f"共有 {s['clean_ui']['edge_scene_count']} 张界面含达阈值的边缘。边缘量度还包含图标和布局。",
          "| 干净界面处理 | 全图 RGB MAE | 边缘 RGB MAE | 明显改动比例 | 逐像素一致的界面 |\n|---|---:|---:|---:|---:|"]
    for k in ("B_511","bounded_ui",winner):
        mu=s["clean_ui"]["per_seed"][k]["511"] if k in ARMS else s["clean_ui"]["means"][k]
        n=s["clean_ui"]["deploy_exact_scenes"][k]
        doc[-1]+=f"\n| {LABELS[k]} | {mu['rgb_mae']:.3f} | {mu['edge_mae']:.3f} | {mu['fraction_ge5']:.1%} | {n}/24 |"
    doc+=["两张同学的无参考照片沿用此前登记的显示区域。背景指标为空白区去掉线性亮度渐变后的色度 RMS，数值下降对应较平的背景。"
          "文字指标为输入边缘位置上输出与输入的笔画梯度和之比。该比值结合原尺寸细节解释，不能代替 OCR 准确率。",
          "| 实拍界面 | 处理方法 | 背景彩色起伏 | 笔画梯度比 | RGB 平均变化 |\n|---|---|---:|---:|---|"]
    for key,photo in report["captures"]["rows"].items():
        for k,name in (("input","拍摄输入"),("screen","原界面分支"),("selected",LABELS[winner]),("esdnet","外部 ESDNet")):
            m=photo["measurements"][k]
            shift=" / ".join(f"{v:+.1f}" for v in m["mean_rgb_shift"])
            doc[-1]+=f"\n| {'SQL' if key=='sql' else '文件列表'} | {name} | {m['flat_opponent_rms']:.2f} | {m['input_edge_gradient_ratio']:.1%} | {shift} |"
    ui_delta=s["ui"]["contrasts"]["selected_minus_bounded_ui"]
    photo_measures={k:r["measurements"] for k,r in report["captures"]["rows"].items()}
    full_metrics={k:r["measurements_on_registered_detail"] for k,r in report["full_photos"].items()}
    photo_takeaway=(f"在 SQL 照片上，交付模型把背景彩纹起伏从 {photo_measures['sql']['input']['flat_opponent_rms']:.2f} "
                    f"压到 {photo_measures['sql']['selected']['flat_opponent_rms']:.2f}，小字梯度降至输入的 "
                    f"{photo_measures['sql']['selected']['input_edge_gradient_ratio']:.1%}。原界面分支将背景压到 "
                    f"{photo_measures['sql']['screen']['flat_opponent_rms']:.2f}，笔画梯度为 "
                    f"{photo_measures['sql']['screen']['input_edge_gradient_ratio']:.1%}。"
                    "课堂展示小字时选用原界面分支。展示复杂自然画面的拍屏恢复时，使用实拍微调权重，并同时展示中位和回退样本。")
    doc+=[f"对另 24 张有干净参考的合成界面，实拍验证选中的方案相对原界面分支为 {interval(ui_delta)}。"
          "这些截图保留了目标字形，补充了两张课堂照片只能看笔画代理指标的限制。",
          "![原版与新模型的相同文字裁框](capture_details.png)",
          "两张课堂原图也使用交付模型按整幅原尺寸处理，结果嵌入 sRGB 色彩配置。上表与小字对照使用预先登记的局部上下文。"
          f"改为整图推理后，在同一文字框重测，SQL 和文件列表的笔画梯度分别为输入的 "
          f"{full_metrics['sql']['input_edge_gradient_ratio']:.1%} 和 {full_metrics['explorer']['input_edge_gradient_ratio']:.1%}，"
          f"背景彩纹起伏分别为 {full_metrics['sql']['flat_opponent_rms']:.2f} 和 {full_metrics['explorer']['flat_opponent_rms']:.2f}。"
          "[SQL 完整输出](captures/sql/selected_full.png) · "
          "[文件列表完整输出](captures/explorer/selected_full.png)",
          "## 如何解释这轮结果",
          photo_takeaway,
          f"84 张相同底图上，真实受扰输入平均 {severity['real_raw']['mean']:.3f} dB，合成受扰输入平均 "
          f"{severity['synthetic_raw']['mean']:.3f} dB。两种训练来源同时带入干扰强度、相机色调、清晰度与可能的配准误差。"
          "因此主比较估计的是这两种实际可用训练配方的总差异，单凭它无法确定哪种成像因素贡献最多。"
          "[每张训练底图的两种退化程度](training_inputs.json)",
          f"验证优胜方案平均三个种子，相对微调前 CNN 的实拍差值为 {interval(u['selected_minus_B_511'])}，"
          f"相对外部 ESDNet 为 {interval(u['selected_minus_esdnet'])}。训练量固定、小型 CNN 的感受野有限，"
          "且抽样只覆盖一个真实配对库的中心区域。重复筛查用视觉指纹，相似构图和同一设备产生的相关性仍可能存在。"
          "置信区间反映本次场景抽样，不涵盖其他设备、网络初始化或多次独立数据集的差异。",
          "## 在本机复现",
          "在项目根目录按下列顺序执行。准备步骤可复用已校验的原文件，训练支持从每 80 步的检查点恢复。评分之前会核对锁定的选模记录、全部权重和既有公开比较模型。",
          "```powershell\n$env:MKL_THREADING_LAYER='SEQUENTIAL'\npython prepare_moire_ablation.py\npython evaluate_moire_ablation.py --register\npython train_moire_ablation.py fit\npython train_moire_ablation.py select\npython evaluate_moire_ablation.py\npython report_moire_ablation.py\n```",
          "试用验证集选定的模型时，输入不透明 PNG 或 JPEG，指定另一个 PNG 文件保存结果。以下例子处理报告中位样本的完整测试裁块。",
          "```powershell\npython train_moire_ablation.py restore --input results/moire_training_ablation/examples/median/input.png --output restored_moire.png\n```",
          "课堂上的文字界面可用既有的保字分支处理，保存原色彩空间以及适于展示的 sRGB 结果。",
          "```powershell\npython restore_photo.py --noisy results/photo_cases/inputs/screen_sql.png --screen-moire --out results/screen_sql_demo\n```",
          "[项目此前的实拍和合成基准](../paired_moire/README.md) · [外部模型作者主页](https://xinyu-andy.github.io/uhdm-page/)"]
    (OUT/"README.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")
    render_html(report,lead,deploy_text,photo_takeaway)


def render_html(report,lead,deploy,photo_takeaway):
    from html import escape
    choice=report["selection"]["selected"]
    mu=report["domains"]["uhdm"]["means"]
    rows=[]
    for k in ("input","B_511","bounded_ui",*ORDER,"esdnet"):
        note="（验证优胜）" if k==choice else ""
        rows.append(f"<tr><th>{LABELS[k]}{note}</th><td>{mu[k]['psnr']:.3f}</td><td>{mu[k]['ssim']:.4f}</td></tr>")
    s='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实拍屏训练数据消融 · DSP 课程实验</title><style>
body{font:17px/1.75 "Microsoft YaHei",sans-serif;color:#172f39;background:#fbfbf8;max-width:1050px;margin:0 auto;padding:3vw}
h1{font-size:clamp(28px,5vw,44px);line-height:1.2}h2{margin-top:2em;font-size:24px}a{color:#09695e}img{max-width:100%;height:auto}
table{border-collapse:collapse;width:min(100%,700px);font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #ccd7d7;padding:.32em .65em;text-align:right}
th:first-child{text-align:left}figcaption{color:#475c63;font-size:15px}figure{margin:1.3em 0}nav{display:flex;gap:1.25em;flex-wrap:wrap}nav a{white-space:nowrap}
.compare{position:relative;max-width:680px;aspect-ratio:1;--split:50%}.compare img{position:absolute;width:100%;inset:0}.compare .after{clip-path:inset(0 calc(100% - var(--split)) 0 0)}
.compare:after{position:absolute;content:"";top:0;bottom:0;left:var(--split);border-left:2px solid white;box-shadow:0 0 2px #333}
input[type=range]{width:min(100%,680px);accent-color:#09695e}select{padding:.25em .45em;font:inherit}
</style><main><nav><a href="../paired_moire/index.html">前一轮拍屏对照</a><a href="README.md">完整实验说明</a><a href="summary.json">逐项统计</a></nav>
<h1>真实拍屏训练数据能改善多少</h1>'''
    s+="<p>"+escape(lead.replace("**",""))+"</p><p>"+escape(deploy.replace("**",""))+"</p>"
    for title,image,alt in (("36 个新场景的配对表现","paired_effects.png","每个实拍场景的主差值与六种训练方案的增益"),
                            ("下中位样本与最低差值样本","paired_cases.png","同位置的实拍输入、合成微调、实拍微调与配对参考"),
                            ("课堂照片的小字保留程度","capture_details.png","SQL 与文件列表中的原图、保字分支与验证优胜模型")):
        s+=f'<h2>{title}</h2><figure><a href="{image}"><img src="{image}" loading="lazy" alt="{alt}"></a><figcaption>{alt}</figcaption></figure>'
        if image=="paired_cases.png":
            ex=report["examples"]
            s+=f'''<label>完整实拍裁块 <select id="example"><option value="median">下中位样本 {ex["median"]}</option>
<option value="worst">最低差值样本 {ex["worst"]}</option></select></label>
<p>左侧为验证集选中的模型，右侧为拍摄输入。拖动滑块比较同一位置。</p>
<div class="compare" id="frame"><img id="before" src="examples/median/input.png" alt="原始拍摄输入">
<img id="after" class="after" src="examples/median/{choice}.png" alt="选定模型输出"></div>
<input id="slider" type="range" min="0" max="100" value="50" aria-label="移动处理前后分界">
<p><a id="gt" href="examples/median/reference.png">打开此场景的原尺寸干净参考</a></p>
<script>
const slider=document.getElementById("slider"),frame=document.getElementById("frame");
slider.addEventListener("input",()=>frame.style.setProperty("--split",slider.value+"%"));
document.getElementById("example").addEventListener("change",event=>{{
  const folder="examples/"+event.target.value+"/";
  document.getElementById("before").src=folder+"input.png";
  document.getElementById("after").src=folder+"{choice}.png";
  document.getElementById("gt").href=folder+"reference.png";
}});
</script>'''
        if image=="capture_details.png":
            s+="<p>"+escape(photo_takeaway)+"</p>"
            s+='<nav><a href="captures/sql/selected_full.png">SQL 整幅输出</a><a href="captures/explorer/selected_full.png">文件列表整幅输出</a><a href="captures/sql/selected.png">SQL 实测裁块</a><a href="captures/explorer/selected.png">文件列表实测裁块</a></nav>'
    s+="<h2>实拍测试的平均成绩</h2><table><thead><tr><th>方法</th><th>PSNR（dB）</th><th>RGB SSIM</th></tr></thead><tbody>"+"".join(rows)+"</tbody></table>"
    s+="<p>训练组先在每个场景内平均三个种子。外部 ESDNet 采用作者公布的 UHDM 权重。</p>"
    selected=report["domains"]["uhdm"]["per_seed"][choice]["511"]
    s+=(f"<p>交付模型的实拍局部误差从 {mu['input']['spatial_rmse']:.2f} 变为 {selected['spatial_rmse']:.2f}，"
        f"整图平均色差从 {mu['input']['mean_color_rmse']:.2f} 变为 {selected['mean_color_rmse']:.2f}。"
        "两项都按 0 至 255 色阶计，数值越小越接近配对参考。</p>")
    s+="<h2>换成文字界面时的表现</h2><p>24 张界面各提供一张合成受扰图和一张干净图，两次处理使用同一设置。新训练模型使用预定交付种子 511。</p>"
    s+="<table><thead><tr><th>处理方法</th><th>受扰界面 PSNR（dB）</th><th>干净界面边缘误差</th><th>干净界面明显改动</th></tr></thead><tbody>"
    for k in dict.fromkeys(("input","bounded_ui","synthetic_fft",choice)):
        ui,clean=report["domains"]["ui"],report["domains"]["clean_ui"]
        result=ui["per_seed"][k]["511"] if k in ARMS else ui["means"][k]
        guard=clean["per_seed"][k]["511"] if k in ARMS else clean["means"][k]
        s+=f"<tr><th>{LABELS[k]}</th><td>{result['psnr']:.3f}</td><td>{guard['edge_mae']:.2f}</td><td>{guard['fraction_ge5']:.1%}</td></tr>"
    s+="</tbody></table><p>边缘误差是相对干净参考的 RGB 绝对误差。明显改动指一个像素至少有一个通道变化达到 5 个色阶。</p></main></html>"
    (OUT/"index.html").write_text(s,encoding="utf-8")


def main():
    lock,choice=evaluation_lock()
    splits,extra=sources()
    audit=audit_data(splits,extra)
    all_rows={k:read_rows(k,recs,lock) for k,recs in (("uhdm",splits["test"]),("ui",extra["ui"]),("clean_ui",extra["ui"]))}
    stats={k:summarize(rows,k,choice["selected"]) for k,rows in all_rows.items()}
    captures=json.loads((OUT/"captures"/"summary.json").read_bytes())
    if captures["evaluation_sha256"]!=lock:
        raise ValueError("Capture provenance differs")
    draw_effects(stats)
    primary=stats["uhdm"]["contrasts"]["real_minus_synthetic_fft"]
    examples=build_images(primary,splits["test"],all_rows["uhdm"],choice)
    photo_image(captures)
    report=dict(evaluation_sha256=lock,report_code_sha256=digest(Path(__file__)),selection=choice,
                domains=stats,examples=examples,audit=audit,captures=captures,
                full_photos=full_user_photos(captures))
    write_json(OUT/"summary.json",report)
    reports(report)
    print("Primary real minus synthetic with FFT",interval(primary),"positive",primary["positive"],"/",primary["n"],flush=True)
    print("Complete",OUT/"index.html",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with torch.inference_mode(),threadpool_limits(limits=1,user_api="blas"):
        main()
