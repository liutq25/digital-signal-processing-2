"""Compute scene-paired effects and produce the fixed strength-matching figures."""
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
from threadpoolctl import threadpool_limits

from evaluate_moire_ablation import OLD_PHOTOS, pixel_hash
from evaluate_moire_strength import case_stamp, diagnostic_arms, restore, source_lock
from fetch_paired_moire import digest, write_json
from fit_moire_strength import (ARMS, DATA, MODES, NEW, OLD, OLD_CACHE, OLD_OUT, OLD_PLAN, OUT, PLAN,
                                PREVIOUS, ROOT, SEEDS, WEIGHTS, load_models, read)
from prepare_moire_strength import fresh_test
from prepare_moire_ablation import center_box
from report_moire_ablation import boot, font
from train_moire_ablation import INPUTS, observed_features, predict, read_real


LABEL = {"real_high":"强实拍","synthetic_high":"强合成","real_low":"弱实拍残差","synthetic_low":"弱合成",
         "input":"未处理输入","B_511":"微调前 CNN","bounded_ui":"原界面保字分支"}


def label(arm):
    if arm in LABEL:
        return LABEL[arm]
    source,mode = arm.rsplit("_",1)
    return LABEL[source]+(" + 局部频谱" if mode=="fft" else " + 原图输入")


def collect(choice, stamp):
    sources = fresh_test()["pairs"]
    actual = {p.parent.name for p in (OUT/"test").glob("*/scores.json")}
    if actual!=set(sources) or len(actual)!=PLAN["test_count"]:
        raise ValueError("Incomplete new test set")
    rows = {}
    for key in sources:
        r = read(OUT/"test"/key/"scores.json")
        if (r["id"]!=key or r["stamp"]!=stamp or r["crop"]!=list(center_box(sources[key]["gt"]["dimensions"])) or
                set(r["baselines"])!={"input","B_511"} or set(r["arms"])!=set(ARMS) or
                any(set(v)!=set(map(str,SEEDS)) for v in r["arms"].values())):
            raise ValueError("Score row provenance mismatch")
        rows[key]=r
    metrics=("psnr","ssim","mean_color_rmse","spatial_rmse")
    def val(row, arm, metric, seed=None):
        if arm in row["baselines"]:
            return row["baselines"][arm][metric]
        return float(np.mean([row["arms"][arm][str(s)][metric] for s in ([seed] if seed else SEEDS)]))
    def average(method,metric,seed=None):
        vals=[val(r,method,metric,seed) for r in rows.values()]
        if not np.isfinite(vals).all():
            raise ValueError("Invalid paired quality score")
        return float(np.mean(vals))
    means={k:{m:average(k,m) for m in metrics} for k in ("input","B_511",*ARMS)}
    per_seed={arm:{str(s):{m:average(arm,m,s) for m in metrics} for s in SEEDS} for arm in ARMS}
    terms={}
    for mode in MODES:
        def arm(source): return source+"_"+mode
        for name,a,b in (("high_source","real_high","synthetic_high"),("low_source","real_low","synthetic_low"),
                         ("unmatched","real_high","synthetic_low"),("synthetic_strength","synthetic_high","synthetic_low"),
                         ("real_strength","real_high","real_low")):
            terms[name+"_"+mode]={arm(a):1,arm(b):-1}
        terms["interaction_"+mode]={arm("real_high"):1,arm("synthetic_high"):-1,arm("real_low"):-1,arm("synthetic_low"):1}
    for source in PLAN["arms"]:
        terms[source+"_fft_minus_raw"]={source+"_fft":1,source+"_raw":-1}
    terms["selected_minus_input"]={choice["selected"]:1,"input":-1}
    terms["selected_minus_initial"]={choice["selected"]:1,"B_511":-1}
    effects={}
    for name,coeff in terms.items():
        def diff(row,seed=None):
            return sum(w*val(row,k,"psnr",seed) for k,w in coeff.items())
        scene={k:diff(r) for k,r in rows.items()}
        effects[name]=dict(**boot(list(scene.values())), scene=scene,
            seed_means={str(s):float(np.mean([diff(r,s) for r in rows.values()])) for s in SEEDS})
    return rows,dict(n=len(rows),means=means,per_seed=per_seed,effects=effects)


def describe(values):
    array=np.asarray(values,float)
    return dict(mean=float(array.mean()),median=float(np.median(array)),min=float(array.min()),
                max=float(array.max()),p90=float(np.percentile(array,90)))


def calibration_summary():
    data=read(OUT/"matching.json")["scenes"]
    old=read(OLD_OUT/"training_inputs.json")["scenes"]
    if list(data)!=list(old) or len(data)!=84:
        raise ValueError("Training scenes or training order differ")
    profile={k:{m:describe([r["profiles"][k][m] for r in data.values()]) for m in
             ("psnr","newly_at_endpoint","mean_color_rmse","spatial_rmse")} for k in ARMS}
    match={}
    for tier in ("low","high"):
        for mode in MODES:
            key=tier+"_"+mode
            diffs=[abs(r["matches"][key]["scene_gap_db"]) for r in data.values()]
            if max(diffs)>PLAN["match_tolerance_db"]:
                raise ValueError("Mismatched training severity")
            match[key]=dict(absolute_psnr_difference=describe(diffs),
                median_patch_abs_rmse_difference=describe([r["matches"][key]["patch_abs_rmse_median"] for r in data.values()]))
    examples=sorted(data,key=lambda k:(data[k]["profiles"]["real_high_raw"]["psnr"],k))
    adjustments={k:dict(gain=describe([r["after_fft"][k]["gain"] for r in data.values()]),
                        before_abs_db_gap=describe([abs(r["after_fft"][k]["before_psnr"]-r["after_fft"][k]["anchor_psnr"])
                                                    for r in data.values()])) for k in ("synthetic_high","real_low")}
    ties={k:{s:n for s,n in v["upper_tie_counts"].items() if n} for k,v in data.items() if any(v["upper_tie_counts"].values())}
    noise_levels={arm:[] for arm in ARMS}
    for key in data:
        name=key.replace("/","-")+".npz"
        with np.load(OLD_CACHE/name) as old_file,np.load(DATA/"training_crops_v2"/name) as new_file:
            previous,current=old_file["levels"],new_file["levels"]
            for arm in ARMS:
                level=previous[INPUTS.index(OLD[arm])] if arm in OLD else current[INPUTS.index(NEW[arm])]
                noise_levels[arm].append(float(level)*255)
    return dict(n=len(data),profiles=profile,matches=match,generator_gain=describe([r["linear_light_gain"] for r in data.values()]),
                attenuation=describe([r["capture_residual_fraction"] for r in data.values()]),post_fft=adjustments,
                haar_mad_8bit={arm:describe(v) for arm,v in noise_levels.items()},
                training_example=examples[(len(examples)-1)//2],tie_adjustments=ties)


def sampled_patch_strength():
    """Audit the error in the actual optimizer samples, including overlap and repeated draws."""
    old=read(OLD_OUT/"training_inputs.json")["scenes"]
    new=read(OUT/"matching.json")["scenes"]
    ids=list(old)
    side,batch,steps=OLD_PLAN["patch"],OLD_PLAN["batch"],OLD_PLAN["steps"]
    slots={seed:[[] for _ in ids] for seed in SEEDS}
    for seed in SEEDS:
        rng=np.random.default_rng(np.random.SeedSequence([seed,814]))
        order=np.concatenate([rng.permutation(len(ids)) for _ in range((steps*batch+len(ids)-1)//len(ids))])
        for step in range(1,steps+1):
            aug=np.random.default_rng(np.random.SeedSequence([seed,step,157]))
            for idx in order[(step-1)*batch:step*batch]:
                a,b,c,d=old[ids[idx]]["box"]
                x,y=int(aug.integers(c-a-side+1)),int(aug.integers(d-b-side+1))
                aug.integers(4)
                aug.integers(2)
                slots[seed][idx].append((y,x))
    energies={seed:{arm:[] for arm in ARMS} for seed in SEEDS}
    for i,key in enumerate(ids):
        name=key.replace("/","-")+".npz"
        original,modified=OLD_CACHE/name,DATA/"training_crops_v2"/name
        if digest(original)!=old[key]["cache_sha256"] or digest(modified)!=new[key]["cache_sha256"]:
            raise ValueError("The cropped tensors used in the training-strength audit have changed")
        with np.load(original) as prior, np.load(modified) as matched:
            target=prior["target"]
            for arm in ARMS:
                obs=prior[OLD[arm]] if arm in OLD else matched[NEW[arm]]
                diff=np.subtract(obs,target,dtype=np.float32)
                squares=(diff*diff).sum(axis=2)
                # All RGB code differences and their summed areas are exact in the selected integer range.
                integral=cv2.integral(squares,sdepth=cv2.CV_64F)
                for seed in SEEDS:
                    y,x=np.asarray(slots[seed][i]).T
                    totals=integral[y+side,x+side]-integral[y,x+side]-integral[y+side,x]+integral[y,x]
                    energies[seed][arm].extend((totals/(side*side*3)).tolist())
    report={}
    for seed,methods in energies.items():
        if any(len(vals)!=steps*batch for vals in methods.values()):
            raise ValueError("The scheduled crop audit skipped an optimizer slot")
        psnr={arm:float(10*np.log10(255**2/np.mean(vals))) for arm,vals in methods.items()}
        differences={}
        for tier in ("high","low"):
            for mode in MODES:
                key=tier+"_"+mode
                a,b="real_"+key,"synthetic_"+key
                delta=np.abs(np.sqrt(methods[a])-np.sqrt(methods[b]))
                differences[key]=dict(pooled_db=psnr[a]-psnr[b],paired_patch_abs_rmse_median=float(np.median(delta)))
        report[str(seed)]=dict(patches=steps*batch,pooled_psnr=psnr,matches=differences)
    return report


def controls(choice,stamp):
    panel=read(PREVIOUS/"sources.json")["ui"]
    methods=["input","bounded_ui",*diagnostic_arms(choice)]
    results={}
    for domain in ("ui","clean_ui"):
        rows=[]
        for key in panel:
            r=read(OUT/"controls"/domain/(key+".json"))
            if r["stamp"]!=stamp or set(r["scores"])!=set(methods) or r["id"]!=key:
                raise ValueError("Screen control record differs")
            rows.append(r["scores"])
        result={}
        metrics=("psnr","ssim","edge_mae") if domain=="ui" else ("rgb_mae","edge_mae","fraction_ge5","ssim")
        for arm in methods:
            result[arm]={}
            for metric in metrics:
                valid=[row[arm][metric] for row in rows if row[arm][metric] is not None]
                if metric!="edge_mae" and len(valid)!=len(rows):
                    raise ValueError("Undefined screen control value")
                result[arm][metric]=float(np.mean(valid)) if valid else None
            result[arm]["exact_scenes"]=sum(row[arm]["exact"] for row in rows)
        results[domain]=dict(n=len(rows),edge_scenes=sum(r["input"]["edge_mae"] is not None for r in rows),
                             means=result)
    return results


def write_same_pixel_png(path,arr):
    if path.exists():
        with Image.open(path) as img:
            if not np.array_equal(img,arr):
                raise ValueError("Previously exported figure source differs")
    else:
        Image.fromarray(arr).save(path)


def training_figure(cal):
    key=cal["training_example"]
    name=key.replace("/","-")+".npz"
    info=read(OUT/"matching.json")["scenes"][key]
    panel=Image.new("RGB",(1226,367),"#fafaf9")
    draw=ImageDraw.Draw(panel)
    draw.text((14,9),"同一张底图，误差能量相同的两种退化",font=font(25,True),fill="#173345")
    draw.text((14,47),f"训练样本 {key}，按强实拍输入 PSNR 取下中位。每列展示相同的 224 × 224 原生像素。",font=font(15),fill="#3b5560")
    with np.load(OLD_CACHE/name) as old, np.load(DATA/"training_crops_v2"/name) as new:
        for i,(arm,arr) in enumerate((("reference",old["target"]),("real_low_raw",new["real_raw"]),
                                      ("synthetic_low_raw",old["synthetic_raw"]),("real_high_raw",old["real_raw"]),
                                      ("synthetic_high_raw",new["synthetic_raw"]))):
            h,w=arr.shape[:2]
            x,y=(w-224)//2,(h-224)//2
            left=14+i*243
            text="干净参考" if arm=="reference" else LABEL[arm.rsplit("_",1)[0]]
            draw.text((left,82),text,font=font(17,True),fill="#173345")
            panel.paste(Image.fromarray(arr[y:y+224,x:x+224]),(left,111))
            if arm!="reference":
                draw.text((left,339),f"整块输入 {info['profiles'][arm]['psnr']:.3f} dB",font=font(14),fill="#3b5560")
    panel.save(OUT/"training_pairs.png")


def effect_figure(result):
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False})
    primary=result["effects"]["high_source_fft"]
    fig,(left,right)=plt.subplots(1,2,figsize=(12.0,4.6),gridspec_kw={"width_ratios":[1,1.3]})
    fig.subplots_adjust(left=.09,right=.97,top=.80,bottom=.18,wspace=.27)
    for source,name,color,mark in (("real","实拍来源","#146f65","o"),("synthetic","合成来源","#985737","s")):
        series=[result["means"][source+"_"+tier+"_fft"]["psnr"] for tier in ("low","high")]
        left.plot([0,1],series,marker=mark,lw=2.6,ms=8,label=name,color=color)
    left.set_xlim(-.17,1.17)
    left.margins(y=.23)
    left.set(xticks=[0,1],xticklabels=["匹配弱退化","匹配强退化"],ylabel="新实拍测试 PSNR（dB）")
    left.set_title("训练强度与来源",loc="left",fontweight="bold")
    left.legend(frameon=False,fontsize=10)
    vals=sorted(primary["scene"].values())
    right.bar(np.arange(1,len(vals)+1),vals,color=["#146f65" if v>=0 else "#a6533c" for v in vals])
    right.axhline(0,lw=.8,color="#333")
    right.axhline(primary["mean"],ls="--",color="#233c56",label=f"均值 {primary['mean']:+.2f} dB")
    right.set(xticks=[1,6,12,18,24,30,36],xlabel="按差值排序的 36 个新场景",ylabel="强实拍微调 − 强合成微调（dB）")
    right.set_title("同强度下的逐场景差值",loc="left",fontweight="bold")
    right.legend(frameon=False,fontsize=10)
    fig.suptitle("匹配训练误差后，实拍来源能带来多少收益",x=.055,y=.98,ha="left",fontsize=19,fontweight="bold")
    fig.savefig(OUT/"paired_effects.png",dpi=150)
    plt.close(fig)


def real_figures(choice,records,rows,result):
    ds=result["effects"]["high_source_fft"]["scene"]
    ordered=sorted(ds,key=lambda k:(ds[k],k))
    picked=dict(median=ordered[(len(ordered)-1)//2],worst=ordered[0])
    models=load_models()
    panel=Image.new("RGB",(1134,728),"#fafaf9")
    draw=ImageDraw.Draw(panel)
    draw.text((14,8),"同强度实拍微调与合成微调的原尺寸比较",font=font(25,True),fill="#183644")
    draw.text((14,45),"图像使用预定种子 511。每列展示同一个 256 × 256 中心细节，分数按完整测试裁块计算。",font=font(15),fill="#3b5560")
    for i,(rank,key) in enumerate(picked.items()):
        obs,ref,_=read_real(records[key])
        f=observed_features(obs)
        dest=OUT/"examples"/rank
        dest.mkdir(parents=True,exist_ok=True)
        images=dict(input=obs,reference=ref)
        for arm in dict.fromkeys(("real_high_fft","synthetic_high_fft",choice["selected"])):
            image=predict(models[arm,511],f[arm.rsplit("_",1)[1]])
            if pixel_hash(image)!=rows[key]["arms"][arm]["511"]["pixel_sha256"]:
                raise ValueError("Image shown differs from the evaluated prediction")
            images[arm]=image
        if pixel_hash(obs)!=rows[key]["baselines"]["input"]["pixel_sha256"] or pixel_hash(ref)!=rows[key]["target_hash"]:
            raise ValueError("Test example geometry differs")
        for arm,image in images.items():
            write_same_pixel_png(dest/(arm+".png"),image)
        if rank=="median":
            with tempfile.TemporaryDirectory() as tmp:
                check=Path(tmp)/"restored.png"
                restore(dest/"input.png",check)
                with Image.open(check) as im:
                    if not np.array_equal(im,images[choice["selected"]]):
                        raise ValueError("Deployed raster does not match the benchmark")
        y0=79+i*322
        subtitle="第 18 名（下中位）" if rank=="median" else "最低差值"
        draw.text((14,y0),f"{subtitle}   UHDM {key}   三种子平均差值 {ds[key]:+.2f} dB",font=font(17,True),fill="#183644")
        for j,(arm,name) in enumerate((("input","拍摄输入"),("synthetic_high_fft","强合成微调"),
                                       ("real_high_fft","强实拍微调"),("reference","配对参考"))):
            arr=images[arm]
            h,w=arr.shape[:2]
            x,y=(w-256)//2,(h-256)//2
            left=14+j*280
            panel.paste(Image.fromarray(arr[y:y+256,x:x+256]),(left,y0+29))
            if arm!="reference":
                v=(rows[key]["baselines"]["input"] if arm=="input" else rows[key]["arms"][arm]["511"])["psnr"]
                name+=f"  {v:.2f} dB"
            draw.text((left,y0+287),name,font=font(15),fill="#183644")
    panel.save(OUT/"paired_cases.png")
    return picked


def photos(summary):
    panel=Image.new("RGB",(1068,1088),"#fafaf9")
    draw=ImageDraw.Draw(panel)
    draw.text((14,9),"匹配训练强度后，课堂小字保留了多少",font=font(25,True),fill="#183644")
    draw.text((14,47),"百分比为预选文字边缘上的输出梯度与输入梯度之比。两张照片均无配对干净参考。",font=font(15),fill="#3b5560")
    for i,(key,r) in enumerate(summary["rows"].items()):
        section_y=79+i*503
        draw.text((14,section_y),"SQL 界面" if key=="sql" else "文件列表",font=font(19,True),fill="#183644")
        for j,(arm,title) in enumerate((("input","原始输入"),("synthetic_low_fft","弱合成微调"),("real_low_fft","弱实拍残差微调"),
                                        ("bounded_ui","原界面保字分支"),("synthetic_high_fft","强合成微调"),("real_high_fft","强实拍微调"))):
            if arm in ("input","bounded_ui"):
                path=OLD_PHOTOS/key/("input.png" if arm=="input" else "screen.png")
            else:
                path=OUT/"captures"/key/(arm+".png")
            x,y=14+(j%3)*350,section_y+30+(j//3)*234
            ratio=r["measurements"][arm]["input_edge_gradient_ratio"]
            draw.text((x,y),f"{title}   {ratio:.1%}",font=font(16),fill="#183644")
            with Image.open(path) as im:
                panel.paste(im.crop(r["figure"]),(x,y+26))
    panel.save(OUT/"capture_details.png")


def interval(row):
    a,b=row["ci95"]
    return f"{row['mean']:+.3f} dB（95% 区间 {a:+.3f} 至 {b:+.3f}）"


def conclusion(row):
    low,high=row["ci95"]
    if low>0:
        return "区间位于零以上，支持同等全图误差下实拍来源在这批实拍测试图上的平均优势。"
    if high<0:
        return "区间位于零以下，同强度合成来源在这批实拍测试图上的平均分较高。"
    return "区间跨过零，这批数据仍允许两种来源分别占优，也不足以判定两者等效。"


def markdown(report):
    choice=report["selection"]
    winner=choice["selected"]
    cal=report["calibration"]
    test=report["test"]
    effect=test["effects"]
    primary=effect["high_source_fft"]
    pr=cal["profiles"]
    hi,lo=pr["real_high_raw"]["psnr"]["mean"],pr["synthetic_low_raw"]["psnr"]["mean"]
    worst_match=max(v["absolute_psnr_difference"]["max"] for v in cal["matches"].values())
    deployed=test["per_seed"][winner]["511"]
    base=test["means"]["input"]
    lead=(f"在 36 个此前未评估的 UHDM 实拍场景上，同样开启局部频谱、逐张匹配强退化输入的误差后，"
          f"实拍微调减合成微调的平均 PSNR 差为 **{interval(primary)}**，"
          f"{primary['positive']} 张上升、{primary['zero']} 张持平、{primary['negative']} 张下降。"+conclusion(primary))
    validation_delta=choice["validation_psnr"]["synthetic_high_fft"]-choice["validation_psnr"]["synthetic_low_fft"]
    gap_text=(
        f"在同一批新图上重测上一轮的训练配方，原始“强实拍 − 弱合成”差值为 {interval(effect['unmatched_fft'])}。"
        f"固定训练来源只把合成退化由弱增强到强，测试分数变化为 {interval(effect['synthetic_strength_fft'])}。"
        "这一项也是原始差值减去强度匹配后差值的场景内配对估计。"
        f"相同的合成强弱比较在 28 个验证场景上为 {validation_delta:+.3f} dB。"
        +("验证与新测试的平均方向相反，这一强度效应对场景选择敏感。" if validation_delta*effect['synthetic_strength_fft']['mean']<0 else ""))
    parts=["# 全图误差匹配后的拍屏莫尔纹实验",lead,gap_text,
           "[打开上台汇报图页](index.html) · [全部逐场景分数与统计](summary.json)",
           "## 这次改变了什么",
           f"前一轮 84 个相同干净目标上的原实拍和原合成输入平均为 {hi:.3f} 和 {lo:.3f} dB。"
           "全文的全图强度按完整的 1,024 × 1,024 原生中心裁块计算。"
           "这会把训练来源与总体误差强度混在一起。这次把每张原图补齐为下面四种训练观测，底图、图层、取块坐标、增强操作都与前一轮对应。",
           "| 训练观测 | 构造方法 | 强度锚点 |\n|---|---|---|\n"
           "| 强实拍 | 直接使用原配对拍摄 | 本场景实拍输入 |\n"
           "| 强合成 | 同一张纹理图层按原线性光强乘性公式叠加，只调整增益 | 逐张对齐强实拍 |\n"
           "| 弱合成 | 原生成器，图层增益 0.15 | 本场景原合成输入 |\n"
           "| 弱实拍残差 | 在显示 RGB 中按比例混合实拍观测与干净训练参考 | 逐张对齐弱合成 |",
           "每种观测分别进入两个前端。原图前端使用 RGB 与 Haar 噪声估计。频谱前端先做既有的多尺度局部傅里叶处理，再输入同一 CNN。"
           "傅里叶处理会改变误差，因此对两个新增组的滤后残差再做一次标量校准，以控制 CNN 实际收到的训练强度。"
           "强合成训练使用了这 84 对实拍的逐场景强度标量。只有未配对照片时，如何估计这些强度还需单独验证。"
           "验证、测试和单图推理时，恢复算法只接收受扰图，干净参考只用于评分。[事先固定的方案](../../data/moire_strength/design.json)",
           "![同一底图的四类训练观测](training_pairs.png)",
           "## 能量是否真的匹配",
           f"每张训练图都在 RGB 的 8 位整数域核验 PSNR。84 张图、两档强度、两种前端共 336 个配对检查，"
           f"预先设定的容许误差是 0.05 dB，实测最大绝对差 **{worst_match:.4f} dB**。",
           "| 进入 CNN 的训练图 | 强实拍 PSNR | 强合成 PSNR | 弱实拍残差 PSNR | 弱合成 PSNR |\n|---|---:|---:|---:|---:|"]
    for mode,title in (("raw","原图输入"),("fft","局部频谱后")):
        vals=" | ".join(f"{pr[k+'_'+mode]['psnr']['mean']:.3f}" for k in ("real_high","synthetic_high","real_low","synthetic_low"))
        parts[-1]+=f"\n| {title} | {vals} |"
    gm,at=cal["generator_gain"],cal["attenuation"]
    patch=cal["matches"]["high_raw"]["median_patch_abs_rmse_difference"]["median"]
    ties=cal["tie_adjustments"]
    replay=report["replay"]
    schedule=report["optimizer_patches"]
    draw_gaps=" / ".join(f"{schedule[str(seed)]['matches']['high_fft']['pooled_db']:+.3f}" for seed in SEEDS)
    parts += [f"强合成的线性光强增益中位数为 {gm['median']:.3f}，范围 {gm['min']:.3f} 至 {gm['max']:.3f}。"
              f"弱实拍残差的保留比例中位数为 {at['median']:.1%}。强合成和弱实拍在滤后使用的校准倍数中位数分别为 "
              f"{cal['post_fft']['synthetic_high']['gain']['median']:.3f} 和 {cal['post_fft']['real_low']['gain']['median']:.3f}。"
              f"逐个 64 × 64 方块比较时，强实拍与强合成的局部 RGB 均方根误差仍相差 {patch:.2f} 个色阶"
              "（先取每图方块的中位数，再取 84 张图的中位数）。相同全图 PSNR 可以来自不同的空间结构、偏色和饱和。",
              f"另外复核了三个种子实际送入优化器的图块。每个种子共有 3,840 个 64 × 64 图块，包含重叠与重复抽取。"
              f"按这些图块的总平方误差计算，强档频谱输入的实拍减合成 PSNR 差依次为 **{draw_gaps} dB**。"
              "这一统计衡量实际训练采样，与逐图等权的匹配检查口径不同。"
              f"CNN 的第四通道从观测自身估计。频谱处理后，强实拍和强合成的 Haar 噪声估计均值分别为 "
              f"{cal['haar_mad_8bit']['real_high_fft']['mean']:.2f} 和 {cal['haar_mad_8bit']['synthetic_high_fft']['mean']:.2f} 个色阶。"
              "此特征也会随退化形态变化。",
              f"强实拍与强合成中，相对干净参考新抵达 0 或 255 的通道比例分别为 "
              f"{pr['real_high_raw']['newly_at_endpoint']['mean']:.2%} 与 {pr['synthetic_high_raw']['newly_at_endpoint']['mean']:.2%}。"
              f"在 {len(ties)} 张训练图上，直接使用同一个舍入方向会跳过预定误差范围。"
              "在模型训练开始前，为恰好跨过半色阶的并列通道固定了伪随机顺序，只在其相邻的两个整数值间分配。"
              "第一次发现此问题的是 pair_02/0063，保留了当时的训练锁与最终逐图记录。[逐图强度和量化记录](matching.json) · "
              "[校准初版锁](training_lock.json) · [最终训练锁](training_lock_v2.json)",
              "## 训练、选模和新测试集",
              "每组均从同一 B_511 权重开始，网络含 57,539 个参数。三个配对种子为 511、733、947，每次 480 步、每批 8 个 "
              "64 × 64 图块。优化器采用 AdamW、均方误差损失和相同的余弦学习率。共 8 种配方、24 份权重，"
              "其中 12 份锚点权重经过哈希核对，12 份新增权重重新训练。另将强实拍频谱组的种子 511 完整重跑 480 步，"
              f"与历史权重的最大参数绝对差为 {replay['max_parameter_difference']:.3g}，六个损失记录点的最大差为 "
              f"{replay['max_trace_mse_difference']:.3g}。[锚点复跑记录](weights/anchor_replay.json)",
              f"沿用原 28 个验证场景，按三个种子的平均 RGB PSNR 排名，采用末步权重。选中 **{label(winner)}**，"
              f"验证均值为 {choice['validation_psnr'][winner]:.3f} dB，部署种子事先定为 511。官方 500 个测试编号中排除既往 "
              f"{report['sampling']['excluded']} 个编号（含来源抽查），从余下 {report['sampling']['eligible']} 个中按固定哈希顺序抽取 "
              f"36 对。重复或几何异常筛查共排除 {len(report['sampling']['rejected'])} 对。参考图和受扰图的文件哈希、整图与中心裁块的参考感知哈希均参与核对。"
              "每个方法使用同一 1,024 × 1,024 原生中心裁块和同一 sRGB 评分流程。[新样本清单](../../data/moire_strength/test_manifest.json) · "
              "[验证排名](selection.json) · [UHDM 作者项目页](https://xinyu-andy.github.io/uhdm-page/)",
              "## 同图配对结果",
              "| 方法 | 验证 PSNR | 新实拍 PSNR | 新实拍 SSIM | 整图平均色差 | 减去平均色差后的局部误差 |\n|---|---:|---:|---:|---:|---:|"]
    for arm in ("input","B_511",*ARMS):
        m=test["means"][arm]
        v=f"{choice['validation_psnr'][arm]:.3f}" if arm in ARMS else "—"
        parts[-1]+=f"\n| {label(arm)} | {v} | {m['psnr']:.3f} | {m['ssim']:.4f} | {m['mean_color_rmse']:.2f} | {m['spatial_rmse']:.2f} |"
    parts+=["色差两列以 0 至 255 色阶计，数值较小表示更接近配对参考。每张图的通道平均偏差均方加上中心化残差均方，等于其 RGB 均方误差。"
            "上表先对每张图开方，再在场景与种子间取均值。",
            "下面的区间按场景有放回抽样 10,000 次，随机种子 511。先在同图内平均三个训练种子的差值，每个场景等权。"
            "预定主比较是第一行。其余区间供探索，未作多重比较校正。",
            "| 比较 | 新实拍 PSNR 配对差值 | 种子 511 / 733 / 947（dB） |\n|---|---|---|"]
    names=(("high_source_fft","强度匹配 · 强实拍 − 强合成（频谱）"),("unmatched_fft","原配方 · 强实拍 − 弱合成（频谱）"),
           ("synthetic_strength_fft","固定合成来源 · 强 − 弱（频谱）"),("low_source_fft","强度匹配 · 弱实拍残差 − 弱合成（频谱）"),
           ("real_strength_fft","固定实拍残差来源 · 强 − 弱（频谱）"),("interaction_fft","强档来源差减弱档来源差（频谱）"),
           ("high_source_raw","强度匹配 · 强实拍 − 强合成（原图）"),("low_source_raw","强度匹配 · 弱实拍残差 − 弱合成（原图）"))
    for key,title in names:
        row=effect[key]
        seeds=" / ".join(f"{row['seed_means'][str(s)]:+.3f}" for s in SEEDS)
        parts[-1]+=f"\n| {title} | {interval(row)} | {seeds} |"
    parts+=["![逐图差值和两档训练强度](paired_effects.png)",
            f"主比较的中位差值为 {primary['median']:+.3f} dB，最低 {primary['minimum']:+.3f} dB，最高 {primary['maximum']:+.3f} dB。"
            f"展示按差值排序的第 18 名 {report['examples']['median']} 和最低差值 {report['examples']['worst']}，示意图均使用种子 511。"
            "[中位样本原尺寸结果](examples/median/) · [最低差值样本原尺寸结果](examples/worst/)",
            "![两例原尺寸拍屏恢复](paired_cases.png)",
            "## 小字和颜色的代价",
            "以下 24 张 Enrico 界面有已知干净参考，沿用上轮已见样本观察副作用。每张图分别输入其合成受扰版本和干净版本，"
            f"其中 {report['controls']['clean_ui']['edge_scenes']} 张含到达阈值的参考边缘。以下均为种子 511。",
            "| 方法 | 受扰界面 PSNR | 干净界面边缘 MAE | 干净界面明显改变像素比例 |\n|---|---:|---:|---:|"]
    for arm in ("input","bounded_ui",*diagnostic_arms(choice)):
        ui,clean=(report["controls"][k]["means"][arm] for k in ("ui","clean_ui"))
        parts[-1]+=f"\n| {label(arm)} | {ui['psnr']:.3f} | {clean['edge_mae']:.2f} | {clean['fraction_ge5']:.1%} |"
    parts+=["边缘 MAE 为干净参考亮度梯度至少 12 的像素上的 RGB 平均绝对误差。明显改变指任一通道相差至少 5 个色阶。"
            "两张课堂照片沿用早期登记的区域与上下文。背景指标是平坦区去线性趋势后的色度起伏，笔画梯度比是原输入文字边缘上输出梯度和与输入梯度和的比值。",
            "| 照片 | 方法 | 背景彩纹起伏 | 笔画梯度比 | RGB 平均变化 |\n|---|---|---:|---:|---|"]
    for key,rec in report["captures"]["rows"].items():
        for arm,m in rec["measurements"].items():
            shift=" / ".join(f"{x:+.1f}" for x in m["mean_rgb_shift"])
            parts[-1]+=f"\n| {'SQL' if key=='sql' else '文件列表'} | {label(arm)} | {m['flat_opponent_rms']:.2f} | {m['input_edge_gradient_ratio']:.1%} | {shift} |"
    capture=report["captures"]["rows"]
    guard=report["controls"]["clean_ui"]["means"]
    text_finding=(f"弱实拍残差微调在 SQL 和文件列表上分别保留了输入边缘强度的 "
                  f"{capture['sql']['measurements']['real_low_fft']['input_edge_gradient_ratio']:.1%} 和 "
                  f"{capture['explorer']['measurements']['real_low_fft']['input_edge_gradient_ratio']:.1%}，"
                  f"对应背景色度起伏为 {capture['sql']['measurements']['real_low_fft']['flat_opponent_rms']:.2f} 和 "
                  f"{capture['explorer']['measurements']['real_low_fft']['flat_opponent_rms']:.2f}。超过 100% 表示测得的边缘对比度被增强。"
                  f"这组在 24 张干净界面上平均明显改动 {guard['real_low_fft']['fraction_ge5']:.1%} 的像素，"
                  f"原界面分支为 {guard['bounded_ui']['fraction_ge5']:.1%}。以保留干净笔画和颜色为目标时，优先使用原界面分支。")
    parts+=["![同一位置的课堂文字裁块](capture_details.png)",text_finding,
            "## 使用与解释边界",
            f"按验证集锁定的交付模型在新实拍上达到 **{deployed['psnr']:.3f} dB / SSIM {deployed['ssim']:.4f}**，"
            f"相对输入 {deployed['psnr']-base['psnr']:+.3f} dB，相对微调前 CNN {deployed['psnr']-test['means']['B_511']['psnr']:+.3f} dB。"
            f"其整图平均色差为 {deployed['mean_color_rmse']:.2f}，输入为 {base['mean_color_rmse']:.2f}。"
            "单张无参考照片应结合小字和颜色局部核查。两张课堂照片的梯度衡量笔画对比度，文字识别率还需单独测试。"
            f"[本轮验证选中的权重](../../{choice['weights_path']})",
            "这项对照固定了每张训练裁块在 RGB 下的总误差能量。局部条纹频率、清晰度、颜色偏差、饱和区域与相机配准仍可不同。"
            "弱实拍残差由同场景的真实配对插值得到。结果适用于本组训练底图、公开纹理、固定初始化和一个实拍库的中心裁块。"
            "区间反映新测试场景的差异，跨镜头、跨设备与整幅照片的表现仍需要单独验证。",
            "在项目根目录运行下列命令可复现实验。已有权重和逐图评分均按锁定清单复用。",
            "```powershell\n$env:MKL_THREADING_LAYER='SEQUENTIAL'\npython prepare_moire_strength.py\npython evaluate_moire_strength.py register\npython fit_moire_strength.py\npython evaluate_moire_strength.py assess\npython report_moire_strength.py\n```",
            "对单张照片使用本轮验证选出的模型，可将下面的输入换成相机 JPEG 或不透明 PNG。",
            "```powershell\npython evaluate_moire_strength.py restore --input results/moire_strength/examples/median/input.png --output restored_strength.png\n```",
            "[上一轮训练来源消融](../moire_training_ablation/README.md) · [完整匹配统计与权重记录](summary.json)"]
    if choice["weights_sha256"]==read(OLD_OUT/"selection.json")["selected_weight_sha256"]:
        parts.insert(parts.index("## 使用与解释边界"),
                     "还可以查看这份验证优胜权重对两张课堂照片的原分辨率输出。上表使用预先登记的局部上下文。"
                     "[SQL 整幅输出](../moire_training_ablation/captures/sql/selected_full.png) · "
                     "[文件列表整幅输出](../moire_training_ablation/captures/explorer/selected_full.png)")
    (OUT/"README.md").write_text("\n\n".join(parts)+"\n",encoding="utf-8")
    return lead,gap_text,text_finding


def web_page(report,lead,gap_text,text_finding):
    from html import escape
    choice=report["selection"]["selected"]
    primary=report["test"]["effects"]["high_source_fft"]
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同强度拍屏莫尔纹消融</title><style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1100px;padding:clamp(16px,3vw,42px);font:17px/1.75 "Microsoft YaHei",sans-serif;background:#fbfbf8;color:#193440}
nav,.options{display:flex;gap:1rem;flex-wrap:wrap;align-items:center}a{color:#066c60}h1{font-size:clamp(30px,4vw,46px);line-height:1.24}h2{font-size:26px;margin-top:2em}
img{max-width:100%;height:auto}figure{margin:1em 0}p{max-width:950px}figcaption{color:#405863;font-size:15px}
.compare{position:relative;width:min(100%,700px);aspect-ratio:1;--split:50%}.compare img{position:absolute;inset:0;width:100%}.compare .over{clip-path:inset(0 calc(100% - var(--split)) 0 0)}
.compare:after{position:absolute;content:"";top:0;bottom:0;left:var(--split);border-left:2px solid white;box-shadow:0 0 2px #333}
select{font:inherit;padding:.25em .4em}input[type=range]{width:min(100%,700px);accent-color:#066c60}.table{overflow:auto}
table{border-collapse:collapse;min-width:500px;font-variant-numeric:tabular-nums}td,th{padding:.3em .7em;text-align:right;border-bottom:1px solid #cddad8}th:first-child{text-align:left}
</style><main><nav><a href="../final/index.html">课程主页</a><a href="../moire_training_ablation/index.html">上轮消融</a><a href="README.md">完整实验报告</a><a href="summary.json">统计明细</a></nav>
<h1>相同训练误差下，实拍来源有多少优势</h1>''']
    html.extend("<p>"+escape(body.replace("**",""))+"</p>" for body in (lead,gap_text))
    def figure(title,file,caption):
        html.append(f'<h2>{title}</h2><figure><a href="{file}"><img loading="lazy" src="{file}" alt="{caption}"></a><figcaption>{caption}</figcaption></figure>')
    worst=max(r["absolute_psnr_difference"]["max"] for r in report["calibration"]["matches"].values())
    figure("训练误差怎样匹配","training_pairs.png",
           f"同一张训练底图的四种观测。强度按完整的 1,024 × 1,024 裁块计算。336 项检查的最大 PSNR 差为 {worst:.4f} dB。")
    figure("36 个新场景的配对结果","paired_effects.png","三个配对训练种子先在每张图内取均值，再按场景计算区间。")
    html.append(f"<p>同样使用强退化训练时，这 36 张图的实拍来源差值中位数为 {primary['median']:+.3f} dB，"
                f"范围 {primary['minimum']:+.3f} 至 {primary['maximum']:+.3f} dB。</p>")
    figure("按预定名次展示原尺寸细节","paired_cases.png","主差值排名第 18 和最低的两个场景，四列均来自原生像素。")
    methods=list(dict.fromkeys(("real_high_fft","synthetic_high_fft",choice,"reference")))
    names={"real_high_fft":"强实拍微调","synthetic_high_fft":"强合成微调","reference":"配对参考"}
    options="".join(f'<option value="{arm}">{names.get(arm, label(arm) if arm!="reference" else "配对参考")}</option>' for arm in methods)
    html.append(f'''<div class="options"><label>实拍样本 <select id="scene"><option value="median">下中位 {report["examples"]["median"]}</option>
<option value="worst">最低差值 {report["examples"]["worst"]}</option></select></label>
<label>左侧图像 <select id="method">{options}</select></label></div><p>右侧为拍摄输入，移动滑块比较同一位置。</p>
<div class="compare" id="frame"><img id="before" src="examples/median/input.png" alt="拍摄原图">
<img class="over" id="after" src="examples/median/real_high_fft.png" alt="选中的比较图像"></div>
<input type="range" id="slider" min="0" max="100" value="50" aria-label="调整处理前后分界"><p><a id="full" href="examples/median/real_high_fft.png">打开左侧完整裁块</a></p>
<script>
const el=id=>document.getElementById(id),frame=el("frame"),slider=el("slider");
slider.addEventListener("input",()=>frame.style.setProperty("--split",slider.value+"%"));
function choose(){{const folder="examples/"+el("scene").value+"/";el("before").src=folder+"input.png";
const src=folder+el("method").value+".png";el("after").src=src;el("full").href=src;}}
el("scene").addEventListener("change",choose);el("method").addEventListener("change",choose);
</script>''')
    figure("课堂照片中的小字","capture_details.png","同一位置的输入、保字分支和四种微调。百分比衡量文字边缘强度，两张照片均无配对参考。")
    html.append("<p>"+escape(text_finding)+"</p>")
    html.append("<h2>有干净参考的界面</h2><p>以下复用 24 张既往界面。受扰图用合成纹理生成，干净图直接走相同入口。"
                "明显改动为任一通道相差至少 5 个色阶。边缘误差按 0 至 255 色阶计。</p>"
                "<div class='table'><table><thead><tr><th>种子 511</th><th>受扰界面 PSNR</th><th>干净边缘误差</th><th>明显改动比例</th></tr></thead><tbody>")
    for arm in ("input","bounded_ui",*diagnostic_arms(report["selection"])):
        ui=report["controls"]["ui"]["means"][arm]
        clean=report["controls"]["clean_ui"]["means"][arm]
        html.append(f"<tr><th>{label(arm)}</th><td>{ui['psnr']:.3f}</td><td>{clean['edge_mae']:.2f}</td><td>{clean['fraction_ge5']:.1%}</td></tr>")
    html.append("</tbody></table></div><p>强合成训练借用了实拍训练对的误差水平。每图 RGB 总误差已经匹配，局部误差分布、相机色调与空间纹理仍有差异。"
                "对其他拍摄设备的泛化需要独立验证。</p></main></html>")
    (OUT/"index.html").write_text("\n".join(html),encoding="utf-8")


def main():
    choice=read(OUT/"selection.json")
    if choice["stamp"]!=source_lock():
        raise ValueError("Selection and reported weights differ")
    stamp=case_stamp(choice)
    manifest=fresh_test()
    order=read(DATA/"candidate_order.json")
    records=manifest["pairs"]
    if set(records)&set(order["excluded_ids"]) or set(records)-set(order["candidates"]):
        raise ValueError("A test scene was previously seen")
    prior=read(PREVIOUS/"uhdm.json")["splits"]
    older=read(ROOT/"data/paired_moire/uhdm/manifest.json")["pairs"]
    first=read(ROOT/"data/uhdm_screen_test/sources.json")["files"]
    seen={r["sha256"] for r in first.values()}
    for previous in (older,*prior.values()):
        seen.update(pair[role]["sha256"] for pair in previous.values() for role in ("gt","moire"))
    total_bytes=0
    for pair in records.values():
        for role in ("gt","moire"):
            entry=pair[role]
            path=ROOT/entry["path"]
            if entry["sha256"] in seen or path.stat().st_size!=entry["size"] or digest(path)!=entry["sha256"]:
                raise ValueError("Reused or modified fresh test raster")
            total_bytes+=entry["size"]
            seen.add(entry["sha256"])
    rows,test=collect(choice,stamp)
    cal=calibration_summary()
    capture=read(OUT/"captures"/"summary.json")
    if capture["stamp"]!=stamp:
        raise ValueError("Photo measurements do not belong to this experiment")
    training_figure(cal)
    effect_figure(test)
    picked=real_figures(choice,records,rows,test)
    photos(capture)
    report=dict(evaluation_sha256=stamp,report_sha256=digest(Path(__file__)),selection=choice,
                sampling=dict(excluded=len(order["excluded_ids"]),eligible=len(order["candidates"]),
                              checked_original_bytes=total_bytes,rejected=manifest["rejected"]),
                replay=read(WEIGHTS/"anchor_replay.json"),calibration=cal,optimizer_patches=sampled_patch_strength(),
                test=test,controls=controls(choice,stamp),
                captures=capture,examples=picked)
    write_json(OUT/"summary.json",report)
    lead,gap,text_finding=markdown(report)
    web_page(report,lead,gap,text_finding)
    print("Primary",interval(test["effects"]["high_source_fft"]),flush=True)
    print("Report",OUT/"index.html",flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with torch.inference_mode(),threadpool_limits(limits=1,user_api="blas"):
        main()
