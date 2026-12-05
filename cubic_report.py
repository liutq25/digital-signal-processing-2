"""Build the audited cubic-phase experiment report, figures and offline presentation."""
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from audit_cubic import main as audit
from cubic_analysis import analyze, records
from cubic_study import OUT, TEXTURES, digest


LABELS = {"CF":"三阶恒幅","CV":"三阶变幅","QF":"二阶恒幅","QV":"二阶变幅","none":"无添加条纹",
          "brick":"砖墙纹理","intentional_grating":"有意保留的彩色弯纹"}
TEXTURE_NAMES = {"brick":"砖墙","grass":"草地","gravel":"砾石","text":"文字细节","page":"印刷页面",
                 "architecture":"建筑","masonry":"石墙建筑","house":"房屋","intentional_grating":"有意保留的彩色弯纹"}


def estimate(effect):
    a,b = effect["ci95"]
    return f'{effect["mean"]:+.2f} [{a:+.2f}, {b:+.2f}]'


def panel(examples, keys, filename, title, bypass=None):
    fig,axes = plt.subplots(2,5,figsize=(13.6,5.3),layout="constrained")
    columns = [("input.jpg","JPEG 输入","input"),("B.png","纯 CNN","B_511"),("old.png","二阶 DSP + CNN","old_511"),
               ("new.png","自动选阶 DSP + CNN","new_511"),("reference.png","参考图",None)]
    if bypass:
        columns = [columns[0],columns[2],columns[3],("restored.png","跳过周期扣除","bypass"),columns[4]]
    for i,key in enumerate(keys):
        for j,(file,label,method) in enumerate(columns):
            ax=axes[i,j]
            path = OUT/"cli"/(key+"_no-periodic")/file if method=="bypass" else OUT/"examples"/key/file
            with Image.open(path) as im:
                ax.imshow(im)
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i==0:
                ax.set_title(label)
            if j==0:
                ax.set_ylabel(LABELS[key],fontsize=10)
            if method:
                psnr = bypass[key] if method=="bypass" else examples[key]["scores"][method]["psnr"]
                ax.set_xlabel(f'{psnr:.2f} dB')
    fig.suptitle(title,fontsize=14)
    fig.savefig(OUT/filename,dpi=155)
    plt.close(fig)


def frequency_plot(row):
    target = row["truth"][0]
    axis = np.linspace(-.5,.5,201)
    def freq(p,direction):
        if direction=="x":
            return p["kx"]+2*p["qxx"]*axis+3*p.get("cxxx",0)*axis**2
        return p["ky"]+2*p["qyy"]*axis+3*p.get("cyyy",0)*axis**2
    fig,axes = plt.subplots(1,2,figsize=(10.8,3.9),layout="constrained")
    for ax,direction,name in zip(axes,("x","y"),("横向","纵向")):
        ax.plot(axis,freq(target,direction),color="#222c34",lw=3,label="合成真值")
        for label,title,color,style in (("old","二阶估计","#b26239",":"),("new","自动选阶","#16735f","--")):
            matches = [m for m in row[f"{label}_match"]["errors"] if m["truth_index"]==0]
            if matches:
                p = row[f"{label}_peaks"][matches[0]["peak_index"]]
                sign = 1 if p["kx"]*target["kx"]+p["ky"]*target["ky"]>=0 else -1
                ax.plot(axis,sign*freq(p,direction),color=color,ls=style,lw=2,label=title)
            else:
                ax.plot([],[],color=color,ls=style,label=title+"（无匹配）")
        ax.set(xlabel=f"沿中心线的{name}位置（归一坐标）",ylabel="瞬时频率（周期／图）",title=name+"频率")
        ax.grid(alpha=.17)
        ax.legend(fontsize=9)
    fig.suptitle("第一幅测试图的第一个合成分量　从观测拟合空间频率的变化",fontsize=13)
    fig.savefig(OUT/"frequency_fit.png",dpi=155)
    plt.close(fig)


def make_report(s,verification,packets,texture_rows):
    g = s["groups"]
    primary = g["cubic"]
    guards = s["decision"]
    d = primary["difference"]
    m = primary["means"]
    dt = primary["detection"]
    ctrls = [c for c in s["controls"] if c["name"] in TEXTURES]
    texture_losses = [c for c in ctrls if c["new_removed_8bit"]>1]
    ambiguous = next(c for c in s["controls"] if c["name"]=="intentional_grating" and c["sigma"]==25)
    fixed = packets[0]["rows"]
    examples = dict(fixed,**{r["name"]:r for r in texture_rows if r["sigma"]==25})
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","Noto Sans CJK SC","PingFang SC","DejaVu Sans"],
                         "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
    panel(examples,("CF","CV"),"recovery.png","场景 00 的合成 JPEG 恢复　同一张照片与同一份噪声，展示种子 511")
    bypass = {r["name"]:r["bypass"] for r in verification["bypass_diagnostics"] if r["sigma"]==25}
    panel(examples,("brick","intentional_grating"),"textures.png","无添加条纹对照　第二行的彩色弯纹属于参考图",bypass)
    frequency_plot(fixed["CF"])
    lines = ["# 从含噪 JPEG 估计三阶条纹相位","",
             f'在新选的 30 张照片上完成 300 个配对观测，另做 16 个无添加条纹的纹理对照与 2 个图案歧义诊断。'
             f'在 120 个三阶观测中，新前端和原二阶前端使用相同的 CNN，平均 PSNR 分别为 **{m["new"]["psnr"]:.2f} 和 {m["old"]["psnr"]:.2f} dB**。'
             f'主比较为 **{estimate(d["old"])} dB**（均值及按场景配对的 95% 区间）。', "",
             f'纯 CNN 的均值为 {m["B"]["psnr"]:.2f} dB，新方法相对它的增益为 {estimate(d["B"])} dB。'
             f'在同批输入上对比两个命令行模式，演示种子 511 相对项目既有 JPEG 默认模式的增益为 {estimate(d["released_cli"])} dB。'
             '默认入口使用此前验证选出的另一套网络，只有第一项同权重比较能单独衡量 DSP 改动的收益。', "",
             "| 观测 | 个数 | 纯 CNN | 二阶 + CNN | 自动选阶 + CNN | 对二阶的配对增益与区间（dB） | 新方法 SSIM | 采用三阶 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("CF","CV","QF","QV","none"):
        a=g[key]; v=a["means"]
        lines.append(f'| {LABELS[key]} | {a["observations"]} | {v["B"]["psnr"]:.2f} | {v["old"]["psnr"]:.2f} | {v["new"]["psnr"]:.2f} | {estimate(a["difference"]["old"])} | {v["new"]["ssim"]:.3f} | {a["selected_cubic"]} |')
    per_seed="、".join(f'{v:+.2f}' for v in d["old"]["by_seed"])
    lines += ["",f'在三个冻结微调种子上的主增益分别为 {per_seed} dB。{d["old"]["wins"]}/30 个场景的平均改善超过 0.10 dB。'
              f'三阶组二阶与新方法的 SSIM 分别为 {m["old"]["ssim"]:.3f} 和 {m["new"]["ssim"]:.3f}。', "",
              "![固定场景的盲恢复](recovery.png)","", "## 实现与检测证据","",
              "1. 从收到的 RGB 图得到旧二阶拟合，同时用高斯高通抑制缓慢背景。对 Hann 加窗的残差做二维 FFT，以局部峰值和幅值阈值提出候选。中心频率、曲率、三次系数均从观测中求解。",
              "2. 每个分量拟合线性载频、三个二次项以及 y³、x³、y²x、yx² 四个三次项。每尝试一组相位参数，就用加权最小二乘解出各颜色通道的正弦和余弦系数，再以解析梯度更新相位。先更重视中心区域，再扩大权重到边缘。多个分量一起重估，最多容纳四个。该优化采用可分离非线性最小二乘的变量投影思路。[Golub 与 Pereyra 的原始论文](https://epubs.siam.org/doi/10.1137/0710036)",
              "3. 从用于非线性拟合的像素以外抽样，对比旧、新扣除量在高通观测上的预测误差。新拟合须改善总误差及至少三个象限，每个分量还须有足够幅值和跨区域一致性，并有可辨别的色度变化。频谱候选使用整幅图，像素检查是图内选模。通过后减去所选条纹，再将 RGB 和 Haar 噪声估计送入冻结的 D 网络。",
              "",f'中心频率匹配允许共轭符号翻转，容差为 0.5 周期／图。原二阶前端在三阶观测上匹配 '
              f'{dt["old_match"]["matched"]}/{dt["old_match"]["expected"]} 个分量，新方法匹配 '
              f'{dt["new_match"]["matched"]}/{dt["new_match"]["expected"]} 个，总共报告 {dt["new_match"]["detected"]} 个分量。']
    if primary["cubic_errors"]["matches"]:
        lines[-1]+=f'在中心匹配成功的分量中，四个三次系数的平均绝对误差为 {primary["cubic_errors"]["mae"]:.2f}（归一化坐标下的相位系数）。'
    lines += ["","![固定分量的瞬时频率](frequency_fit.png)","",
              "图中取预定场景 00、抽样 0、恒幅三阶的第一个分量。中心行的横向瞬时频率为 kₓ + 2qₓₓx + 3cₓₓₓx²。只有符合相同中心频率匹配规则的估计才绘制曲线。", "",
              "## 天然纹理与可辨识边界","",
              f'在 60 个无添加条纹的昆虫照片观测中，{g["none"]["observations_with_removal"]} 个观测的 DSP 扣除量超过 1 个灰度级 RMS。另取 8 张具有纹理或规则结构的图，'
              f'在噪声标准差 0 和 25 两档分别经过 JPEG 编码。16 个观测中有 {len(texture_losses)} 个超过同一预设界限。', "",
              "| 纹理或图案 | 噪声标准差 | 原二阶扣除 RMS | 新方法扣除 RMS | 新方法所选前端 |",
              "|---|---:|---:|---:|---|"]
    for c in s["controls"]:
        lines.append(f'| {TEXTURE_NAMES[c["name"]]} | {c["sigma"]} | {c["old_removed_8bit"]:.2f} | {c["new_removed_8bit"]:.2f} | '+("三阶" if c["selected"]=="cubic" else "二阶")+" |")
    lines += ["", f'扣除 RMS 使用 0 至 255 单位，直接测量输入与 DSP 输出之间的变化。“二阶”也包括原前端未检出分量、原样送入 CNN 的情况。'
              f'人为构造的弯曲彩纹完全属于目标内容，噪声为 25 时新前端扣除了 {ambiguous["new_removed_8bit"]:.2f} 个灰度级 RMS。'
              "单张图中，全局一致的真实图案和加性干扰可能具有相同的数学表达。已知要保留此类图案时，可在命令中加入 --no-periodic，旁路周期扣除。[该对照的旁路结果](cli/intentional_grating_no-periodic/restored.png) · [旁路推理记录](cli/brick_no-periodic/inference.json)", "",
              "![纹理负对照](textures.png)","",
              "对全部超限案例补做操作对照，使用演示种子 511 的同一套 CNN，旁路周期扣除后重新评分。这是看到负对照结果后的复核，单列于冻结主比较之外。", "",
              "| 应当保留的内容 | 噪声标准差 | 自动选阶 PSNR | 跳过周期扣除 PSNR |",
              "|---|---:|---:|---:|"]
    for r in verification["bypass_diagnostics"]:
        lines.append(f'| {TEXTURE_NAMES[r["name"]]} | {r["sigma"]} | {r["automatic"]:.2f} | {r["bypass"]:.2f} |')
    lines += ["","砖墙与印刷页面的四个超限案例都沿用了旧二阶扣除量。人工旁路仍会运行 CNN，因此图案的最终保真度也取决于网络。印刷页面源 PNG 的 ICC 元数据会触发 libpng 提示，已核对 OpenCV 与 Pillow 解码的 RGB 像素逐项相同。",
              "", "## 实验判据与范围","",
              "| 事先登记的判据 | 结果 |","|---|---|"]
    rule_names={"primary":"三阶主增益均值至少 +0.50 dB 且区间下限大于 0","vs_raw":"相对纯 CNN 的三阶增益区间下限大于 0",
                "quadratic_noninferior":"二阶输入上，同权重增益区间下限大于 −0.20 dB",
                "no_stripe_noninferior":"无添加条纹时，同权重增益区间下限大于 −0.20 dB",
                "absolute_texture_guard":"16 个固定纹理观测的 DSP 扣除 RMS 均不超过 1 个灰度级"}
    for key,v in guards.items():
        lines.append(f'| {rule_names[key]} | '+("通过" if v else "未通过")+" |")
    lines += ["", "旧实验中已评分的图用于开发。新图与前两轮 60 张及已知早期图像做文件哈希、旋转与镜像缩略图去重，蚂蚁、蜜蜂各 15 张。"
              "参考 RGB 来自原始 JPEG 解码后缩至最长边 256，每图两次独立抽样。每次生成两至三个彩色分量，各分量的纯三次系数取随机符号，绝对值在 4 至 12，两个交叉系数在 −5 至 5 独立抽取。"
              "恒幅、变幅与二阶、三阶条件共用载波、噪声、初相，截断前的条纹总 RMS 匹配。高斯噪声固定 25/255，JPEG Q75、4:2:0。",
              "", "按同图、同抽样、同种子求差，先在场景内平均，再按两类照片各抽 15 张，配对重采样 10000 次。区间以冻结权重为条件。"
              "每个独立文件作为场景代理，拍摄者和会话未逐一核验。纹理组是固定案例检查。真实相机条纹仍缺少配对采集数据。",
              "",f'本机四线程 CPU 的三阶观测上，完整二阶前端耗时中位数 {primary["median_old_front_seconds"]:.3f} 秒，'
              f'同时比较两个候选模型后的前端为 {primary["median_new_front_seconds"]:.3f} 秒。计时涵盖 DSP，CNN 和编解码耗时另计。', "",
              "## 演示与复现", "", "项目根目录下可直接运行已测的 JPEG 模式，输出 restored.png 和推理记录 inference.json。","",
              "```powershell","python restore_image.py --noisy results/cubic/examples/CV/input.jpg --cubic-stripes --out results/cubic/demo","```","",
              f'核验已重新生成 {verification["regenerated_inputs"]} 个 JPEG，按原始记录重算主要差值和区间。常规命令行的恢复 PNG 与展示图逐字节一致。[实际命令行输出]({verification["cli_folder"]}/restored.png) · [核验记录](audit.json)', "",
              "以下命令使用相同的项目权重和原始图像。已锁定的运行会核对协议、权重和代码，逐批复用已完成的观测。","",
              "```powershell","python cubic_study.py develop","python cubic_study.py register","python cubic_study.py evaluate","python cubic_report.py","```","",
              "[冻结协议](protocol.json) · [完整统计](summary.json) · [逐观测记录](cases) · [来源缩略图](source_contact.jpg) · [上轮相位与变幅消融](../stripe_ablation/README.md)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三阶变频条纹的盲恢复</title><style>*{{box-sizing:border-box}}body{{margin:0;background:#101b28;color:#edf4f7;font:17px/1.65 "Microsoft YaHei",sans-serif}}main{{max-width:1220px;margin:auto;padding:36px clamp(16px,4vw,54px)}}h1{{font-size:clamp(29px,4.4vw,54px);margin:.15em 0}}h2{{margin:1.5em 0 .3em}}p{{max-width:900px;color:#c2d1d9}}strong,a{{color:#80ddc8}}img{{width:100%;height:auto;display:block;background:white}}figure{{margin:15px 0}}a:focus-visible{{outline:3px solid white}}footer{{margin-top:30px}}</style></head>
<body><main><h1>三阶变频条纹的盲恢复</h1><p>在 30 张新照片的 120 个三阶观测上，冻结同一套 CNN，自动选阶相对二阶前端的平均增益为 <strong>{d["old"]["mean"]:+.2f} dB</strong>，95% 场景区间为 {d["old"]["ci95"][0]:+.2f} 至 {d["old"]["ci95"][1]:+.2f} dB。全部观测均使用合成干扰。</p>
<h2>同一张图上的恢复</h2><figure><img src="recovery.png" alt="固定场景上，输入、纯 CNN、二阶、自动选阶与参考图的对照"></figure>
<h2>频率如何随位置改变</h2><p>固定测试实例的第一个分量。横轴沿图像中心行或中心列，虚线为只从观测中估得的瞬时频率。</p><figure><img src="frequency_fit.png" alt="沿两个中心方向比较真实与估计瞬时频率"></figure>
<h2>条纹也可能是图案本身</h2><p>8 张纹理或结构图各测两档噪声，{len(texture_losses)}/16 个观测的 DSP 扣除 RMS 超过 1 个灰度级。下排彩色弯纹属于目标内容，演示的是单幅图像的可辨识边界。</p><figure><img src="textures.png" alt="砖墙与应当保留的彩色弯纹对照"></figure>
<footer><a href="README.md">实验报告与复现命令</a> · <a href="summary.json">逐组统计</a> · <a href="audit.json">复验记录</a> · <a href="../final/index.html">课程总图库</a></footer></main></body></html>'''
    (OUT/"index.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    torch.set_num_threads(4)
    analyze()
    audit()
    _,packets,textures = records()
    verification = json.loads((OUT/"audit.json").read_text(encoding="utf-8"))
    if not verification["passed"] or verification["summary_sha256"]!=digest(OUT/"summary.json"):
        raise ValueError("The audit covers a different result")
    make_report(json.loads((OUT/"summary.json").read_text(encoding="utf-8")),verification,packets,textures)
