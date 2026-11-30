"""Create course-ready tables and images from the locked evaluation."""
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from factorial_stats import read_all
from factorial_train import OUT, ARMS, SEEDS
from jpeg_decode import read_observation
from joint_spectral import estimate_interference_joint


LABELS={"A":"纯 CNN，无损训练","B":"纯 CNN，JPEG 训练","C":"联合 DSP + CNN，无损训练",
        "D":"联合 DSP + CNN，JPEG 训练","E":"整数频点抑制 + CNN，JPEG 训练",
        "input":"含噪输入","joint_only":"仅联合 DSP","bins_only":"仅整数频点抑制"}


def spectral_figure(scene, expected_detections):
    folder = OUT/f"samples/{scene:02}/fixed"
    pixels = read_observation(folder/"input.jpg")
    filtered, peaks = estimate_interference_joint(pixels)
    if len(peaks) != expected_detections:
        raise ValueError("Report front end differs from the scored observation")
    removed = pixels - filtered
    height, width = pixels.shape[:2]
    window = np.hanning(height)[:, None] * np.hanning(width)[None, :]
    def magnitude(rgb):
        centered = rgb - (rgb*window[:, :, None]).sum(axis=(0, 1))/window.sum()
        coeff = np.fft.fft2(centered*window[:, :, None], axes=(0, 1))
        return np.fft.fftshift(np.abs(coeff).mean(axis=2))
    before, after = magnitude(pixels), magnitude(filtered)
    ref = max(before.max(), np.finfo(float).tiny)
    extent = [-int(width//2)-.5, int((width-1)//2)+.5,
              -int(height//2)-.5, int((height-1)//2)+.5]
    fig, ax = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    with Image.open(folder/"D_511.png") as restored:
        for axis, name, rgb in zip(ax[0], ("JPEG 输入", "联合谱估计后", "CNN 输出"), (pixels, filtered.clip(0, 1), restored)):
            axis.imshow(rgb)
            axis.set_title(name)
            axis.axis("off")
    for axis, name, spectrum in zip(ax[1, :2], ("输入频谱", "DSP 后频谱"), (before, after)):
        level = 20*np.log10(np.maximum(spectrum/ref, 1e-9))
        plot = axis.imshow(level, extent=extent, origin="lower", vmin=-55, vmax=0, cmap="magma")
        for peak in peaks:
            axis.scatter([peak["kx"], -peak["kx"]], [peak["ky"], -peak["ky"]],
                         marker="o", s=95, facecolors="none", linewidths=.9, edgecolors="cyan")
        axis.set(xlim=(-48, 48), ylim=(-48, 48), title=name, xlabel="水平频率（周期／图）")
    ax[1, 0].set_ylabel("垂直频率（周期／图）")
    fig.colorbar(plot, ax=ax[1, :2], location="bottom", shrink=.66, pad=.03,
                 label="相对输入频谱最大幅值（dB）")
    ax[1, 2].imshow((.5+removed).clip(0, 1))
    ax[1, 2].set_title("从输入中减去的条纹")
    ax[1, 2].set_xlabel("灰色对应零，RGB 三通道同尺度")
    ax[1, 2].set_xticks([])
    ax[1, 2].set_yticks([])
    fig.suptitle(f"中位场景 {scene:02} 的恢复过程　青圈标出算法估计的共轭中心频率", fontsize=14)
    fig.savefig(OUT/"spectral_process.png", dpi=155)
    plt.close(fig)


def main():
    rows=read_all()
    data=json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    p=data["primary"]; c=data["control"]; t=data["stress"]; picks=data["display"]
    primary=p["contrasts"]["D-B"]; guard=c["contrasts"]["D-B"]
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","Noto Sans CJK SC","PingFang SC","DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    x=np.arange(30)
    for shift,g,label,color in [(-.1,primary,"含条纹","#126853"),(.1,guard,"无添加条纹","#bb6429")]:
        axs[0].scatter(x+shift,g["by_scene"],s=18,c=color,label=label)
        axs[0].axhline(g["mean"],ls=":",c=color)
    axs[0].axhline(0,lw=.8,c="#555555")
    axs[0].set(xlabel="预先固定的图像编号",ylabel="D 相对 B 的 PSNR 增益（dB）",title="30 张图的配对结果")
    lo, hi = axs[0].get_ylim()
    axs[0].set_ylim(lo, hi + .12*(hi-lo))
    axs[0].legend(ncol=2, loc="upper left", fontsize=8)
    for i,(grp,label) in enumerate([(p,"常规条纹"),(c,"无添加条纹"),(t,"变幅三阶条纹")]):
        idx=np.arange(5)+(i-1)*.24
        axs[1].bar(idx,[grp["means"][a]["psnr"] for a in ARMS],width=.23,label=label,
                   color=["#276954","#9ba8b0","#ce845a"][i])
    axs[1].set(xticks=np.arange(5),xticklabels=["A 纯 CNN\n无损训练","B 纯 CNN\nJPEG 训练",
               "C 联合 DSP\n无损训练","D 联合 DSP\nJPEG 训练","E 整数频点\nJPEG 训练"],
               ylabel="平均 PSNR（dB）",title="等预算的五组方法", ylim=(0,30))
    axs[1].tick_params(axis="x",labelsize=8)
    axs[1].legend(fontsize=8, ncol=3, loc="upper center")
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"paired_summary.png",dpi=160);plt.close(fig)

    fig,axs=plt.subplots(4,4,figsize=(10.5,9.4),layout="constrained")
    for idx,(field,name) in enumerate([("median_lower","中位场景"),("best","最高增益场景"),("worst","最低增益场景"),("worst_control","无条纹最大回退")]):
        if field=="worst_control":
            key=picks[field]; scene=key["scene"]; folder=OUT/f"samples/{scene:02}/control_draw{key['draw']}"
        else:
            scene=picks[field];folder=OUT/f"samples/{scene:02}/fixed"
        key=json.loads((folder/"case.json").read_text(encoding="utf-8"))
        row=next(r for r in rows if all(r[k]==v for k,v in key.items()))
        for j,(file,title,method) in enumerate([("input.jpg","输入","input"),("B_511.png","B 纯 CNN","B_511"),
                                               ("D_511.png","D 联合 DSP + CNN","D_511"),("reference.png","参考图",None)]):
            ax=axs[idx,j]
            with Image.open(folder/file) as im: ax.imshow(im)
            ax.set_xticks([]);ax.set_yticks([])
            if idx==0:ax.set_title(title)
            if j==0:ax.set_ylabel(f"{name}\n编号 {scene:02}",fontsize=9)
            if method:ax.set_xlabel(f'{row["scores"][method]["psnr"]:.2f} dB',fontsize=9)
    fig.suptitle("固定展示规则下的恢复图像　显示训练种子 511 的输出")
    fig.savefig(OUT/"case_panel.png",dpi=145);plt.close(fig)
    scene = picks["median_lower"]
    fixed_key = json.loads((OUT/f"samples/{scene:02}/fixed/case.json").read_text(encoding="utf-8"))
    fixed_row = next(r for r in rows if r["input_sha256"] == fixed_key["input_sha256"])
    spectral_figure(scene, fixed_row["detection"]["detected"])

    lines=["# 纯 CNN 与谱估计加 CNN 的独立来源合成确认","",
           f'30 张图、两次独立噪声与相位抽样、两档噪声、两档 JPEG 质量、两种色度采样、条纹开关，共 960 个常规观测。另有 30 个三阶相位与变幅条纹压力观测。A–D 构成 2×2 因子设计，E 为整数频点基线，各组均为同一四通道课程 CNN、三套配对微调随机流、每套 900 次更新。',
           "",f'主比较 D−B 在带条纹的 480 个观测中平均 {primary["mean"]:+.3f} dB，95% 场景区间 [{primary["ci95"][0]:+.3f}, {primary["ci95"][1]:+.3f}] dB。按预定规则（均值至少 +0.3、区间下限高于 0），判断为{"达标" if data["decision"]["primary_pass"] else "未达到预设标准"}。480 个无添加条纹观测平均 {guard["mean"]:+.3f} dB，区间 [{guard["ci95"][0]:+.3f}, {guard["ci95"][1]:+.3f}] dB。无条纹非劣界定为 −0.2 dB，判断为{"达标" if data["decision"]["control_pass"] else "未达到预设标准"}。',
           "", "| 方法 | 带条纹 PSNR | 带条纹 SSIM | 无条纹 PSNR | 压力组 PSNR |",
           "|---|---:|---:|---:|---:|"]
    for k in ("input","bins_only","joint_only",*ARMS):
        label = f"{k} · {LABELS[k]}" if k in ARMS else LABELS[k]
        lines.append(f'| {label} | {p["means"][k]["psnr"]:.3f} | {p["means"][k]["ssim"]:.4f} | {c["means"][k]["psnr"]:.3f} | {t["means"][k]["psnr"]:.3f} |')
    lines.extend(["","| 带条纹组的配对比较 | 平均增益 dB | 描述性 95% 区间 | 三个训练种子的均值 dB |","|---|---:|---|---|"])
    for key,comp in p["contrasts"].items():
        lines.append(f'| {key} | {comp["mean"]:+.3f} | [{comp["ci95"][0]:+.3f}, {comp["ci95"][1]:+.3f}] | '+", ".join(f"{v:+.3f}" for v in comp["by_seed"])+" |")
    lines.extend(["","D−C 与 B−A 分别在有、无联合 DSP 时估计 JPEG 训练退化的作用。交互项为 (D−C)−(B−A)。D−E 比较联合连续频率拟合与整数频点抑制，两种 CNN 均用对应前端的 JPEG 特征微调。各组验证和测试统一给 JPEG，训练时的无损指添加噪声和条纹、截断量化之后保留像素。",
                  "",f'常规条纹组分量匹配 {p["matched"]}/{p["expected"]}，检出 {p["detected"]} 个；无条纹组有 {c["positive_observations"]}/{c["observations"]} 个观测触发检测；压力组匹配 {t["matched"]}/{t["expected"]}，检测 {t["detected"]} 个。压力组每张只有一个 Q75、4:2:0、25/255 的新实例，区分了模型外推场景，未单独分离变幅与高阶相位的贡献。',
                  "","![逐图增益与五组均值](paired_summary.png)","","![配对展示](case_panel.png)","",
                  "![中位案例的空间域与频谱过程](spectral_process.png)", "",
                  "两幅频谱均用二维 Hann 窗，去除加权均值后取三个通道的幅值平均，并使用同一分贝色标。青圈位置由观测图估计。中位场景按全部常规带条纹条件排序，展示图固定使用其中的 Q55、4:2:0、25/255 实例。空间域扣除量以中灰为零显示。", "",
                  "## 方法与复现","",
                  "一幅图从观测到输出要经过三个步骤。", "",
                  "1. 在 JPEG 解码 RGB 上去除平面趋势、加二维 Hann 窗、计算 FFT，并筛选显著高于局部频谱背景的峰。FFT 网格给出每个分量的初始位置。随后在连续坐标上同时拟合若干正弦和余弦，并允许二次相位随位置改变局部频率。拟合共享空间相位，各颜色通道有独立系数，因此可以表示彩色条纹。", 
                  "2. 新分量要能降低保留像素的预测误差，其振幅与相位也要在至少三个象限中保持一致。通过检验的分量从 RGB 中减去。E 组只抑制整数频点，为偏离网格或挤在一起的条纹提供一个更简单的对照。",
                  "3. 对剩余 RGB 做对角 Haar 高频分解，用中位绝对偏差估计残余噪声水平，广播为第四个输入通道。CourseCNN 用 32 个特征通道、3 个残差块预测三通道残差，从 RGB 中减去后得到恢复图。各组均使用同样的 Haar 估计；所谓纯 CNN 指省去了周期干扰前端。推理只读取观测图，参考图仅用于合成观测与评分。", "",
                  "初始课程权重相同。每组使用 30 张图的 90 个训练观测、10 张图的 20 个验证观测，48×48 裁剪、批量 8、同一 AdamW 与余弦降学习率，每 150 步验证，独立选验证 PSNR 最高的检查点。初始化固定，三个随机流仅改变微调批次、位置和增强。训练数据源是课程已有的本地划分，公开大榜的成绩不可直接类比。",
                  "","确认图来自本机 hymenoptera_data/val，由文件名哈希排序、固定尺寸与近重复筛查选取，每类 15 张；看分数前审阅原图缩略图。以文件作为独立场景的代理，没有逐张核实摄影设备、拍摄者或会话。参考图由原始 JPEG 解码并缩至最长边 256；之后添加的是合成干扰。此处结论覆盖这批昆虫题材与所列编码条件。真实相机采集尚无配对数据。",
                  "","每个场景的同一标准正态噪声样本与同一条纹几何参数跨 25/50、Q55/Q85、4:2:0/4:4:4、有/无干扰配对。每次抽样分开生成噪声与条纹。三套网络分别算分，再等权平均，展示图固定选一套权重。输出截至 [0,1]，RGB PSNR 按全图浮点误差逐图计算后平均；SSIM 使用 scikit-image 的逐颜色通道计算，动态范围为 1。按类别分别重采样各 15 张图，共 10000 次。区间以已训练的三套权重为条件。分量匹配使用中心频率容差 0.5 周期／图。",
                  "", "原始图按需从本机数据目录读取，可通过 DSP_INSECT_DATA 指向相同文件的 val 目录。变更原图、已登记的代码或已锁定的权重时应开新实验。以下命令在项目根目录执行。",
                  "","以下步骤复用项目内的原始训练图、课程初始权重与已登记退化缓存。缓存是协议按文件哈希锁定的输入。","",
                  "```powershell","python factorial_train.py prepare 0 40","python factorial_protocol.py",
                  "foreach ($s in 511,733,947) { python factorial_train.py train $s }","python factorial_protocol.py lock",
                  "python factorial_confirm.py 0 30","python factorial_stats.py","foreach ($arm in 'A','B','C','D','E') { python factorial_profile.py $arm }",
                  "python factorial_report.py","```","","[协议](protocol.json) · [权重清单](frozen_weights.json) · [完整统计](summary.json) · [逐观测结果](cases) · [图像清单预览](source_contact.jpg)"])
    profiles=[json.loads((OUT/f"profile_{arm}.json").read_text(encoding="utf-8")) for arm in ARMS]
    lines.extend(["","## 本机端到端时间","",
                  "同一台四线程 CPU，每组单独启动一个进程。预热一次，从 JPEG 文件读取到浮点输出，三张固定图各运行三次。峰值为整个进程历史峰值工作集，含运行时、模型装载和预热。","",
                  "| 组别 | 中位秒 | 第 90 百分位秒 | 峰值 MiB | CNN 参数 |","|---|---:|---:|---:|---:|"])
    for arm,m in zip(ARMS,profiles):
        lines.append(f'| {arm} | {m["median"]:.4f} | {m["p90"]:.4f} | {m["peak_process_MiB"]:.1f} | {m["parameters"]} |')
    lines.extend(["", "## 噪声和压缩条件对主比较的影响", "",
                  "每行含 30 张图各两次抽样，均值还对三个配对微调种子等权平均。", "",
                  "| 噪声标准差（8 位） | JPEG 质量 | 色度采样 | B 纯 CNN（dB） | D 联合方法（dB） | D−B（dB） |",
                  "|---:|---:|---|---:|---:|---:|"])
    for key, cell in data["primary_cells"].items():
        sigma, quality, sampling = key.split("_")
        label = "4:4:4" if sampling == "0" else "4:2:0"
        scores = cell["psnr"]
        lines.append(f'| {sigma} | {quality} | {label} | {scores["B"]:.2f} | {scores["D"]:.2f} | {cell["paired"]:+.2f} |')
    lines.extend(["","## 对照结果的解释","",
                  f'带条纹时，B 与 D 的平均 SSIM 为 {p["means"]["B"]["ssim"]:.4f} 和 {p["means"]["D"]["ssim"]:.4f}。亮度 RMSE 由 {p["means"]["B"]["y_rmse"]:.2f} 变为 {p["means"]["D"]["y_rmse"]:.2f}，合并 Cb/Cr RMSE 由 {p["means"]["B"]["cbcr_rmse"]:.2f} 变为 {p["means"]["D"]["cbcr_rmse"]:.2f}，均按逐图 8 位单位计算再平均。',
                  "",f'三阶变幅条纹压力组的 D−B 平均为 {t["contrasts"]["D-B"]["mean"]:+.3f} dB，描述性场景区间 [{t["contrasts"]["D-B"]["ci95"][0]:+.3f}, {t["contrasts"]["D-B"]["ci95"][1]:+.3f}] dB。这个条件同时改变条纹模型和 JPEG 质量，宜在该组内比较方法。',
                  "",f'在 30 个场景内分别平均条件与训练重复，主比较增益大于 0.1 dB 的场景有 {primary["wins"]} 个，小于 −0.1 dB 的有 {primary["losses"]} 个；场景均值范围 [{primary["min_scene"]:+.2f}, {primary["max_scene"]:+.2f}] dB。无添加条纹的单个观测中，最小 D−B 为 {picks["worst_control_gain"]:+.2f} dB。无条纹时的组间差异同时反映前端与各自配套的训练权重。',
                  "", "B 和 D 均独立针对其接收的 JPEG 输入微调。主比较衡量在相同训练预算、相同骨干和这组初始权重下，采用谱估计及其配套训练带来的端到端变化。参数筛选仅用训练集与验证集；二次分析和压力组供解释，不用于改变预定主要判断。阈值是本次实验事先选定的工程判据。",
                  "", "15 个检查点与逐观测指标已保留。本机复验脚本逐一再生 JPEG 字节流，校验各模型的输入配对和图像编号，并独立聚合 D−B 场景差值。可直接运行以下示例复现一张展示图。","",
                  "```powershell","python audit_factorial.py","python factorial_infer.py --arm D --seed 511 --noisy results/factorial/samples/00/fixed/input.jpg --out results/factorial/cli_check","```",
                  "", "[完整性核验](audit.json) · [实际命令行恢复图](cli_check/restored.png)"])
    if c["positive_observations"] == 0:
        lines.extend(["", f'无添加条纹组的 {c["observations"]} 个观测全部通过前端而未扣除任何分量。B 和 D 此时收到相同的 RGB 与 Haar 噪声估计，因此组间差异来自两套微调权重。这一对照说明，用已去除条纹的图像训练 CNN，也改变了它处理普通含噪 JPEG 的表现。'])
    lines.extend(["", f'压力组有 {t["observations"]-t["positive_observations"]}/{t["observations"]} 个观测没有检出分量，已检出的分量中只有 {t["matched"]}/{t["detected"]} 个满足预定中心频率容差。若继续研究，优先在新场景做“二阶／三阶相位 × 恒幅／变幅”对照，固定噪声和 JPEG 条件，再判断该扩展相位模型、幅值模型还是 CNN 训练分布。'])
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
