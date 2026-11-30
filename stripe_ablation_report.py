"""Render the measured phase/envelope experiment for the course presentation."""
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from stripe_ablation import CELLS, OUT, digest
from stripe_ablation_stats import load_packets


LABEL = {"QF":"二阶相位 · 恒幅", "QV":"二阶相位 · 变幅", "CF":"三阶相位 · 恒幅", "CV":"三阶相位 · 变幅"}
EFFECT = {"phase_at_flat":"恒幅下，二阶升至三阶", "phase_at_variable":"变幅下，二阶升至三阶",
          "envelope_at_quadratic":"二阶下，恒幅改为变幅", "envelope_at_cubic":"三阶下，恒幅改为变幅",
          "phase_main":"相位阶数的平均效应", "envelope_main":"幅值变化的平均效应",
          "interaction":"交互项（三阶下的变幅效应减二阶下的变幅效应）"}


def interval(result):
    a,b = result["ci95"]
    return f'[{a:+.2f}, {b:+.2f}]'


def figures(summary, packets):
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","Noto Sans CJK SC","PingFang SC","DejaVu Sans"],
                         "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    fig,axes = plt.subplots(1,2,figsize=(12.8,4.5),layout="constrained")
    colors = ["#9770a8","#e9a351","#497e9e","#218270"]
    labels = ["未提出候选","候选全部未通过","已检出，零匹配","至少匹配一个分量"]
    endpoint, stages = axes
    endpoint.axvline(0,color="#626d76",lw=.9)
    for y,(cell,g) in enumerate(summary["cells"].items()):
        effect = g["gain"]
        low,high = effect["ci95"]
        mean = effect["mean"]
        endpoint.hlines(y,low,high,colors="#296653",lw=2.4)
        endpoint.plot(mean,y,"o",color="#1c5845")
        endpoint.annotate(f"{mean:+.2f}",(mean,y),xytext=(0,8),textcoords="offset points",ha="center")
        rows = [p["rows"][y] for p in packets]
        counts = [g["no_fft_candidate"],g["rejected_only"],
                  sum(bool(r["peaks"]) and r["detection"]["matched"]==0 for r in rows),
                  sum(r["detection"]["matched"]>0 for r in rows)]
        if sum(counts) != g["observations"]:
            raise ValueError("Incomplete stage counts")
        left = 0
        for count,color,label in zip(counts,colors,labels):
            stages.barh(y,count,left=left,height=.5,color=color,label=label if y==0 else None)
            if count:
                stages.text(left+count/2,y,str(count),va="center",ha="center",
                            color="black" if color=="#e9a351" else "white")
            left+=count
    for axis in axes:
        axis.set(yticks=range(4),yticklabels=list(LABEL.values()),ylim=(3.55,-.58))
        axis.grid(axis="x",alpha=.15)
        axis.set_axisbelow(True)
    endpoint.set(xlabel="联合方法相对纯 CNN 的 PSNR 增益（dB）",title="按场景配对的均值与 95% 区间")
    stages.set(xlabel="观测数（每种条件 60 次）",title="从频谱候选到中心频率匹配",xlim=(0,60))
    stages.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2,fontsize=9)
    fig.savefig(OUT/"phase_envelope_results.png",dpi=155)
    plt.close(fig)

    fig,axes = plt.subplots(4,4,figsize=(11.2,9.0),layout="constrained")
    first = packets[0]
    assert first["scene"]==first["draw"]==0
    for i,row in enumerate(first["rows"]):
        cell = row["cell"]
        for j,(file,method,title) in enumerate((("input.jpg","input","JPEG 输入"),("front.png","front","谱估计后"),
                                               ("B.png","B_511","纯 CNN"),("D.png","D_511","联合 DSP + CNN"))):
            ax = axes[i,j]
            with Image.open(OUT/"example"/cell/file) as im:
                ax.imshow(im)
            ax.set(xticks=[],yticks=[],xlabel=f'{row["scores"][method]["psnr"]:.2f} dB')
            if i==0:
                ax.set_title(title)
            if j==0:
                ax.set_ylabel(LABEL[cell].replace(" · ","\n"),rotation=0,labelpad=15,va="center",ha="right")
    fig.suptitle("同一张照片与同一份噪声下的四种条纹　预先选定的场景 00",fontsize=14)
    fig.savefig(OUT/"paired_examples.png",dpi=145)
    plt.close(fig)


def report(summary, packets, audit):
    cells = summary["cells"]
    eff = summary["effects"]
    primary = eff["phase_loss_minus_envelope_loss"]
    verdict = {"phase":"优先研究高阶相位", "envelope":"优先研究空间变幅",
               "unresolved":"现有数据不足以确定优先顺序"}[summary["priority"]]
    lines = [
        "# 条纹恢复失败在哪里？相位阶数与空间变幅的配对消融", "",
        f'在新选的 {summary["scenes"]} 张昆虫照片上，使用同一批冻结模型做了 {summary["observations"]} 次合成 JPEG 对照。'
        f'按事先写入协议的判据，本轮结论为**{verdict}**。', "",
        "用 g 表示联合 DSP + CNN 相对纯 CNN 的 RGB PSNR 增益。每张图依次只改一个因素，"
        "比较它们分别使 g 损失多少。主比较为“升至三阶带来的损失减去引入变幅带来的损失”，"
        "可化简为 g(二阶变幅) − g(三阶恒幅)。",
        "", f'主比较为 **{primary["mean"]:+.2f} dB**，95% 场景区间 **{interval(primary)} dB**。'
        "按协议，整个区间高于 +0.30 dB 支持优先研究相位，整个区间低于 −0.30 dB 支持优先研究幅值。"
        "其余比较给出描述性区间。", "",
        "| 条件 | 纯 CNN PSNR | 联合 PSNR | 配对增益与 95% 区间（dB） | 纯 CNN SSIM | 联合 SSIM |",
        "|---|---:|---:|---:|---:|---:|"]
    for cell,g in cells.items():
        b,d = g["means"]["B"],g["means"]["D"]
        lines.append(f'| {LABEL[cell]} | {b["psnr"]:.2f} | {d["psnr"]:.2f} | {g["gain"]["mean"]:+.2f} {interval(g["gain"])} | {b["ssim"]:.3f} | {d["ssim"]:.3f} |')
    lines += ["","![四种条件的配对增益与检测阶段](phase_envelope_results.png)","",
              "## 哪个因素改变了恢复增益？","",
              "| 因素变化 | 对 g 的配对效应（dB） | 95% 场景区间 |","|---|---:|---:|"]
    for key,name in EFFECT.items():
        lines.append(f'| {name} | {eff[key]["mean"]:+.2f} | {interval(eff[key])} |')
    lines += ["", "主比较按三个冻结微调种子分别为 " + "、".join(f'{v:+.2f}' for v in primary["by_seed"]) +
              f' dB。{primary["positive_scenes"]}/{summary["scenes"]} 个场景的主比较大于零。', "",
              "配对时匹配注入条纹在全图 RGB 上的均方根。表内强度换算为 8 位灰度单位，"
              "JPEG 域差分由同噪声的有条纹与无条纹编码图计算。截断比例按 RGB 通道样本统计。", "",
              "| 条件 | 截断前条纹 RMS | JPEG 域差分 RMS | 截断比例 |", "|---|---:|---:|---:|"]
    for cell,g in cells.items():
        lines.append(f'| {LABEL[cell]} | {g["mean_preclip_rms_8bit"]:.2f} | {g["mean_effective_rms_8bit"]:.2f} | {g["mean_clipped_fraction"]:.1%} |')
    lines += ["",
              "## 检测在哪一步停止？","",
              "在运行原二阶估计器时记录每次候选拟合的验证结果。一幅图可尝试多个候选。"
              "表中分别统计观测数量和分量数量。匹配用图像中心频率，允许共轭符号翻转，容差 0.5 周期／图。", "",
              "| 条件 | 未提出候选 | 提出但全部未通过 | 最终有检出 | 检出分量 | 匹配分量／合成分量 |",
              "|---|---:|---:|---:|---:|---:|"]
    for cell,g in cells.items():
        dt=g["detection"]
        lines.append(f'| {LABEL[cell]} | {g["no_fft_candidate"]} | {g["rejected_only"]} | {g["observations"]-g["no_peak"]} | {dt["detected"]} | {dt["matched"]}/{dt["expected"]} |')
    lines += ["","对最终零检出的观测，以下统计每次候选拟合首次未通过的检查。同一幅图可能贡献多次，频数受算法检查顺序影响。","",
              "| 条件 | 幅值、条件数或间距 | 整体验证增益 | 分区验证增益 | 分区相干性或支持点数 |",
              "|---|---:|---:|---:|---:|"]
    for cell,g in cells.items():
        fail=g["rejections_in_no_peak_cases"]
        counts=[fail.get(k,0) for k in ("amplitude_condition_or_spacing","global_gain","regional_gain","coherence_or_support")]
        lines.append(f'| {LABEL[cell]} | '+" | ".join(map(str,counts))+" |")
    lines += ["","## 前端和 CNN 各贡献了多少？","",
              "将 D 的同一套权重分别接在原始 RGB 和谱估计输出后面。两次均重新计算与输入一致的 Haar 噪声通道。"
              "总体差值可精确拆成前端贡献 D(滤后)−D(原图)，加上原图上的权重差 D(原图)−B(原图)。", "",
              "| 条件 | 同权重的前端贡献（dB） | 原图上的权重差（dB） | JPEG 域条纹差分能量减少量 |",
              "|---|---:|---:|---:|"]
    for cell,g in cells.items():
        lines.append(f'| {LABEL[cell]} | {g["same_weights_front_gain"]["mean"]:+.2f} | {g["raw_weights_gap"]["mean"]:+.2f} | {g["mean_energy_reduction"]:.1%} |')
    lines += ["","无条纹反事实图 J₀ 与有条纹输入 J 采用同一照片、噪声和编码器。对 DSP 输出 F，"
              "差分能量减少量定义为 1 − ‖F−J₀‖²/‖J−J₀‖²，再按观测平均。这个指标包含条纹同截断和 JPEG 编码的相互作用。", "",
              "## 代入合成几何参数后，能恢复多少？","",
              "诊断拟合从同一张 JPEG 估计每个分量的 RGB 正弦和余弦系数。三种拟合依次提供已知中心与二阶系数、"
              "再提供正确相位阶数和三次项、最后提供正确的幅值包络。采用相同的 Hann 加权最小二乘和平面背景。"
              "最后一列将第三种拟合交给冻结的 D。真实部署时这些几何参数未知，这些数值只评估参数信息的价值。","",
              "| 条件 | 盲估计 DSP | 已知二阶基底 | 已知完整相位 | 已知相位及包络 | 已知几何 + CNN |",
              "|---|---:|---:|---:|---:|---:|"]
    for cell,g in cells.items():
        m=g["means"]
        lines.append(f'| {LABEL[cell]} | '+" | ".join(f'{m[k]["psnr"]:.2f}' for k in ("front","known_quadratic","known_phase","known_full","oracle_D"))+" |")
    cubic_cases = [cells[k] for k in ("CF","CV")]
    offered = sum(g["observations"]-g["no_fft_candidate"] for g in cubic_cases)
    rejected = sum(g["rejected_only"] for g in cubic_cases)
    matched = sum(g["detection"]["matched"] for g in cubic_cases)
    expected = sum(g["detection"]["expected"] for g in cubic_cases)
    cf = cells["CF"]["means"]
    lines += ["", "表内单位均为 dB。横向归一坐标记为 x，三次相位新增 9x³−7y³ 周期，对横向瞬时频率的贡献为 27x²。"
              "中心处这项为零，在横向边缘附近可达约 6.75 周期／图。即使频谱中仍有强峰，其位置也可能偏离合成中心。", "",
              f'三阶组共有 {offered} 个观测提出候选，其中 {rejected} 个观测的所有候选均未通过验证，'
              f'最终匹配 {matched}/{expected} 个真实分量。三阶恒幅时，只代入中心和二阶系数得到 {cf["known_quadratic"]["psnr"]:.2f} dB，'
              f'再给出正确三次项，同样的拟合达到 {cf["known_phase"]["psnr"]:.2f} dB。'
              "检出候选和恢复正确相位之间的差距，是下一版前端应解决的问题。", "",
              "下一次改动可以从观测图估计三次系数，比较扩展相位模型能否通过空间验证，并在含天然周期纹理的无添加条纹图上检查误检。"
              "只有在另一批未参与开发的场景上复验，才能把改动计为盲恢复的性能提升。", "",
              "![固定实例的四种条纹与恢复结果](paired_examples.png)", "",
              "展示场景 00、抽样 0 和权重种子 511 在评分前已指定。图下是单次 PSNR，表中是全部重复的平均值。[同一场景参考图](example/reference.png)", "",
              "## 数据、配对与复现", "",
              "1. 在本机 hymenoptera_data/val 中按固定哈希排序，蚂蚁、蜜蜂各取 15 张。筛除与既有训练图、"
              "旧评测图及本轮入选图重复的文件，并比较旋转、镜像的缩略图。以文件为场景代理，"
              "拍摄会话和摄影者身份未知。个别源文件含拼图。参考 RGB 来自已有 JPEG 解码后缩至最长边 256。",
              "2. 每图独立抽取两个实例，每次分别生成噪声与条纹参数。每次的四个条件共用同一份高斯噪声、两个或三个载波（含一对近邻载波）、"
              "二阶系数、RGB 基础幅值和初相。坐标是以图中心为零的归一横纵坐标。"
              "变幅包络为 0.7 + 0.45 cos[2π(0.7x+0.45y)]。各条件在截断前整体缩放至二阶恒幅条纹的 RGB 均方根。"
              "截断、量化及编码仍可能改变实际可见强度。",
              "3. 四个条件均用噪声标准差 25/255、JPEG Q75、4:2:0，保持首轮压力测试的编码设置。"
              "B 和 D 共六份既有检查点全部冻结。每张图先平均两次抽样、三个配对微调种子的差值，"
              "再按两类照片分别重采样，各取 15 张，共 10000 次。区间以这三套权重及当前合成条件为前提。",
              "4. 当前证据覆盖这套系数、包络、图像来源和编码条件。上一次压力测试使用原幅值，本次匹配总能量且更换了场景。"
              "真实拍摄的配对条纹图仍待采集。", "",
              f'已逐一再生 {audit["regenerated_jpegs"]} 份有条纹 JPEG 和 {audit["matched_control_jpegs"]} 份同噪声反事实 JPEG，'
              f'重算主差值和场景区间。对固定展示实例用独立推理入口复跑 {audit["standalone_example_forwards"]} 次，'
              f'PSNR 与记录的最大差异为 {audit["max_deployment_psnr_error_db"]:.2g} dB。', "",
              "在项目根目录按顺序执行。图片目录可通过 DSP_INSECT_DATA 指向相同文件的 val 目录。","",
              "```powershell","python stripe_ablation.py register","python stripe_ablation.py run",
              "python stripe_ablation_stats.py","python audit_stripe_ablation.py","python stripe_ablation_report.py","```","",
              "[实验协议](protocol.json) · [入选照片](source_contact.jpg) · [逐观测记录](cases) · [完整统计](summary.json) · [复验记录](audit.json) · [上一轮五组实验](../factorial/README.md)"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    _,packets = load_packets()
    data = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
    audit = json.loads((OUT/"audit.json").read_text(encoding="utf-8"))
    if not audit["passed"] or audit["summary_sha256"]!=digest(OUT/"summary.json"):
        raise ValueError("Audit does not cover this summary")
    figures(data,packets)
    report(data,packets,audit)
