"""Generate the six preselected qualitative panels and paired quantitative plot."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

EVAL = Path(__file__).resolve().parent/"results/jpeg_course/evaluation"


def release_material():
    run=EVAL.parent
    root=run.parents[1]
    rule=json.loads((run/"local_rule.json").read_text())["selected"]
    local=json.loads((run/"local_test/summary.json").read_text())
    audit=json.loads((EVAL/"release_check.json").read_text())
    def pixels(path):
        with Image.open(path) as image:
            return np.array(image)
    np.testing.assert_array_equal(pixels(run/"cli_check/restored.png"),pixels(EVAL/"china/new.png"))
    np.testing.assert_array_equal(pixels(run/"cli_local_check/restored.png"),pixels(run/"local_test/example/local.png"))
    old=root/"results/extreme/cases/verification_kodim19_20262514_clipped_close"
    phase_input=pixels(old/"input.png")
    before=pixels(old/"optimized_drunet.png")
    after=pixels(run/"cli_phase_check/restored.png")
    target=pixels(old/"reference.png")
    truth=json.loads((EVAL/"reg_30.json").read_text())
    cli=json.loads((run/"cli_phase_check/inference.json").read_text())
    assert cli["phase"]["accepted"] and truth["seed"]==20262514
    # Stored presentation references and CLI outputs have both been rounded to uint8.
    psnr=-10*np.log10(np.mean(((after.astype(float)-target)/255)**2))
    assert abs(psnr-truth["metrics"]["candidate"]["psnr"])<.08
    fig,axs=plt.subplots(2,4,figsize=(10,5.4),layout="constrained")
    for ax_pair,img,title in zip(axs.T,(phase_input,before,after,target),
                                 ("含噪输入","原相位估计 · 24.18 dB","自动相位修正 · 31.88 dB","参考图")):
        ax_pair[0].imshow(img); ax_pair[0].set_title(title,fontsize=10)
        h,w=img.shape[:2]
        ax_pair[1].imshow(img[h//2-36:h//2+36,w//2-36:w//2+36],interpolation="nearest")
        for ax in ax_pair:
            ax.set_xticks([]); ax.set_yticks([])
    axs[1,0].set_ylabel("同位置局部")
    fig.suptitle("近邻分量均已检出时，相位仍会决定恢复质量")
    fig.savefig(EVAL/"phase_repair.png",dpi=155)
    plt.close(fig)
    text=["", "## 局部残留条纹与颜色误差", "",
          "JPEG 适配后部分平坦区域仍有淡色条纹。新增 DSP 步骤将检测到的各分量固定在原频率与曲率上，在多个局部窗口联合拟合平面和 RGB 正余弦系数。对周期系数施加岭惩罚，将系数在窗口中心之间插值，每个像素只减去当地估计的条纹。", "",
          f'仍用原 20 个验证观测，在关闭修正、RGB 半强度或全强度、仅色差半强度或全强度之间选择，得到 {rule["mode"]}、强度 {rule["strength"]:.1f}。随后用九张图各两个新种子测试 Q65、4:2:0 的条纹和纯噪声，共 36 个观测。其中六个场景在上一轮 JPEG 实验已查看，补充三张为显微图、砖墙与相机照片。', "",
          "| Q65 配对条件 | 观测数 | 原课程 CNN | JPEG 适配 | 加局部修正 | 局部修正均值变化 |",
          "|---|---:|---:|---:|---:|---:|"]
    for key,label in (("stripes","有条纹"),("control","无添加条纹"),("extra_scenes","新增三场景（含两类观测）")):
        g=local[key];m=g["means"]
        text.append(f'| {label} | {g["n"]} | {m["V3_Course"]["psnr"]:.2f} | {m["base"]["psnr"]:.2f} | {m["local"]["psnr"]:.2f} | {g["paired_base"]["mean"]:+.3f} |')
    p=local["stripes"]["paired_base"]; c=local["control"]
    color=audit["color_fixed_six_q55_sigma25"]["means"]
    previous=audit["previous_means"]
    text.extend(["",f'18 个带条纹观测里，局部修正比 JPEG 适配基线提升超过 0.1 dB 的有 {p["wins_over_point1"]} 个，下降超过 0.1 dB 的有 {p["losses_below_minus_point1"]} 个。逐案变化范围 [{p["min"]:+.3f}, {p["max"]:+.3f}] dB。18 个纯噪声对照中，DSP 共检出 {c["detected"]} 个分量。天然全图周期纹理建议使用 --no-periodic。', "",
          f'在固定的六张 Q55 低噪声展示图上，逐图求 8 位亮度 RMSE 后取均值，原课程 CNN 为 {color["original_course"]["y_rmse"]:.2f}、JPEG 适配后为 {color["adapted"]["y_rmse"]:.2f}。Cb/Cr 合并 RMSE 从 {color["original_course"]["cbcr_rmse"]:.2f} 变为 {color["adapted"]["cbcr_rmse"]:.2f}。上一轮四张 Q75 旧图原课程 CNN 为 {previous["old_course"]:.2f} dB，新版为 {previous["new"]:.2f} dB。', "",
          "这六张展示图的亮度误差下降，平均色差误差基本持平。现有结果支持改善 JPEG 后的总体恢复质量，颜色误差仍有单独优化的空间。实机核验时发现 OpenCV 与 Pillow 对同一 JPEG 的解码值有差别。JPEG 文件推理与实验现统一使用 Pillow，六张固定图的恢复 PNG 与评测输出逐像素一致。", "",
          "![困难相位案例的同位置局部图](phase_repair.png)", "",
          "统一入口按文件头识别 JPEG。PNG 等容器若保存了已知的 JPEG 解码图，可显式传 --mode jpeg。已知加噪后发生传感器式饱和截断的未压缩图用 --mode clipped，需要近邻相位复核时加 --phase-check。", "",
          "```powershell", "python restore_image.py --noisy results/jpeg_course/local_test/example/input.jpg --local-stripes --out results/my_jpeg_local",
          "python evaluate_local_stripes.py select", "python evaluate_local_stripes.py test 0 1 2 3 4 5 6 7 8",
          "python evaluate_local_stripes.py summary","```","", "[局部幅值验证选择](../local_rule.json) · [36 个新观测汇总](../local_test/summary.json)"])
    return text


def main():
    manifest = json.loads((EVAL/"protocol.json").read_text())
    summary = json.loads((EVAL/"summary.json").read_text())
    winner = summary["selected"]
    plt.rcParams["font.family"] = "Microsoft YaHei"
    columns = [("input.jpg","JPEG 输入","input"),("v3_course.png","原课程 CNN","V3_Course"),
               ("new.png","JPEG 适配后",winner),("reference.png","参考图",None)]
    sources = list(manifest["images"])
    fig, panels = plt.subplots(len(sources),4,figsize=(10,14),layout="constrained")
    for i,source in enumerate(sources):
        key = Path(source).stem
        row = json.loads((EVAL/f"scene_{i}_0.json").read_text())["jpeg"][0]
        for j,(file,title,method) in enumerate(columns):
            ax=panels[i,j]
            with Image.open(EVAL/key/file) as im:
                ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j==0:
                ax.set_ylabel(key,fontsize=9)
            if i==0:
                ax.set_title(title,fontsize=12)
            if method:
                ax.set_xlabel(f'{row["metrics"][method]["psnr"]:.2f} dB',fontsize=9)
    fig.suptitle("相同含噪图的恢复效果　质量 55 · 4:2:0 · 噪声 25/255",fontsize=15)
    fig.savefig(EVAL/"all_scenes.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout="constrained")
    settings=["Q55","Q85","stripes444","gaussian420"]
    x=np.arange(4)
    for offset,method,label,color in [(-.25,"V3_DRUNet","原 DRUNet","#aec3d1"),
                                      (0,"V3_Course","原课程 CNN","#5e889b"),(.25,winner,"JPEG 适配","#245842")]:
        values=[summary["jpeg"][s]["means"][method]["psnr"] for s in settings]
        axes[0].bar(x+offset,values,width=.24,label=label,color=color)
    axes[0].set_xticks(x,["条纹 Q55\n4:2:0","条纹 Q85\n4:2:0","条纹 Q75\n4:4:4","纯噪声 Q75\n4:2:0"])
    axes[0].set_title("每组 6 张图片、两档噪声")
    axes[0].set_ylabel("平均 PSNR (dB)")
    axes[0].legend(loc="lower center",fontsize=8,ncol=2)
    for i,source in enumerate(sources):
        deltas=[]
        for repeat in range(2):
            rows=json.loads((EVAL/f"scene_{i}_{repeat}.json").read_text())["jpeg"]
            deltas.extend(r["metrics"][winner]["psnr"]-r["metrics"]["V3_Course"]["psnr"] for r in rows)
        axes[1].scatter(i+np.linspace(-.18,.18,8),deltas,s=16,color="#669985")
        axes[1].scatter(i,np.mean(deltas),marker="_",s=220,color="black")
    axes[1].axhline(0,color="#666666",ls="--",lw=1)
    axes[1].set_xticks(range(6),["china","flower","grace","motorcycle","hubble","retina"],rotation=22)
    axes[1].set_ylabel("相对原课程 CNN 的增益 (dB)")
    axes[1].set_title("48 个配对观测，黑线为各图均值")
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(EVAL/"paired_quality.png",dpi=160)
    plt.close(fig)

    groups = summary["jpeg"]
    rows = [row for p in sorted(EVAL.glob("scene_*_*.json")) for row in json.loads(p.read_text())["jpeg"]]
    regression = [json.loads(p.read_text()) for p in sorted(EVAL.glob("reg_*.json"))]
    bad = next(r for r in regression if r["image"]=="kodim19.png" and r["seed"]==20262514)
    labels = {"stripes420":"4:2:0 条纹（Q55 或 Q85）","stripes444":"4:4:4 条纹（Q75）",
              "gaussian420":"4:2:0 纯噪声（Q75）","all":"全部"}
    lines = ["# JPEG 压缩图像的条纹去除与相位修正", "",
             "实验以本地训练的 CourseCNN 为起点。含噪图经历饱和截断和 JPEG 编解码后，联合谱估计器估计并减去条纹。课程 CNN 根据这张图恢复干净 RGB，只在训练和评分时访问干净参考。",
             "", "## JPEG 适配的实现与选择", "",
             "训练取 0000～0029 的 30 张图，每图 3 个编码观测。验证取 0030～0039 的 10 张图，每图 2 个观测。三组网络共用原课程权重的卷积参数、裁剪位置、旋转翻转和学习率，均微调 900 步。每批 8 个 48×48 图块。训练目标为全参考 RGB 均方误差。每 150 步用完整验证图计算平均 PSNR，按验证结果选择权重和推理版本。",
             "", "第一组用去条纹 RGB 和一个全图 Haar 高频噪声估计。第二组将噪声条件换成亮度和合并色差通道各自的 Haar MAD。第三组再输入 DSP 减去的三通道条纹。亮度取 0.299R + 0.587G + 0.114B。色差使用归一化的 B−Y 和 R−Y，每个通道的对角小波系数去中位数后再汇集。统计值描述解码信号中的高频波动。",
             "", "这一色差统计量取两个通道合并样本的中位数。在只有一个色差通道含噪声的对照中，另一通道接近零的系数会显著拉低估计。该数值适合作为网络的输入特征，对单通道噪声强度的解释有局限。",
             "", "## 六个新场景的配对实验", "",
             "每个场景分别加入 25/255 和 50/255 噪声，缩放至最长边 256 像素。每档测试带近邻条纹的 Q55、Q85 色度下采样和 Q75 全色度 JPEG，另加一组 Q75 纯噪声下采样对照。六种参考图见下图。JPEG 编码使用 Pillow，恢复使用实际解码值。输入源中已有 JPEG 的照片以其解码图作为干净参考。",
             "", "| 条件 | 观测数 | 原 DRUNet | 原课程 CNN | JPEG 适配 | 适配后 SSIM |",
             "|---|---:|---:|---:|---:|---:|"]
    for key,label in labels.items():
        g=groups[key]; m=g["means"]
        lines.append(f'| {label} | {g["n"]} | {m["V3_DRUNet"]["psnr"]:.2f} | {m["V3_Course"]["psnr"]:.2f} | {m[winner]["psnr"]:.2f} | {m[winner]["ssim"]:.3f} |')
    worst=min(rows,key=lambda r:r["metrics"][winner]["psnr"]-r["metrics"]["V3_Course"]["psnr"])
    pair=groups["all"]["paired_course"]
    ci=pair["image_bootstrap95"]
    lines.extend(["",f'全部观测相对原课程 CNN 平均变化 {pair["mean"]:+.2f} dB，按 6 张图重采样 5000 次的描述性 95% 区间为 [{ci[0]:+.2f}, {ci[1]:+.2f}] dB。提升超过 0.1 dB 的有 {pair["wins_over_point1"]}/48 个，下降超过 0.1 dB 的有 {pair["losses_below_minus_point1"]}/48 个。最大回退 {pair["min"]:+.2f} dB，图像 {worst["image"]}，质量 {worst["quality"]}，噪声 {25 if worst["repeat"]==0 else 50}/255，有条纹 {worst["stripes"]}。',
                  "", "| 冻结的推理变体 | 外部测试均值 (dB) |", "|---|---:|"])
    for method,label in (("adapted_rgb","仅 JPEG 适配"),("adapted_yc","亮度与色度分开估计"),
                         ("adapted_yc_stripe","加入条纹图"),("selected_without_DSP","选定网络关闭 DSP")):
        lines.append(f'| {label} | {groups["all"]["means"][method]["psnr"]:.3f} |')
    lines.extend(["", "关闭 DSP 的结果测量同一网络在推理时失去谱估计的影响。训练时各组都见过含条纹观测经 DSP 处理后的输入。纯噪声和条纹组分别见逐案 JSON。",
                  "", "![配对增益和分组均值](paired_quality.png)", "", "![六张固定低质量 JPEG 案例](all_scenes.png)",
                  "", "## 未压缩观测的相位诊断", "",
                  "候选算法只对中心间距不超过 4 cycles/image 的近邻分量进行复核。先按载频确定高通尺度，再用三种初值联合估计相位，在预留像素上比较预测误差。至少三个象限改善且总体误差下降达到门槛时，才用新相位在原观测上重新估计条纹系数。复核像素与候选优化像素分开，初始分量来自全图谱估计。",
                  "",f'已知困难案例 kodim19 的 DRUNet 从 {bad["metrics"]["baseline"]["psnr"]:.2f} 到 {bad["metrics"]["candidate"]["psnr"]:.2f} dB。'])
    for label,group in summary["phase"].items():
        p=group["paired"]
        measured=regression if label=="exposed" else [json.loads(f.read_text())["phase"] for f in sorted(EVAL.glob("scene_*_*.json"))]
        matched=[sum(r[k]["matched"] for r in measured) for k in ("before","after")]
        expected=sum(r["before"]["expected"] for r in measured)
        lines.append(f'在{"38 个旧条纹回归" if label=="exposed" else "12 个新场景条纹观测"}中启用修正 {group["accepted"]}/{group["n"]} 次，平均变化 {p["mean"]:+.3f} dB，变化范围 [{p["min"]:+.3f}, {p["max"]:+.3f}] dB。按中心频率容差匹配的分量由 {matched[0]}/{expected} 变为 {matched[1]}/{expected}。')
    lines.extend(["", "## 适用范围与复现", "",
                  "新场景与 97 个本地来源图做了缩略图近重复检查。实验只覆盖六个参考场景和合成的条纹、噪声与编码流程。真实相机条纹、人为调色、反复转码以及公开 DRUNet 的原始训练数据交集仍待验证。相位分支单独用于未压缩的截断模型。",
                  "", "在项目根目录执行以下命令。所有默认权重均已随实验保存。训练命令用于从空的新实验输出目录复现，已有训练状态可按其步数继续。",
                  "", "```powershell", "python jpeg_restoration.py --noisy results/jpeg_course/evaluation/china/input.jpg --out results/my_jpeg",
                  "python phase_candidate.py --noisy results/extreme/cases/verification_kodim19_20262514_clipped_close/input.png --out results/my_phase",
                  "python train_jpeg_course.py prepare 0 40", "python train_jpeg_course.py train 0 900",
                  "python evaluate_jpeg_course.py freeze", "foreach ($i in 0..5) { foreach ($r in 0..1) { python evaluate_jpeg_course.py scene $i $r } }",
                  "python evaluate_jpeg_course.py regress 0 38", "python evaluate_jpeg_course.py summary",
                  "python audit_jpeg_course.py", "python plot_jpeg_experiment.py", "```", "",
                  "[固定协议](protocol.json) · [选择记录](../selection.json) · [全部分组统计](summary.json) · [原四图回归和输出核验](release_check.json)"])
    if (EVAL.parent/"cli_local_check/restored.png").exists():
        lines.extend(release_material())
    (EVAL/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
