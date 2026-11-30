# JPEG 压缩图像的条纹去除与相位修正

实验以本地训练的 CourseCNN 为起点。含噪图经历饱和截断和 JPEG 编解码后，联合谱估计器估计并减去条纹。课程 CNN 根据这张图恢复干净 RGB，只在训练和评分时访问干净参考。

## JPEG 适配的实现与选择

训练取 0000～0029 的 30 张图，每图 3 个编码观测。验证取 0030～0039 的 10 张图，每图 2 个观测。三组网络共用原课程权重的卷积参数、裁剪位置、旋转翻转和学习率，均微调 900 步。每批 8 个 48×48 图块。训练目标为全参考 RGB 均方误差。每 150 步用完整验证图计算平均 PSNR，按验证结果选择权重和推理版本。

第一组用去条纹 RGB 和一个全图 Haar 高频噪声估计。第二组将噪声条件换成亮度和合并色差通道各自的 Haar MAD。第三组再输入 DSP 减去的三通道条纹。亮度取 0.299R + 0.587G + 0.114B。色差使用归一化的 B−Y 和 R−Y，每个通道的对角小波系数去中位数后再汇集。统计值描述解码信号中的高频波动。

这一色差统计量取两个通道合并样本的中位数。在只有一个色差通道含噪声的对照中，另一通道接近零的系数会显著拉低估计。该数值适合作为网络的输入特征，对单通道噪声强度的解释有局限。

## 六个新场景的配对实验

每个场景分别加入 25/255 和 50/255 噪声，缩放至最长边 256 像素。每档测试带近邻条纹的 Q55、Q85 色度下采样和 Q75 全色度 JPEG，另加一组 Q75 纯噪声下采样对照。六种参考图见下图。JPEG 编码使用 Pillow，恢复使用实际解码值。输入源中已有 JPEG 的照片以其解码图作为干净参考。

| 条件 | 观测数 | 原 DRUNet | 原课程 CNN | JPEG 适配 | 适配后 SSIM |
|---|---:|---:|---:|---:|---:|
| 4:2:0 条纹（Q55 或 Q85） | 24 | 21.18 | 23.45 | 25.18 | 0.673 |
| 4:4:4 条纹（Q75） | 12 | 25.88 | 24.72 | 25.46 | 0.691 |
| 4:2:0 纯噪声（Q75） | 12 | 23.44 | 25.45 | 25.92 | 0.719 |
| 全部 | 48 | 22.92 | 24.27 | 25.44 | 0.689 |

全部观测相对原课程 CNN 平均变化 +1.17 dB，按 6 张图重采样 5000 次的描述性 95% 区间为 [+0.69, +1.57] dB。提升超过 0.1 dB 的有 42/48 个，下降超过 0.1 dB 的有 6/48 个。最大回退 -1.92 dB，图像 hubble_deep_field，质量 75，噪声 25/255，有条纹 False。

| 冻结的推理变体 | 外部测试均值 (dB) |
|---|---:|
| 仅 JPEG 适配 | 25.403 |
| 亮度与色度分开估计 | 25.438 |
| 加入条纹图 | 25.437 |
| 选定网络关闭 DSP | 22.674 |

关闭 DSP 的结果测量同一网络在推理时失去谱估计的影响。训练时各组都见过含条纹观测经 DSP 处理后的输入。纯噪声和条纹组分别见逐案 JSON。

![配对增益和分组均值](paired_quality.png)

![六张固定低质量 JPEG 案例](all_scenes.png)

## 未压缩观测的相位诊断

候选算法只对中心间距不超过 4 cycles/image 的近邻分量进行复核。先按载频确定高通尺度，再用三种初值联合估计相位，在预留像素上比较预测误差。至少三个象限改善且总体误差下降达到门槛时，才用新相位在原观测上重新估计条纹系数。复核像素与候选优化像素分开，初始分量来自全图谱估计。

已知困难案例 kodim19 的 DRUNet 从 24.18 到 31.88 dB。
在38 个旧条纹回归中启用修正 2/38 次，平均变化 +0.267 dB，变化范围 [+0.000, +7.703] dB。按中心频率容差匹配的分量由 90/90 变为 90/90。
在12 个新场景条纹观测中启用修正 1/12 次，平均变化 +0.014 dB，变化范围 [+0.000, +0.164] dB。按中心频率容差匹配的分量由 28/28 变为 28/28。

## 适用范围与复现

新场景与 97 个本地来源图做了缩略图近重复检查。实验只覆盖六个参考场景和合成的条纹、噪声与编码流程。真实相机条纹、人为调色、反复转码以及公开 DRUNet 的原始训练数据交集仍待验证。相位分支单独用于未压缩的截断模型。

在项目根目录执行以下命令。所有默认权重均已随实验保存。训练命令用于从空的新实验输出目录复现，已有训练状态可按其步数继续。

```powershell
python jpeg_restoration.py --noisy results/jpeg_course/evaluation/china/input.jpg --out results/my_jpeg
python phase_candidate.py --noisy results/extreme/cases/verification_kodim19_20262514_clipped_close/input.png --out results/my_phase
python train_jpeg_course.py prepare 0 40
python train_jpeg_course.py train 0 900
python evaluate_jpeg_course.py freeze
foreach ($i in 0..5) { foreach ($r in 0..1) { python evaluate_jpeg_course.py scene $i $r } }
python evaluate_jpeg_course.py regress 0 38
python evaluate_jpeg_course.py summary
python audit_jpeg_course.py
python plot_jpeg_experiment.py
```

[固定协议](protocol.json) · [选择记录](../selection.json) · [全部分组统计](summary.json) · [原四图回归和输出核验](release_check.json)

## 局部残留条纹与颜色误差

JPEG 适配后部分平坦区域仍有淡色条纹。新增 DSP 步骤将检测到的各分量固定在原频率与曲率上，在多个局部窗口联合拟合平面和 RGB 正余弦系数。对周期系数施加岭惩罚，将系数在窗口中心之间插值，每个像素只减去当地估计的条纹。

仍用原 20 个验证观测，在关闭修正、RGB 半强度或全强度、仅色差半强度或全强度之间选择，得到 rgb、强度 0.5。随后用九张图各两个新种子测试 Q65、4:2:0 的条纹和纯噪声，共 36 个观测。其中六个场景在上一轮 JPEG 实验已查看，补充三张为显微图、砖墙与相机照片。

| Q65 配对条件 | 观测数 | 原课程 CNN | JPEG 适配 | 加局部修正 | 局部修正均值变化 |
|---|---:|---:|---:|---:|---:|
| 有条纹 | 18 | 23.69 | 25.26 | 25.33 | +0.073 |
| 无添加条纹 | 18 | 25.23 | 25.71 | 25.73 | +0.011 |
| 新增三场景（含两类观测） | 12 | 24.88 | 25.23 | 25.31 | +0.084 |

18 个带条纹观测里，局部修正比 JPEG 适配基线提升超过 0.1 dB 的有 4 个，下降超过 0.1 dB 的有 0 个。逐案变化范围 [-0.017, +0.397] dB。18 个纯噪声对照中，DSP 共检出 2 个分量。天然全图周期纹理建议使用 --no-periodic。

在固定的六张 Q55 低噪声展示图上，逐图求 8 位亮度 RMSE 后取均值，原课程 CNN 为 14.19、JPEG 适配后为 10.42。Cb/Cr 合并 RMSE 从 5.86 变为 5.88。上一轮四张 Q75 旧图原课程 CNN 为 26.18 dB，新版为 27.38 dB。

这六张展示图的亮度误差下降，平均色差误差基本持平。现有结果支持改善 JPEG 后的总体恢复质量，颜色误差仍有单独优化的空间。实机核验时发现 OpenCV 与 Pillow 对同一 JPEG 的解码值有差别。JPEG 文件推理与实验现统一使用 Pillow，六张固定图的恢复 PNG 与评测输出逐像素一致。

![困难相位案例的同位置局部图](phase_repair.png)

统一入口按文件头识别 JPEG。PNG 等容器若保存了已知的 JPEG 解码图，可显式传 --mode jpeg。已知加噪后发生传感器式饱和截断的未压缩图用 --mode clipped，需要近邻相位复核时加 --phase-check。

```powershell
python restore_image.py --noisy results/jpeg_course/local_test/example/input.jpg --local-stripes --out results/my_jpeg_local
python evaluate_local_stripes.py select
python evaluate_local_stripes.py test 0 1 2 3 4 5 6 7 8
python evaluate_local_stripes.py summary
```

[局部幅值验证选择](../local_rule.json) · [36 个新观测汇总](../local_test/summary.json)
