# 单帧彩色周期条纹恢复的独立验证

在 48 张此前未用于本项目开发的 BSDS500 照片上，最终版本通过了预先锁定的八项判据。印花与干扰并存时，相对同一组 CourseCNN 权重，整图平均提高 1.74 dB。把秩二彩色条纹叠到印花上时，印花区域平均提高 2.08 dB。七类无干扰对照共 336 次，周期滤波器零触发。[冻结协议](results/exp9/protocol.json) · [逐图结果](results/exp9/confirmation.json) · [预选示例与逐图差值](results/exp9/confirmation.png)

两套公开实拍数据上的独立检验缩小了这个结论的适用范围。保留大尺度色调并选择性启用 CNN 后，留出集上相对原图平均提高 0.104 dB 和 0.043 dB。五项预设判据通过三项，周期滤波相对同配置 CNN 的增益区间仍包含零。[跨设备实拍确认](results/exp11/guarded_confirmation.json)

随后对已评过的 206 张拍摄做上下文诊断，发现小裁剪显著低估 ESDNet：相同视频评分位置改用官方边界处理的全帧输入，平均提高 1.428 dB；课程 CNN 扩大上下文的收益不足 0.006 dB。历史表格仍可复现，但其外部方法排名只适用于 256 像素独立输入。保留原图大尺度色调也不是跨数据通用改进。[上下文完整核验](results/exp12/integrity.json) · [差值图](results/exp12/context_effects.png)

进一步加入简单平滑对照后，课程 CNN 在 DCID 上落后固定 RGB 平滑 0.360 dB。把冻结 ESDNet 的修正限制到色差方向，在两套既有数据上相对原图分别提高 0.258 和 0.155 dB，纹理区 PSNR 与 SSIM 也提高；这是值得进入新数据检验的候选。它仍有亮度梯度损伤，视频收益也未达到此前 0.20 dB 的目标，更没有证明本项目周期滤波的独立贡献。[固定平滑对照](results/exp13/controls.json) · [色差消融](results/exp14/projection.json)

随后在 76 张经历史内容去重的新拍摄上检验了这个色差候选。DCID 的增益复现为 +0.259 dB，UHDM 为 +0.092 dB，后者的 95% 区间上界仅 +0.120 dB。八项预设性能判据通过七项，总体确认失败。在 UHDM 上，相同输入范围的原版 ESDNet 比色差候选高 4.431 dB。[新场景结果与失败分析](results/exp15/README.md)

## 方法和适用条件

算法从单张 RGB 图像估计每个振荡分量的频率、相位和局部幅值。它检查同一振荡在奇数、偶数周期之间能否互相预测，并检查该振荡离开一块颜色近似平面的材质后是否仍然存在。局部拟合得到的两个频率若几乎重合，还要检查它们在图像分区中的相位是否重复。通过检查的分量按各自的幅值扣除，然后交给冻结的 CNN。推理只读取观测图，实验专用的条纹模板和区域掩码用于评分。[推理实现](src/structured_rank2.py) · [跨周期检查](src/cycle_validation.py)

研究贡献应聚焦于在变频彩色条纹和原生纹理共存时，如何逐分量作出可检验的扣除决定。跨图块观察重复频率已有明确先例。Sur 与 Grédiac 使用图块功率谱统计识别准周期噪声。当前工作的区别在于拟合空间变化的彩色相位，并检验每个候选分量在不同周期和不同材质上的预测能力。[原论文](https://members.loria.fr/FSur/articles/sur15automated.pdf) · [作者实现](https://members.loria.fr/FSur/software/ARPENOS/)

## 确认结果

每张照片取一个 256 × 256 裁剪，测 15 种条件，共 720 个观测。Berkeley 原始 train 和 test 目录各提供 24 张，在本项目中均只用于本轮评估。以文件 SHA-256 和感知哈希对照 711 个历史身份去重，并排除整图翻转或旋转后仍很接近的候选。底图和合成随机种子均在评分前固定。表中区间为按来源分层、以照片为单位进行 5,000 次配对重采样得到的 95% 区间。[数据来源](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) · [选图与合成](experiments/exp9_data.py)

| 条件与评分范围 | 对照 | 平均 PSNR 差值 | 95% 区间 |
|---|---|---:|---:|
| 印花与条纹混合，整图 | 相同 CNN | +1.738 dB | [1.366, 2.132] |
| 局部条纹，受影响区域 | 相同 CNN | +1.231 dB | [0.950, 1.532] |
| 局部条纹，整图 | 相同 CNN | +0.566 dB | [0.419, 0.739] |
| 秩二条纹叠加印花，印花区域 | 相同 CNN | +2.079 dB | [1.721, 2.461] |
| 三阶恒幅条纹，整图 | Exp4 区域幅值法 | 0.000 dB | [0.000, 0.000] |
| 三阶变幅条纹，整图 | Exp4 区域幅值法 | +0.123 dB | [0.000, 0.369] |
| 压低底图反差后的恒幅条纹，整图 | Exp4 区域幅值法 | 0.000 dB | [0.000, 0.000] |
| 压低底图反差后的变幅条纹，整图 | Exp4 区域幅值法 | +0.162 dB | [0.000, 0.487] |

四项三阶条纹比较的非劣界值为 −0.20 dB。印花叠加秩二条纹时，用两个已知信号联合回归，干扰残余系数相对 CNN 平均降低 0.344，印花幅值的绝对误差平均增加 0.011，95% 区间为 [0.007, 0.017]，低于事先规定的 0.10 上限。零触发指周期滤波器没有额外处理，CNN 本身仍会改变干净图像。七组对照共享这 48 张底图。[完整分组指标](results/exp9/confirmation.json)

混合组有 42 张整图改善、4 张持平、2 张下降。最差的整图下降 0.87 dB，印花区域最大降幅为 3.62 dB，对应 `test/281017.jpg`。这张图上的外加条纹和圆形印花都有相近走向，恢复时连圆内应保留的斜纹也被削弱。前一轮构造过观测像素完全相同、目标分别要求保留和移除波纹的对照。单张图像本身无法区分这两种意图。[最差区域四图对照](results/exp9/worst_mixed.png) · [同观测双目标实验](results/exp5/failure_audit.json)

### 外部方法同图比较

在同一批 48 张照片上，沿用上轮的八种条件和作者基线参数，补做了 384 个观测的次要比较。ARPENOS 1.2 逐 RGB 通道运行，图块大小为 128，关闭可选的 TV 正则，后接同一组 CourseCNN 权重。批处理版去掉绘图和控制台输出，首个通道与作者完整函数的最大像素差低于 10⁻¹⁰。部分通道的鲁棒回归达到作者程序的迭代上限，全部观测均有有限值并计入结果。[外部对照协议](results/exp9/external_protocol.json) · [逐图对照](results/exp9/external.json)

| 整图 PSNR 差值，相对 ARPENOS 加相同 CNN | 均值 | 95% 区间 |
|---|---:|---:|
| 印花与条纹混合 | +1.740 dB | [1.387, 2.094] |
| 局部条纹 | +0.374 dB | [0.168, 0.613] |
| 秩二条纹叠加印花 | +1.982 dB | [1.756, 2.217] |
| 三阶恒幅条纹 | +0.484 dB | [−0.329, 1.280] |
| 三阶变幅条纹 | −0.031 dB | [−0.816, 0.725] |

两种三阶条件与 ARPENOS 的差值区间均跨零。作为跨任务对照，使用 UHDM 原始权重的 ESDNet 在合成混合条件下落后本方法 11.18 dB。在下文的真实拍屏上，优势转向 ESDNet。[外部对照数据](results/exp9/external.json) · [实拍复核](results/exp9/replay.json)

## 失败怎样改变了算法

| 轮次 | 暴露的问题 | 最终版本的回放 |
|---|---|---|
| Exp6 | 一个弱候选使整图放弃可靠的秩二拟合，两类三阶条件未通过 | 改为逐分量决定，并保留各自拟合的区域幅值 |
| Exp7 | 局部印花图上的两个低频误判使整图下降 1.60 dB | 该图回到 0.00 dB，同一底图加入真条纹后整图提高 0.92 dB |
| Exp8 | 低反差的咖啡图漏掉真实条纹，恒幅和变幅分别落后 Exp4 7.24 和 6.20 dB | 两种条件均恢复到 Exp4 水平。另一张雾路图的变幅条件仍落后 0.97 dB |
| Exp8 交叉复核 | 最初照片来源与矩形、圆形区域交替顺序耦合。交换每对照片的干扰后，一张起钉器照片上的原生纹理损失 4.07 dB | 无干扰时回到 0.00 dB，同图加入干扰后提高 2.23 dB |

这些回放用于查错。独立确认采用后来锁定的 BSDS500 照片及新生成的条纹。此前一次探索性运行没有记录进程实际加载的源码指纹，确认结果均有独立的文件和权重校验。[Exp6](results/exp6/confirmation.json) · [Exp7](results/exp7/confirmation.json) · [Exp8](results/exp8/confirmation.json) · [交换区域后的复核](results/exp8/mask_crossover.json) · [最终版本回放](results/exp9/replay.json)

## 真实拍屏与投稿判断

在以前评过的 21 个 UHDM 实拍场景上，每个场景取两个原生 256 × 256 裁剪，先在场景内平均。最终方法为 17.288 dB，单用同一 CNN 为 17.280 dB，差值 +0.008 dB，95% 区间为 [−0.034, 0.059]。原版 ESDNet 为 24.115 dB。在它前面增加本方法得到 23.903 dB，差值为 −0.212 dB，区间为 [−0.537, 0.000]。这些是同裁剪复核结果。[实拍逐场景记录](results/exp9/replay.json) · [UHDM 与 ESDNet 原论文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/4080_ECCV_2022_paper.php)

### Exp10 跨设备实拍

冻结 Exp9 后，在 DCID 的 72 对主摄照片和 VDMoiré 的 24 个视频片段上做了单帧测试。后者每个片段由两套设备分别拍摄，共 48 对帧，两套参考帧的画面匹配均通过检查。每张拍摄取两个原生 256 × 256 裁剪，先在同一拍摄内平均，两套视频设备共用片段编号做配对重采样。两组结果都没有达到事前设定的相对同一 CNN 提高 0.20 dB 的门槛。[DCID 协议](results/exp10/protocol.json) · [VDMoiré 协议](results/exp10/vdmoire_protocol.json) · [逐设备差值图](results/exp10/device_results.png)

| 实拍来源 | 拍摄原图 | 仅周期滤波 | 同一 CNN | Exp9 | 原版 ESDNet | Exp9 减 CNN 的 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| DCID，六个发布组 | 21.463 | 21.550 | 21.104 | 21.182 | 20.187 | +0.078 [0.039, 0.121] |
| VDMoiré，两套实名设备 | 20.604 | 20.616 | 19.930 | 19.940 | 19.533 | +0.010 [0.000, 0.023] |

表中均为相同裁剪上的 RGB PSNR，单位为 dB。DCID 采用 iPhone 14 Pro、华为 P40、小米 14 的原始分组，论文确认三款手机各自拍摄三种屏幕，目录后缀与具体屏幕型号的映射仍待核实。VDMoiré 明确给出 iPhone XR 配 MacBook Pro、TCL 20 Pro 配 Huipu v270。ESDNet 使用原始 UHDM 权重。在 DCID 上，Exp9 相对 ESDNet 的 PSNR 提高 0.995 dB，结构相似度 SSIM 则从 0.832 降到 0.752。两项指标对模型的排序不同。[DCID 原论文](https://arxiv.org/html/2506.08361v1) · [VDMoiré 作者说明](https://daipengwa.github.io/VDmoire_ProjectPage/) · [DCID 逐图记录](results/exp10/confirmation.json) · [VDMoiré 逐图记录](results/exp10/vdmoire_confirmation.json)

周期滤波在两套数据上分别触发 13/144 和 4/96 次。DCID 的 iPhone 第一组、小米两组均为零次。在参考图纹理较强的区域，Exp9 相对 CNN 的 PSNR 差值为 +0.054 dB 和 +0.010 dB。两套数据均通过预定的纹理非劣界值 −0.20 dB。纹理掩码由参考图的局部梯度生成，原生印花的语义和幅值仍缺少直接标注。只计入配准检查合格的裁剪后，DCID 的相对 CNN 差值为 +0.076 dB，VDMoiré 的差值为 +0.010 dB。[DCID 纹理与配准结果](results/exp10/confirmation.json) · [VDMoiré 纹理与配准结果](results/exp10/vdmoire_confirmation.json)

投稿主张应聚焦于受控周期条纹与原生纹理共存时的逐分量恢复。要进一步声称跨设备保留印花，仍需采集带已知图案和幅值的显示源图，记录屏幕、相机、距离和姿态，按相机与屏幕组合留出测试设备，分别测干扰残余和图案保真度。本轮保留了 DCID 的三个完整发布组和 VDMoiré 的其余 19 个测试片段。

### 色调损失的消融

在同一批 Exp10 图像上，只让 CNN 修正局部细节，并用项目已有的 `preserve_tone` 恢复其输入的大尺度色调，固定高斯尺度为 8 像素。相对原始 Exp9，这个改动在 DCID 上提高 1.686 dB，在 VDMoiré 上提高 0.631 dB。给纯 CNN 加同样的处理也分别提高 1.662 和 0.633 dB，大部分收益来自色调处理。相对拍摄原图，改动后在 DCID 上提高 1.405 dB [1.203, 1.616]，在 VDMoiré 上为 −0.033 dB [−0.076, 0.011]。后者的参考纹理区仍损失 0.095 dB [−0.170, −0.022]。这个始终启用 CNN 的方案未通过进入独立确认的开发判据。[预设消融](results/exp10/tone_pilot_protocol.json) · [完整数据](results/exp10/tone_pilot.json)

## Exp11 选择性启用 CNN 的独立实拍验证

新版本先运行 Exp9 的周期滤波，再从输入裁剪中测量亮度变化较缓区域的高频彩色细节。数值达到锁定阈值才让 CNN 处理，并保留滤波结果的大尺度色调。各对照使用相同的原生 256 × 256 裁剪。最重要的消融使用相同的 CNN、色调处理和启用决定，只移除周期滤波。[选择性推理](src/real_screen.py) · [实验设计](results/exp11/design.json)

首轮开发准则和逐手机留出的开发复核都选出零阈值，等同于始终开启 CNN。看到开发集结果后，增加了每个设备组的整图和纹理区 PSNR 均不得平均下降的选取条件。在原有网格中选出阈值 1.0，单位为 8 位颜色值。此次修改发生在获取留出样本之前，全部开发记录及两条规则均已保存。[开发扫描与分组复核](results/exp11/development.json) · [修改后的冻结规则](results/exp11/guarded_design.json)

留出集包括 DCID 每款手机此前未评的第 3 组，各 16 对，合计 48 对，以及 VDMoiré 其余 19 个视频片段在两套设备上的 38 对帧。共 172 个裁剪。开发与确认材料的参考图经缩略图及特征几何匹配检查，未检出重复。视频两套设备共享片段编号进行重采样。表中为相对未处理拍摄图的 PSNR 差值，括号为按输入来源配对重采样的 95% 区间。[样本与来源](results/exp11/sources.json) · [确认分组](results/exp11/protocol.json)

| 单帧方案 | DCID，48 张拍摄 | VDMoiré，19 个片段各拍两次 |
|---|---:|---:|
| 原始 Exp9 | −0.346 dB | −0.827 dB |
| 始终开启 CNN，保留大尺度色调 | +1.069 [0.752, 1.418] dB | −0.064 [−0.139, 0.023] dB |
| 依输入决定是否开启 CNN | +0.104 [0.008, 0.228] dB | +0.043 [0.000, 0.114] dB |

选择性方案通过五项判据中的三项，即视频画质、参考纹理区非劣效和 SSIM 非劣效。DCID 画质差值的下界没有越过 +0.20 dB。与同样选择和保色的 CNN 对照比较，周期滤波的增益为 DCID +0.025 dB [0.000, 0.084]、VDMoiré +0.042 dB [0.000, 0.114]，未建立独立优势。DCID 有 1/96 个裁剪触发周期滤波，VDMoiré 有 3/76 个触发。仅计配准检查合格的裁剪，选择性方案相对原图的差值分别为 +0.114 和 +0.043 dB。[原准则逐图数据](results/exp11/confirmation.json) · [选择性方案逐图数据](results/exp11/guarded_confirmation.json)

选择性方案分别开启 CNN 7/96 次和 1/76 次。事后逐裁剪复核发现，DCID 跳过的 89 个裁剪中，有 64 个若在同一滤波结果上开启保色 CNN，可额外提高超过 0.20 dB。VDMoiré 跳过的 75 个裁剪中，18 个若开启会损失超过 0.20 dB，获益超过 0.20 dB 的为零。这个输入统计量在两个采集环境中不能稳定预报 CNN 收益。当前证据支持跨设备的失败分析，通用实拍去莫尔纹的投稿主张仍缺证据。[漏用与误用统计](results/exp11/verification.json)

为直接测量原生纹样损伤，已制作一对 1920 × 1080 显示源图，包含五块具有已知方向、周期和 RGB 幅值的纹样及一块空白对照。两张源图在印花掩码外逐像素相同，四角定位标记均已通过检测。实拍时在同一机位锁定曝光、白平衡和焦点，按屏幕原生像素依次显示两张图，并记录手机、屏幕、距离和角度。采集后的局部配准误差仍需实测。[带印花源图](results/exp11/capture_target/with_print.png) · [无印花源图](results/exp11/capture_target/without_print.png) · [印花掩码](results/exp11/capture_target/print_mask.png) · [像素参数](results/exp11/capture_target/target.json)

## Exp12 输入范围与噪声估计诊断

本轮复用 Exp10、Exp11 已评过的全部 206 张拍摄：DCID 的 120 张照片，以及 VDMoiré 的 43 个片段在两套设备上的 86 帧。每张沿用两个原生 256 × 256 评分区域，共 412 个区域。将模型输入扩大为 512 × 512，但评分位置不变；视频另做原生 1280 × 720 全帧推理。权重保持冻结。这是对既有测试数据的诊断，不能作为新方法的独立确认。[冻结协议](results/exp12/protocol.json) · [逐图结果](results/exp12/audit.json)

| 输入条件变化，评分像素相同 | DCID PSNR 差值及 95% 区间 | VDMoiré PSNR 差值及 95% 区间 |
|---|---:|---:|
| 课程 CNN：256 → 512，固定原裁剪噪声估计 | +0.0054 [0.0043, 0.0065] | +0.0004 [−0.0001, 0.0009] |
| 课程 CNN：进一步在 512 输入上重估噪声 | −0.0055 [−0.0100, −0.0017] | +0.0003 [−0.0006, 0.0015] |
| ESDNet：256 → 512 | +0.386 [0.080, 0.717] | +0.882 [0.434, 1.303] |
| ESDNet：256 → 官方边界处理的全帧输入 | 未测 DCID 全帧 | +1.428 [0.903, 1.958] |

均值先在拍摄内平均两个区域，再按参考场景及发布组平均；视频设备共享片段编号做 5,000 次配对重采样。扩大上下文的 ESDNet 在两套数据上均达到预先固定的“均值至少 0.20 dB 且区间下界大于零”判据，CNN 上下文和噪声重估均未达到。固定噪声估计后，CNN 距裁剪边缘超过 8 像素的预测逐像素不变，中心区域 PSNR 差为零。ESDNet 的 DCID 发布组中仍有三组平均下降，不能把总体正收益理解成每个设备都受益。[完整指标与分组](results/exp12/audit.json)

初始协议明确使用镜像填充；复核作者实现后，在查看全帧视频结果前另行锁定作者的 RGB 常量填充对照，保留原协议与原结果。官方填充比镜像填充高 0.131 dB [0.030, 0.236]。官方全帧 ESDNet 为 21.096 dB，相对原图高 0.508 dB [0.013, 1.021]，但 iPhone 与 TCL 的组内差值分别为 −1.340 和 +2.356 dB。把片段编号前缀合并为八个更粗的簇后，差值为 +0.683 dB [−0.052, 1.551]，区间跨零。相对原图，其纹理区 PSNR 为 −0.321 dB [−0.767, 0.144]，SSIM 为 −0.0245 [−0.0386, −0.0087]。因此仍缺乏稳定的跨设备、保纹理优势。[官方填充协议](results/exp12/official_padding_protocol.json) · [全帧结果与敏感性分析](results/exp12/official_padding.json) · [作者实现](https://github.com/CVMI-Lab/UHDM/blob/fa70a92d3d4f35d5c4e3fa7a54e3b2e5b995f1cd/utils/common.py)

同样固定为 512 输入并保留大尺度色调时，课程 CNN 相对原图的差值在 DCID 为 +1.214 dB [1.050, 1.389]，在视频为 −0.068 dB [−0.099, −0.037]；ESDNet 分别为 +2.143 dB [1.848, 2.430] 和 −0.419 dB [−0.570, −0.275]。对官方全帧 ESDNet 强制保色，会损失 0.869 dB [−1.342, −0.431]。视频上的低频误差原本被 ESDNet 部分校正，恢复输入的大尺度色调会抵消这些修正。该证据支持分别检查低频色调与高频纹理，不能将“保色”包装为通用方法贡献。

所有 64 个冻结依赖、412 个源文件、206 个逐图缓存及 86 个官方全帧结果均通过核验。1,064 个已归档的输入、CNN 或 ESDNet 评分差值全部为零。中断恢复时还对两套数据各复算一张，全部指标与旧缓存一致。[完整性记录](results/exp12/integrity.json) · [运行环境与恢复检查](results/exp12/resume_environment.json)

## Exp13 与固定平滑对照比较

继续在相同的 206 张拍摄上增加四个无训练对照：RGB 高斯平滑以及零 RGB 均值的色差平滑，尺度均固定为 1 和 2 像素。每种修正都使用与模型相同的 512 像素输入、尺度 8 的大尺度保色处理和原生 256 像素评分区域。所有尺度在执行前锁定，四种结果全部报告，没有按照片挑选最佳参数。该实验仍是复用数据的诊断。[冻结协议](results/exp13/protocol.json) · [全部结果](results/exp13/controls.json) · [比较图](results/exp13/simple_controls.png)

| 保色方案，相对原图的 PSNR 差值 | DCID，均值及 95% 区间 | VDMoiré，均值及 95% 区间 |
|---|---:|---:|
| RGB 平滑，σ=1 | +1.573 [1.392, 1.767] | −0.198 [−0.257, −0.143] |
| RGB 平滑，σ=2 | +1.562 [1.365, 1.775] | −0.803 [−0.965, −0.646] |
| 色差平滑，σ=1 | +0.019 [0.017, 0.022] | +0.015 [0.013, 0.018] |
| 色差平滑，σ=2 | +0.047 [0.039, 0.055] | +0.043 [0.034, 0.051] |
| 课程 CNN | +1.214 [1.050, 1.389] | −0.068 [−0.099, −0.037] |
| ESDNet | +2.143 [1.848, 2.430] | −0.419 [−0.570, −0.275] |

课程 CNN 在 DCID 的九个发布组中，其平均 PSNR 均低于 σ=1 RGB 平滑；总体落后 0.360 dB [0.294, 0.433]，纹理区域落后 0.682 dB [0.569, 0.800]。只计配准检查合格的区域，仍落后 0.392 dB [0.312, 0.470]。因此，课程 CNN 的保色后增益不能单独证明针对莫尔纹的恢复能力。ESDNet 保色方案超过该简单对照 0.570 dB [0.329, 0.772]，但纹理区域差值为 +0.277 dB [−0.007, 0.535]，纹理收益仍不确定。

视频上，RGB 平滑和两种网络保色修正均损失 PSNR 与纹理保真度。色差平滑的收益很小，但两种尺度在两套数据上的 PSNR、参考纹理区 PSNR 和 SSIM 均为正。σ=2 在视频纹理区提高 0.036 dB [0.026, 0.046]，同时加权亮度梯度误差增加 0.0045 [0.0014, 0.0077]。这里的色差按 RGB 算术均值定义，不等于完全保持视觉亮度，也不能据此声称原生纹样无损。

这些结果提示把“亮度细节改动”和“色差改动”拆开验证。Exp14 据此预先固定两种网络的色差投影消融，沿用同一批已观察数据，只判断是否值得进入新数据确认。Exp13 的所有参考分数与原记录一致，全部源文件及缓存通过核验。[检查记录](results/exp13/verification.json)

## Exp14 将网络修正限制到色差方向

Exp13 提示 RGB 细节修改可能造成视频纹理损伤。本轮对两种冻结网络分别做同一个无参数投影：令网络残差为 r，使用 r 减去逐像素 RGB 算术均值，再去除该色差修正的尺度 8 高斯低频分量，最后叠回输入并限制到合法颜色范围。继续使用同一批 206 张已评照片、512 像素上下文及 412 个评分区域，不重新训练，也不按设备选择分支。[锁定设计](results/exp14/protocol.json) · [实现](experiments/exp14_chroma_projection.py) · [完整结果](results/exp14/projection.json) · [对比图](results/exp14/chroma_projection.png)

| 相对输入的差值 | DCID，均值及 95% 区间 | VDMoiré，均值及 95% 区间 |
|---|---:|---:|
| 课程 CNN，仅色差：PSNR | +0.043 [0.034, 0.053] dB | +0.036 [0.025, 0.047] dB |
| ESDNet，仅色差：PSNR | +0.258 [0.223, 0.295] dB | +0.155 [0.119, 0.197] dB |
| ESDNet，仅色差：纹理区 PSNR | +0.204 [0.165, 0.243] dB | +0.105 [0.080, 0.130] dB |
| ESDNet，仅色差：SSIM | +0.0065 [0.0053, 0.0077] | +0.0125 [0.0086, 0.0169] |
| ESDNet，仅色差：纹理梯度误差，越低越好 | +0.0332 [0.0155, 0.0520] | +0.0388 [0.0281, 0.0507] |

ESDNet 色差方案相对固定 σ=2 色差平滑，PSNR 仍分别高 0.212 dB [0.182, 0.242] 和 0.113 dB [0.080, 0.151]。DCID 九个发布组的平均差值都为正；两套视频设备相对原图分别为 +0.272 和 +0.038 dB。视频按八个编号前缀簇做敏感性分析后，差值为 +0.160 dB [0.106, 0.209]。但相对完整 RGB 保色 ESDNet，限制色差使 DCID 损失 1.884 dB，同时使视频恢复 0.574 dB。这是跨环境的保守折中，并非全面超过原模型。

本轮事前固定的是进入后续确认的**开发筛查**：两套数据各自相对原图至少 +0.10 dB 且区间下界大于零，纹理区下界不低于 −0.05 dB，SSIM 下界不低于 −0.002，并在 PSNR 上超过 σ=2 色差平滑。ESDNet 色差方案通过八项筛查，课程 CNN 色差方案未通过收益与简单对照两项。该规则在 Exp13 之后制定，不能替代 Exp10、Exp11 的独立确认，也不能掩盖视频收益仍低于此前 +0.20 dB 的目标。

该投影保持的是颜色截断前的 RGB 算术均值，不是加权亮度。实测加权亮度梯度误差仍小幅上升；ESDNet 每个 512 输入的颜色通道截断比例平均为 0.664%，最大为 12.855%，极端位置截断后 RGB 均值变化可达 0.0826（0–1 标度）。因此不应写成“严格保亮度”或“纹样无损”。本轮重新计算的 824 个原模型对照区域，其全部评分与已有结果完全一致，全部输入与逐图缓存也通过核验。[筛查与截断统计](results/exp14/verification.json)

## 接下来的研究优先级

Exp20–21 将已知纹样采集扩展为两张空白图夹一张带纹样图。模拟慢速漂移时，按曝光时刻插值将保留率平均误差从 4.41 降到 0.91 个百分点。只在中间曝光出现的全图跳相会被端点检查漏掉，同帧侧边检查在另一组相位上找到了 6/6 个大误差，同时误报 2 次。仅在面板内突变时，两种检查都有盲区。实际物理标靶尚未拍摄。[执行与采集文档](EXECUTION.md) · [三帧校准](results/exp20/README.md) · [局部反例](results/exp21/README.md)

Exp17 已完成成对标靶评分与数字校准，支持在不同投影视角下检测局部错位，并逐通道报告纹样幅值、相位和空白区域残差。干扰与设计纹样同频同向时，原周期滤波在八个全局相位下均损伤了红绿斜纹，最差通道仅保留 18.26%。Exp18 的外围幅值估计将最差保留率提高到 42.08%，但在旧 DCID 区域上比原滤波低 0.152 dB。Exp19 进一步从外圈估计频率，在 40 个实拍开发区域全部回退。一个可同时解释为图案或干扰的相同观测，按图案目标评分时几乎被整个删去。三轮均未新增已知纹样的实拍对，当前应优先补齐物理测量。[拍摄与评分](results/exp17/README.md) · [外围幅值比较](results/exp18/README.md) · [频率诊断与反例](results/exp19/README.md)

1. **依据新场景结果收窄主张。** Exp15 的 53 张 DCID 和 23 张 UHDM 拍摄都满足样本要求。相对输入的增益为 +0.259 [0.215, 0.307] 和 +0.092 [0.067, 0.120] dB。两套数据均超过固定色差平滑，纹理区 PSNR 和 SSIM 均有改善。UHDM 未通过 +0.20 dB 的主判据，增大输入范围也没有实质改变候选收益。DCID 的纹理亮度梯度误差上升，在配准合格区域上增益的区间下界降至 +0.179 dB。研究结论应保留这些适用条件。[全部分组、判据和示例](results/exp15/README.md)
2. **补齐真正的亮度与纹样保持证据。** 当前 RGB 均值投影及颜色截断不提供严格亮度保证。应单独研究加权亮度约束与合法颜色范围的兼容性，并用已经准备好的已知纹样显示源图，实测干扰削弱和原图案幅值损伤。
3. **依据同条件开关实验界定周期滤波的贡献。** Exp16 在旧开发数据上固定原始输入锚点、模型、颜色约束与评分位置，仅切换网络前的周期滤波。40 张中有 7 张输入发生变化。最终候选增益在 DCID 为 +0.00330 [−0.00060, 0.00966] dB，在视频为 +0.00029 [0.00000, 0.00072] dB。滤波单独作用于 DCID 时有 +0.176 dB 的初步收益，串联原版网络后还观察到个别视频帧下降 6.03 dB。针对实拍，应优先验证哪些周期信号被削弱、哪些原生纹样被误伤。现有合成结果仍是周期方法贡献的主要依据。[同条件消融与失败样本](results/exp16/README.md)

文献复核进一步限定了创新表述：MBCNN 已区分纹理与颜色恢复，DSDNet 已显式解耦亮度和色度表示。当前后处理公式的完整新颖性尚未建立，不能仅凭颜色分解主张首次提出。[原始论文与创新边界核查](NOVELTY_AUDIT.md)

## 本机复现

在项目根目录的 PowerShell 中执行。第一条推理命令使用已有示例，输出图和推理记录写入指定目录，实验记录保存了输出像素的 SHA-256 供核对。

```powershell
$pythonDSP = 'D:\RuanJianKaiFa\Anaconda\envs\pytorch-cuda\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:USE_PYTORCH_KERNEL_CACHE = '0'
& $pythonDSP -m paper_v3.restore_periodic --noisy paper_v3/results/exp9/example/observed.png --out results/my_periodic
& $pythonDSP -m paper_v3.experiments.exp9_confirmation run
```

完整确认使用 `data/exp9_bsds` 中的 48 张已选照片。重建清单时可用 `exp9_confirmation freeze --archive <BSR_bsds500.tgz>`，还需本机历史图库以复核去重。示例输入、纯 CNN 输出、最终输出及参考图均可直接查看。[输入](results/exp9/example/observed.png) · [纯 CNN](results/exp9/example/cnn.png) · [最终输出](results/exp9/example/restored.png) · [参考图](results/exp9/example/target.png)

本机已保存 Exp10 的固定样本和协议。下列命令重跑两项实拍比较。换机时可先从作者的数据源恢复协议选定的图片。[DCID 样本下载](experiments/exp10_dcid_data.py) · [VDMoiré 帧提取](experiments/exp10_vdmoire_data.py)

```powershell
& $pythonDSP -m paper_v3.experiments.exp10_dcid run
& $pythonDSP -m paper_v3.experiments.exp10_vdmoire run
```

Exp11 提供独立裁剪入口。默认取原图中心，`--xy X Y` 可指定左上角。保存在实验目录中的启用 CNN 和跳过 CNN 两个示例已逐像素复核。下列第一条命令复现启用示例，后两条重算留出结果。[启用示例](results/exp11/example/restored.png) · [跳过示例](results/exp11/bypass_example/restored.png) · [像素校验](results/exp11/verification.json)

```powershell
& $pythonDSP -m paper_v3.restore_real_crop --input data/exp10_dcid/test/iphone_3/0038_m.jpg --out results/my_real_crop
& $pythonDSP -m paper_v3.experiments.exp11_screen_transfer run
& $pythonDSP -m paper_v3.experiments.exp11_guarded_confirmation evaluate
```

Exp12 会复用已保存的逐图结果；核验命令重新检查全部数据、权重、源码和历史评分。生成图表前必须先完成完整性核验。环境需要能够读取本机已有的 Python 用户依赖，其实际路径记录在 `resume_environment.json` 中。

```powershell
& $pythonDSP -m paper_v3.experiments.exp12_context_audit run
& $pythonDSP -m paper_v3.experiments.exp12_official_padding run
& $pythonDSP -m paper_v3.experiments.exp12_validate
& $pythonDSP -m paper_v3.experiments.exp12_report
```

Exp13 的四种参数已锁定，可重跑固定对照并生成图表。

```powershell
& $pythonDSP -m paper_v3.experiments.exp13_simple_controls run
& $pythonDSP -m paper_v3.experiments.exp13_report
```

Exp14 同样保留逐图缓存；报告会核验原模型对照、输入文件和全部投影结果。

```powershell
& $pythonDSP -m paper_v3.experiments.exp14_chroma_projection run
& $pythonDSP -m paper_v3.experiments.exp14_report
```

另提供固定的色差候选推理入口。它默认返回中心 256 像素区域，读取周围 512 像素上下文；`--xy X Y` 可指定输出区域左上角。结果包含观察图、恢复图、浮点预测和来源记录。该入口在 DCID 与 VDMoiré 各一张旧样本上精确复现全部实验指标与像素散列，仍作为实验候选提供，不表示整图恢复或跨设备确认已完成。[入口](restore_chroma_crop.py) · [核验记录](results/exp14/entry_verification.json)

```powershell
& $pythonDSP -m paper_v3.restore_chroma_crop --input data/exp10_dcid/test/iphone_1/0109_m.jpg --out results/my_chroma_crop
```
