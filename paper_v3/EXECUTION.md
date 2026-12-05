# 项目执行记录与复现入口

截至 2026-12-04，已完成 Exp23。独立周期滤波在 76 张公开拍屏照片上有小幅平均收益，全部 152 个对应的原始参考图区域保持原样。对这些参考图叠加同一彩条后，中央纹样的保留程度强烈依赖条纹是否延伸到外围。已知纹样的实拍标靶目前为 **0 组**，已有三帧采集和评分流程。[研究总结](RESEARCH_SUMMARY.md) · [创新边界](NOVELTY_AUDIT.md)

| 阶段 | 执行内容 | 结果或当前决定 |
|---|---|---|
| Exp1–9 | 周期分量检测、幅值拟合、印花负对照和 48 张留出底图 | 合成混合条纹相对相同 CNN 提高 1.738 dB。[确认结果](results/exp9/confirmation.json) |
| Exp10–14 | 真实拍屏、不同设备、网络输入范围、简单平滑与色差投影 | 揭示小裁剪对原版模型的影响。色差候选在旧数据通过开发筛查。[完整性记录](results/exp12/integrity.json) |
| Exp15–16 | 76 张新拍摄的候选确认，40 个旧区域的周期滤波开关对照 | 新场景通过 7/8 项，UHDM 收益低于目标。串联色差候选时周期滤波仅增加 0.0033 / 0.0003 dB。[新场景](results/exp15/README.md) · [开关消融](results/exp16/README.md) |
| Exp17–19 | 标靶幅相测量、同频失效、外围估计与同观测反例 | 定位到真纹样被删的具体情形；两种开发版本均未替换默认方法。[标靶](results/exp17/README.md) · [幅值](results/exp18/README.md) · [频率](results/exp19/README.md) |
| Exp20–21 | 空白前后两次曝光的时间插值，以及同帧侧边检查 | 缓慢漂移的误差降低；只发生在面板内的瞬时变化仍可漏检。[三帧结果](results/exp20/README.md) · [侧边诊断](results/exp21/README.md) |
| Exp22 | 在 Exp15 的全部 76 张照片、152 个区域复测滤波开关，并对触发的 20 个区域逐步检查网络输出 | 接色差网络后平均增益为 +0.00905 / +0.00202 dB，区间均覆盖零。色差投影最终保留了开关引起的原版网络输出差异能量的 3.38% / 1.83%（DCID / UHDM）。[逐项结果和复算命令](results/exp22/README.md) |
| Exp23 | 在配对的 152 个参考图位置检验原图保真，并保持中央像素相同改变彩条覆盖范围 | 原始参考图 0/152 处改动。局部彩条全部保留，全域彩条在 DCID / UHDM 的平均保留系数为 4.99% / 7.33%。[逐图结果、区间与复算命令](results/exp23/README.md) |
| 公开频闪与四类仿真 · 2026-12-05 | 下载并处理 Bricker 与 RIFLE 各 40 组，生成 40 组仿真并保存逐图对照 | 80 组实拍中 79 组回退、1 组退步。仿真 36/40 组提高 PSNR，等距彩条平均 +7.10 dB。[数据来源、失败图定位与复现命令](results/stripe_gallery/README.md) |
| 条纹图库多指标复核 | 补算 RGB SSIM、ΔE00 和亮度梯度误差，按已知仿真参数量化残纹 | 40 组仿真平均 +4.89 dB、SSIM +0.1727，梯度误差有 17 组上升。类莫尔纹主、次分量平均残留分别为 4.8% 和 89.2%。[统计图与复算命令](results/stripe_gallery/metrics/README.md) |

## 使用仓库中的数字样例

在项目根目录用原生 Windows PowerShell 运行。后续研究的已测环境是 Python 3.11.15、PyTorch 2.5.1 + CUDA 12.1，并使用带 ArUco 的 OpenCV，环境详情见[环境记录](results/env_manifest.json)。将第一行替换为本机已安装的兼容解释器。单个样例使用仓库自带的合成图。大规模公开照片及下载型模型按相应实验的清单恢复，旧课程附件入口见[主说明](../README.md)。旧附件与后续新采集的数据批次分别管理。

```powershell
$py = 'D:\RuanJianKaiFa\Anaconda\envs\pytorch-cuda\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:USE_PYTORCH_KERNEL_CACHE = '0'
$src = 'paper_v3/results/exp20/synthetic'
& $py -m paper_v3.measure_capture_bracket --before "$src/before.png" --printed "$src/printed.png" --after "$src/after.png" --times 0 1 2 --origin synthetic --setup "慢速漂移校准" --out results/my_bracket/triple.json
& $py -m paper_v3.check_capture_drift --bracket results/my_bracket/triple.json --out results/my_bracket/side_check.json
```

两个入口均要求新输出路径。第二条读取第一条记录的本机路径和源图散列。若要在另一台机器复核，请在新位置先执行第一条。报告中的历史绝对路径仅用于记录原运行环境。完整复算使用 `python -m paper_v3.experiments.exp20_bracket_drift`，再运行 `python -m paper_v3.experiments.exp21_side_control`。

## 下一次实拍

1. 固定手机和显示器，锁定焦点、曝光、白平衡，按屏幕原生像素显示[无纹样图](results/exp11/capture_target/without_print.png)和[带纹样图](results/exp11/capture_target/with_print.png)。确保四个定位标记、六块色板及左右空白边都在画面内。
2. 同一机位依次拍 **无纹样 → 带纹样 → 无纹样**，记录实际曝光时刻（同一单位）、设备、屏幕、距离、角度及设置。建议再完整重复一次，保存全部原片和失败记录。一组三帧能检查流程，多种独立机位和设备才适合检验可迁移性。
3. 将三张原始 RGB JPEG/PNG 放在本机 `data/physical_chart/pose01/`，按 `before.jpg`、`printed.jpg`、`after.jpg` 命名，使用上面同一入口。替换图像路径、实际时间、设备说明，指定 `--origin physical` 和新输出路径。报告每块面板的有效状态、纹样保留率、相位和漂移提示。重新采集时保留第一组结果以供比较。

旧设备上已有公开拍屏实测，本步骤所缺的是**内容已知、同一机位、按时序采集的标靶原片**。对跨设备或通用实拍去纹效果的投稿判断仍以这部分后续证据为限。
