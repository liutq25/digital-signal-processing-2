# 数字信号处理 + CNN：强噪声、变频周期条纹与拍屏莫尔纹联合去除

本课程项目围绕**“自适应频域 DSP 估计 + 轻量级卷积神经网络（CourseCNN，57,539 参数）”**展开，覆盖两条完整验证主线：
1. **受控含噪 JPEG 变频彩色条纹盲恢复**（五组等预算因子实验 → 相位阶数/幅值失效追因 → 三阶盲估计确认）；
2. **真实拍屏莫尔纹与界面小字保真**（公开 UHDM 实拍验证 → 训练来源消融 → 逐图等强度匹配消融 → 课堂实拍界面对照）。

后续研究已完成 Exp1–23。在 76 张公开实拍的 152 个固定区域上，单独周期滤波使 DCID / UHDM 的平均 PSNR 分别提高 0.108 / 0.054 dB，对应的原始参考图全部保持原样。在相同参考图上叠加数字彩条，局部纹样全部保留；同一纹样覆盖整个上下文时，中央平均保留系数降至 4.99% / 7.33%。已知纹样的实拍标靶待采集。[拍屏开关对照](paper_v3/results/exp22/README.md) · [参考图与彩条对照](paper_v3/results/exp23/README.md) · [执行记录、复现命令与拍摄步骤](paper_v3/EXECUTION.md) · [研究总结](paper_v3/RESEARCH_SUMMARY.md)

课程结题可从[主要工作、创新点和三组效果图](paper_v3/PROJECT_OVERVIEW.md)开始查看。队友可用[接手指南](paper_v3/TEAM_HANDOFF.md)查找代码、权重、示例和现有验证规模。

## 从 GitHub 克隆后运行

在项目根目录使用原生 Windows PowerShell，已验证的解释器为 Python 3.13.5。下面的示例使用仓库内的输入图、冻结权重和 CourseCNN，输出恢复图 `restored.png` 与推理记录 `inference.json`。

```powershell
python -m pip install -r requirements.txt
$env:MKL_THREADING_LAYER='SEQUENTIAL'
python restore_rank2.py --noisy results/cubic/examples/CV/input.jpg --out results/my_rank2
```

运行完整单元测试前，执行 `python download_drunet.py` 下载并核对历史 DRUNet 基线权重。源码、课程权重、数据清单、逐场景 JSON、论文和答辩稿均随 Git 提交。仓库外的昆虫原图库需通过下文的 `DSP_INSECT_DATA` 指定。

完整离线图库、浮点观测、训练缓存、外部样本和 ESDNet 基线权重随[实验附件](https://github.com/liutq25/dsp-cnn-image-restoration/releases/tag/course-project-v1)提供。每个 ZIP 均可独立解压，`asset-manifest.json` 记录各包的 SHA-256、字节数和文件数。使用已登录的 GitHub CLI 可在项目根目录恢复附件。

```powershell
gh release download course-project-v1 --pattern '*.zip' --dir ../dsp-course-assets
Get-ChildItem ../dsp-course-assets -Filter '*.zip' | ForEach-Object { Expand-Archive -LiteralPath $_.FullName -DestinationPath . -Force }
```

## 结题汇报总览（按验收主线）

| 板块 | 核心问题与验证规模 | 关键实测指标（均来自锁定 `summary.json`） | 汇报页与报告 |
|---|---|---|---|
| **0. 论文级终稿：学术论文手稿 + LaTeX + 全量展厅**（最新） | 21 组锁定/实测归档（`>2,000` 观测）+ `S1` 敏感性平台 + `S2a/S2b` `N=30` 传感器定量基准 + `S3` P95 延迟/内存剖析 | V2 四条管线的整体增益 `BM3D +6.53` / `DRUNet +6.44` / `Course +2.46` / `UNet +2.01 dB`；512px `CV` **`25.94 dB`**（`+5.46 dB`）；受控卷帘 **`+4.75 dB`**（实拍 `-84.1%`）、CCD 拖影 **`+11.30 / +15.71 dB`**（亮部过扣 `-49.5%`）；经典纹理 0/16、Urban 纹理 2/12，传感器负对照 0/36 | [全量成果展厅](EXPERIMENT_COMPENDIUM.html) · [完整学术论文](ACADEMIC_PAPER_FULL.md) · [LaTeX 源码](paper_manuscript.tex) · [Word 论文](课程论文_数字信号处理与CNN图像条纹与莫尔纹去除.docx) · [答辩 PPTX](答辩汇报_数字信号处理与CNN图像去条纹与去莫尔纹.pptx) |
| **0b. 真实相机传感器扩展与分布外莫尔纹边界测试**（新增） | 2 张真实相机硬件退化图（超市卷帘频闪、夜间车灯 CCD 拖影）+ 36 张干净/Urban 负对照 + 5 张分布外实拍莫尔纹压力测试 | 双轴卷帘去频闪主频峰值 **`-84.1%`**（横/竖拍一致）；夜间车灯 CCD 垂直拖影抑制 **`-90.7%～-97.9%`**；36 张负对照误触发 **`0/36`**；5 张 OOD 莫尔纹明确归档能力命中区（Win10 UI `-35.8%` 锐利）与强弯曲彩纹/单色弧纹/布料混叠三类失效边界 | [传感器模块](real_sensor_artifacts.py) · [实测结果图](results/paper_extension/fig7_real_sensor_artifacts.png) · [边界剖析图](results/paper_extension/fig8_moire_boundary_taxonomy.png) |
| **0c. 方向 2+3 科研进阶：分块局部弯曲彩纹与闭环复 I/Q PnP-VarPro**（最新） | `N=30` 未见 V2 非多项式双工况 × 双骨干 + `N=30` 标准 `CV` 零回归 + `44` 负对照（SHA-256 锁定） | 方向 3 闭环 3 步 PnP-IQ 相对全局 V2 **`+0.324 dB`**（95% CI `[+0.272, +0.374]`，**`30/30` 全胜**，`SpectralUNet` **`30/30` 全胜 `+0.190 dB`**），标准 V2 `CV` 零回归 **`+0.016 dB`** `[+0.005, +0.027]`；方向 2+3 强弯曲检出率 **`0→30/30`**，**`+1.450 dB`**（`[+1.151, +1.729]`，**`29/30` 胜**）；44 负对照为经典纹理 **`0/8`**、Urban `1/6`、洁净 V2 **`1/30`**（`29/30` 完全旁路，仅玻璃幕墙 `urban_023.png` `1/9` 块 `-1.93 dB`，均值 `-0.064 dB`） | [分块局部模块](curved_local_varpro.py) · [闭环 PnP-IQ 模块](pnp_varpro.py) · [进阶对比图](results/paper_extension/fig10_direction23_curved_pnp.png) · [指标 JSON](results/paper_extension/direction23/summary.json) · [协议锁](results/paper_extension/direction23/protocol.json) |
| **1. 强度匹配拍屏莫尔纹消融** | 84 训练对逐图对齐 RGB PSNR（最大误差 0.0477 dB ≤ 0.05 dB），36 个全新 UHDM 场景 | 强档匹配（实拍 − 合成，含频谱）**+0.346 dB**（95% CI **−0.349 至 +1.003**，跨零）；原未匹配配方 **+0.894 dB**（**+0.343 至 +1.493**）；验证选定权重 **18.427 dB**（相对输入 **+1.482 dB**） | [汇报图页](results/moire_strength/index.html) · [实验报告](results/moire_strength/README.md) |
| **2. 拍屏训练来源与频谱消融** | 相同 84 底图、28 验证、36 新 UHDM 场景 | 均开频谱时实拍微调比合成微调高 **0.798 dB**（95% CI **+0.203 至 +1.425**，24/36 改善）；实拍微调后频谱差 **−0.051 dB**（跨零）；交付权重相对输入 **+1.235 dB** | [汇报图页](results/moire_training_ablation/index.html) · [六组消融](results/moire_training_ablation/README.md) |
| **3. 公开拍屏验证与课堂保字** | 30 对 UHDM 实拍 + 30 合成界面 + 30 干净界面 + 2 张课堂拍屏 | 课程方法实拍 **+0.041 dB**（官方 ESDNet **+6.149 dB**）；SQL 课堂图预选平坦区背景彩纹下降 **90.3%**（`11.33 → 1.10`），小字梯度保留 **99.9%** | [对照页](results/paired_moire/index.html) · [实验报告](results/paired_moire/README.md) |
| **4. 三阶彩色条纹盲估计** | 30 张新照片、300 配对观测 + 16 纹理负对照 | 120 个三阶观测同权重下 **21.54 → 25.38 dB**（**+3.84 dB**，95% CI **+3.20 至 +4.50**）；中心频率匹配 **22/280 → 273/280** | [离线汇报页](results/cubic/index.html) · [方法与复现](results/cubic/README.md) |
| **5. 五组 JPEG 因子实验与追因** | 30 张独立照片 × 990 观测 + 240 追因观测（3 种子等预算） | 480 个常规条纹观测联合 DSP+CNN 比纯 CNN 高 **1.93 dB**（95% CI **+1.61 至 +2.27**）；追因确认三阶相位失配损失（**4.87 dB**）大于变幅损失（**0.95 dB**） | [五组报告](results/factorial/README.md) · [追因报告](results/stripe_ablation/README.md) |
| **6. 全项目严谨性核查** | 协议锁、数据隔离、统计口径与局限边界 | 覆盖全部实验的统计与复现边界说明 | [严谨性核查](results/rigor_review/README.md) |

## 评审复核与复现口径

- **CCD 定位**使用注入幅值大于 0.04 的真实列区间、IoU ≥ 0.5 和一对一匹配。30 个受控场景共得到 57 个命中、3 个误检、3 个漏检。卷帘频闪另有 60 个受控观测，算法接受 31 个，其中 31 个方向正确。[逐场景真实区间、预测区间和匹配](results/paper_extension/supplements/summary.json)
- **CNN 消融**对同一 JPEG 输入，交叉组合 B/D 权重与原图/DSP 输入。各模型各跑三个种子，按底图重采样。256 档固定 B/D 权重时，前端分别为 CourseCNN 带来 +1.21/+4.11 dB、为 SpectralUNet 带来 +1.07/+3.61 dB。执行 `python evaluate_fixed_weights.py` 可复算。原体系中两个自训练网络的跨权重比较描述整套管线的变化。[固定权重复算](results/paper_extension/fixed_weight_replay.json)
- **V2 完整重跑**执行 `python run_v2_universality_study.py` 会创建独立输出目录。可用 `--out` 指定尚未创建的目录；每份新记录附本轮协议摘要。旧结果及其原版运行源码快照保存在 `results/paper_extension/v2_universality`。后加的隔离机制只能保证新运行的输出互不混用。
- **适用边界**：棋盘格残差检查共享全图特征。彩色印刷、显示图案和真实干扰可能呈现同一波形。已知需保留这类内容时可以显式关闭周期扣除；若同时关闭 CNN，则可检验浮点像素旁路。拍屏模型的独立设备结果见[华为 P9 配对复核](results/moire_regressions/README.md)。

## 批量推理与复核

同一进程可连续处理多张图片。批量输入需使用不同的文件主名；每张图的结果分别保存在输出目录下的同名子目录。相同骨干与种子复用已校验的模型。

如果只有局部印花、图标或布纹需要保留，可给 `restore_rank2.py` 增加 `--protect-mask`。用与输入显示方向及尺寸相同的黑白灰度 PNG 标注，白色区域从输入复制像素，黑色区域使用完整恢复结果。白区内的噪声也会保留。批量处理时按输入顺序提供同样数量的掩膜。命令行输出为 8 位 PNG。[六个受控观测的逐区误差](results/paper_extension/texture_protection/metrics.json) · [参考图、输入、掩膜和两种输出](results/paper_extension/texture_protection/comparison.png)

```powershell
python restore_rank2.py --noisy kodim04_girl.png kodim08_house.png --out results/my_batch
python restore_rank2.py --noisy results/paper_extension/texture_protection/input.png --protect-mask results/paper_extension/texture_protection/mask.png --out results/my_masked
python package_submission.py
python run_paper_supplements.py --profile-only
```

打包命令会在临时目录解压 ZIP，用内置样图运行 CourseCNN，验证输出后生成 `submission_lightweight.zip`。S3 复测覆盖 7 个模块和 2 种尺寸，每组保存 30 次计时及进程最高驻留内存。拍屏退步分析包含全部 11 个 UHDM 退步场景和华为 P9 的 7 对展示样本。[性能原始记录](results/paper_extension/supplements/s3_profile_v2.json) · [拍屏误差分解及独立设备复核](results/moire_regressions/README.md)

## 快速验收命令（Windows PowerShell，项目根目录运行）

拍屏入口（`color_guard_moire.py restore`）在 3 张 UHDM 照片上的整条命令耗时中位数为 1080p 中央裁剪 11.44 秒、4K 全图 29.55 秒，含加载权重、读图和写 PNG。在另 40 对 TIP2018 展示图上，固定颜色保护只避免 1 次退步，仍有 37 对输出低于原图。[分辨率、逐图结果及复算步骤](results/moire_regressions/README.md)

拍屏入口另提供 `--dsp-only`。同一批次对照中，4K 完整处理与仅 DSP 的耗时中位数为 26.00、16.72 秒，相对输入的平均 PSNR 增益为 +0.73、+0.09 dB。[逐图速度与画质](results/moire_regressions/README.md#同图比较完整处理与仅运行-dsp)

卷帘频闪强度扫描包含 30 张底图、两个方向和五档强度。标准强度的一半触发 9/60，标准强度触发 31/60，两倍触发 52/60。可用 `python evaluate_rolling_shutter_strength.py` 复算。[逐观测评分](results/paper_extension/supplements/rolling_shutter_strength.json)

英文论文使用 `IEEEtran` 和 `cite`。安装这些 LaTeX 依赖后，在仓库根目录连续执行两次 `pdflatex paper_manuscript.tex`，以解析图表和引文编号。

```powershell
$env:MKL_THREADING_LAYER='SEQUENTIAL'
# 1. 单元测试
python -m unittest discover -p "test_*.py" -v
# 2. 冻结协议与交付校验（全部 13 项审计脚本，含 audit_direction23.py）
foreach ($s in Get-ChildItem audit_*.py, verify_*.py | Sort-Object Name) { python $s.Name }
# 3. 命令行单图推理示例（Rank-2 防误删 / 真实卷帘频闪与 CCD 拖影 / 历史冻结入口 / 强度匹配莫尔纹模型）
python restore_rank2.py --noisy results/paper_extension/generalization/examples/512/Urban100_urban_017_CV/input.jpg --backbone course --out results/my_rank2
python restore_rank2.py --noisy results/paper_extension/generalization/examples/512/Urban100_urban_017_CV/input.jpg --pnp-iq --curved-tiles --backbone course --out results/my_d23
python restore_rank2.py --noisy <实拍频闪或拖影图.jpg> --sensor-artifacts --backbone course --out results/my_sensor
python restore_rank2.py --noisy <高清干净卷帘频闪图.jpg> --sensor-artifacts --dsp-only --out results/my_flicker_dsp
python restore_image.py --noisy results/cubic/examples/CV/input.jpg --cubic-stripes --out results/cubic/demo
python evaluate_moire_strength.py restore --input results/moire_strength/examples/median/input.png --output results/my_moire.png
# 4. 可选：预览或打包不含原始大数据集的轻量作业提交压缩包
python color_guard_moire.py restore --input results/moire_strength/examples/median/input.png --output results/my_guarded.png --limit 8
python color_guard_moire.py restore --input results/moire_strength/examples/median/input.png --output results/my_screen_dsp.png --dsp-only
python package_submission.py --dry-run
```

> **跨机复现环境说明**：受控因子/追因/三阶实验的原始昆虫图默认从 `D:/hymenoptera_data/val` 读取，跨机复现可通过环境变量 `DSP_INSECT_DATA` 指向对应 `val` 目录；图表脚本优先使用 Windows 微软雅黑（`Microsoft YaHei` / `msyh.ttc`），Linux/macOS 环境需安装中文字体（如 Noto Sans CJK）或使用自动回退字体。各 `results/**/protocol.json`、`frozen_protocol.json` 与 `training_lock*.json` 严格锁定对应源码与权重 SHA-256，修改冻结源码须另起新实验版本。

---

## 主线实验详解

**全图误差匹配后的拍屏莫尔纹消融**　为解耦上一轮实拍与合成训练输入相差 11.64 dB 的强度混杂，对 84 张训练底图逐张对齐强/弱两档 RGB PSNR（336 项检查最大绝对差 **0.0477 dB**，容差 0.05 dB），在 36 个全新 UHDM 场景上完成 2×2×2 配对验证。开启频谱时，强档匹配后的实拍减合成差值为 **+0.346 dB**（95% 区间 **−0.349 至 +1.003 dB**，25 升 11 降，区间跨零）；同批图上原未匹配配方差值为 **+0.894 dB**（**+0.343 至 +1.493 dB**），其中固定合成来源由弱增至强贡献 **+0.548 dB**。验证选定的交付权重（强实拍 + 局部频谱，种子 511）达到 **18.427 dB / SSIM 0.6678**（相对输入 **+1.482 dB**）。[上台汇报图页](results/moire_strength/index.html) · [实验报告与复现](results/moire_strength/README.md) · [逐场景统计](results/moire_strength/summary.json)

**实拍训练数据的配对消融**　同一轻量 CNN 使用相同底图和训练预算，完成合成、实拍和混合微调，分别检验局部频谱处理。36 个新 UHDM 场景上，两组均开启频谱时，实拍微调比合成微调平均提高 **0.798 dB**，95% 场景配对区间为 **+0.203 至 +1.425 dB**，24 个场景改善。验证集选定模型的交付权重相对输入提高 **1.235 dB**。实拍微调后，单独开启频谱的平均差为 **−0.051 dB**，区间跨零。[实拍图与汇报页](results/moire_training_ablation/index.html) · [六组消融与复现](results/moire_training_ablation/README.md)

**公开拍屏数据的配对验证**　新增 30 对 UHDM 实拍、30 对外部图层合成界面和 30 张干净界面对照。课程局部频谱 + CNN 在实拍裁块上比输入平均高 0.041 dB，UHDM 官方 ESDNet 高 6.149 dB。在同学提供的 SQL 照片上（按 `paired_moire` 登记的单一平坦区测量口径），课程方法使预选背景彩纹起伏下降 **90.3%**（`11.33 → 1.10`），小字边缘梯度为输入的 **99.9%**。[课堂照片与外部模型对照](results/paired_moire/index.html) · [数据、消融和失败案例](results/paired_moire/README.md)

**两张拍屏界面的彩色莫尔纹**　按 `ui_moire` 的四块预选背景区合并色度起伏口径，局部频谱 + CNN 将 SQL 界面的空白区色度起伏从 **7.20 降至 1.01**（下降 **86.0%**，与上段单一平坦区口径不同），同一套参数在文件列表上从 12.57 降至 9.12。手工框选已知单色面板后，后者进一步降至 5.73。三张公开配对裁块有两张改善、一张下降。[实拍原尺寸切换](results/photo_cases/ui_moire/index.html) · [对照、失败案例和复现](results/photo_cases/ui_moire/README.md)

**实拍屏幕文档的弱斜纹**　从浅色背景估计周期，在文字周围保护笔画。一张实拍图的留出空白块上，同频起伏从 1.98 降至 0.37 个灰度级。三张公开 UHDM 测试图的固定中心裁块因背景不足，页面模式全部跳过。[原图与恢复图盲评](results/photo_cases/screen/index.html) · [实测结果、局限与复现命令](results/photo_cases/screen/README.md)

**实拍 JPEG 的色彩与细节**　用晚霞和手写纸页复查了色彩配置、CNN 对大面积色调的影响，以及原有笔画会不会被当成条纹扣除。实拍入口 `restore_photo.py` 可保留原 ICC，并导出适合投影的 sRGB 图片。[两张照片的复测、对照图与运行命令](results/photo_cases/README.md)

**三阶彩色条纹的盲恢复**　在另外 30 张照片上完成 300 个配对观测。120 个三阶观测中，保持 CNN 权重一致，从 JPEG 盲估计三次相位使平均 PSNR 从 **21.54 提升到 25.38 dB**（增益 **3.84 dB**，95% 场景区间 **3.20 至 4.50 dB**）。中心频率匹配从 22/280 提升到 273/280。16 个固定纹理负对照中，砖墙与印刷页面在两档噪声下均有误删，四次都来自原二阶分支。新版通过 `--cubic-stripes` 显式启用。在项目根目录运行 `python restore_image.py --noisy results/cubic/examples/CV/input.jpg --cubic-stripes --out results/cubic/demo`。[离线汇报页](results/cubic/index.html) · [方法、对照与复现](results/cubic/README.md) · [频率拟合图](results/cubic/frequency_fit.png)

**压力测试追因 · 相位阶数与幅值的配对消融**　在另外 30 张昆虫照片上完成 240 个合成观测。固定截断前条纹能量、噪声和 JPEG 编码后，单独升至三阶相位使联合方法相对纯 CNN 的增益下降 **4.87 dB**，单独改为变幅使其下降 **0.95 dB**。两种损失相差 **3.92 dB**，95% 场景区间 **3.48 至 4.38 dB**。三阶条件的 120 个观测都产生候选，最终匹配 7/280 个合成分量，下一版应优先研究高阶相位估计。[实验报告与复现命令](results/stripe_ablation/README.md) · [四种条纹的同图恢复](results/stripe_ablation/paired_examples.png) · [配对增益与检测阶段](results/stripe_ablation/phase_envelope_results.png)

**课程汇报主实验 · JPEG 条纹恢复的配对消融**　五组相同骨干、三个配对微调种子，在 30 张未参与训练和选模的昆虫照片上完成 990 个合成观测。480 个常规条纹观测中，联合谱估计 + CNN 比 JPEG 微调的纯 CNN 平均提高 **1.93 dB**（场景 bootstrap 95% 区间 **1.61 至 2.27 dB**）。480 个无添加条纹观测的均值增益为 **0.96 dB**。30 个三阶相位、变幅条纹压力观测中，联合方法平均落后 **1.30 dB**。本轮真实相机配对验证待采集。[实验报告与复现命令](results/factorial/README.md) · [频谱与逐步恢复](results/factorial/spectral_process.png) · [同图对照与回退案例](results/factorial/case_panel.png) · [逐场景增益](results/factorial/paired_summary.png)

**2026-11-24　JPEG 条纹恢复与近邻相位修正**　[最新实验与复现说明](results/jpeg_course/evaluation/README.md) · [六场景同图对比](results/jpeg_course/evaluation/all_scenes.png) · [逐案增益](results/jpeg_course/evaluation/paired_quality.png)

课程网络在实际 JPEG 解码与谱估计输出上微调。六个外部场景、48 个合成观测中，旧课程 CNN 与 JPEG 适配版本的平均 PSNR 为 24.27 和 25.44 dB。相对旧课程网络，42 个观测提高超过 0.1 dB，6 个下降超过 0.1 dB。九场景的另一组 Q65 试验中，校正局部条纹幅值在 18 个带干扰观测上再增加 0.073 dB。未压缩截断图有单独的相位复核选项，旧困难案例从 24.18 提升到 31.88 dB，12 个新场景观测的平均增益为 0.014 dB。

在项目根目录运行。输入已压缩后再存为 PNG 时可显式指定 `--mode jpeg`，已知需要保留天然重复纹理时可加 `--no-periodic`。输出目录包含恢复图与推理记录。

```powershell
python restore_image.py --noisy results/jpeg_course/evaluation/china/input.jpg --out results/my_jpeg
python restore_image.py --noisy results/jpeg_course/local_test/example/input.jpg --local-stripes --out results/my_jpeg_local
python restore_image.py --noisy results/extreme/cases/verification_kodim19_20262514_clipped_close/input.png --mode clipped --phase-check --out results/my_phase
```

**2026-11-23 补充实验**　在四张 scikit-image 自带照片上，用同一幅饱和含噪图对比无损传递与追加 JPEG 编码（质量 75，4:2:0）。V3 DRUNet 的平均 PSNR 为 32.47 和 23.50 dB，自训练 CNN 为 29.42 和 26.18 dB。两种输入的 10 个合成条纹分量均成功匹配。每张图用一个种子，加入噪声的标准差固定为 25/255。另在原验证集的两个案例中代入已知中心频率和曲率，误差居中的案例几乎不变，误差最大的案例提升 7.71 dB。这项代入真值的对照只用于定位误差。[对比图](results/transfer_review/review.png) · [实验数据](results/transfer_review/summary.json)

在当前 Windows Python 环境中可用以下命令复现实验。脚本直接读取 scikit-image 安装目录中的四张照片。

```powershell
foreach ($sceneName in 'astronaut.png','coffee.png','chelsea.png','rocket.jpg') {
    python review_scene_transfer.py --scene $sceneName
}
python review_scene_transfer.py --phase middle
python review_scene_transfer.py --phase worst
python review_scene_transfer.py --jpeg-sampling
python review_scene_transfer.py --summary
```

---

## 历史版本与基线归档（V3 / V2 / Refined / Advanced，用于复现与回归对照）

以下各节记录项目早期演进基线与冻结确认；最终课程结题主线以上方“结题汇报总览”为准。

**V3 拓展：[截断感知恢复与推理优化](FINAL_REPORT.md#18-饱和截断感知恢复与推理优化)**，完整114次图库为 `results/extreme/index.html`，Word新增第18～19章。沿用V2谱估计与两套权重：38次已暴露饱和条纹回归的DRUNet均值27.52→29.92 dB，自训练CNN26.07→27.41 dB；另外76次新噪声实例包含饱和条纹与饱和高斯，前者27.39→29.71 dB。场景均已在V2暴露，不能把V3结果称为未见图像验证。

V3加入截断正态条件均值、预测中间区域Haar MAD和固定四次幅值与CNN交替更新；边缘分块合并在512×512的相同单次上下文上限内，将两个诊断的CNN调用16→1、24→3，相对整图最大误差均为0。自动截断恢复增加CNN调用，只在明确符合截断测量假设时启用；未截断主线仍用V2。

```powershell
python demo_optimized.py --noisy "饱和含噪图.png" --clipped --cnn drunet --out results/my_clipped
python demo_optimized.py --noisy "饱和含噪图.png" --clipped --cnn course --out results/my_course_clipped
python demo_optimized.py --noisy "大图片.png" --tile-size 128 --out results/my_optimized_tiles
python -m unittest test_censored_restoration test_final_pipeline test_restoration test_robust_spectral -v
python audit_extreme.py
```

下面是V2未截断主线及其历史冻结确认；V3对饱和条件的新增结果与适用边界见上方文档。

**早期 V2/V3 [实现、实验与答辩讲解](FINAL_REPORT.md)**，对应 Word 为 `项目最终实现与汇报详解.docx`，离线多图滑块图库为 `results/final/index.html`。本版完成近邻频率的条件联合拟合、自主训练的 57,539 参数 CNN 和 152 次冻结确认。38 个近邻条纹观测均值：V1 22.01 → 联合 DSP + DRUNet 30.12 dB；仅 DRUNet 16.56 dB；联合 DSP + 自训练 CNN 27.50 dB。真实分量匹配由 60/90 提升至 90/90。结论仅适用于声明的合成工程实验；全局天然周期纹理仍可能被误删。

```powershell
python demo_final.py --noisy "你的含噪图片.png" --cnn drunet --out results/my_final
python demo_final.py --noisy "你的含噪图片.png" --cnn course --out results/my_course
# 天然重复纹理或无需处理周期干扰
python demo_final.py --noisy "你的图片.png" --no-periodic --sigma 25 --out results/texture
# 大图的 CNN 内存选项，DSP 仍按全图处理
python demo_final.py --noisy "你的大图.png" --tile-size 256 --strength 0.7 --out results/tiled
```

最终版验证入口：`python -m unittest test_final_pipeline test_restoration test_robust_spectral -v`、`python audit_final.py`。完整重跑命令见最终报告。`results/course_training/` 保存训练曲线与固定划分，`results/final/` 保存新图冻结协议、152 次逐案指标及原始浮点观测。现有课程权重不会被训练脚本静默覆盖。

下面的 refined / advanced 结果是历史版本，保留用于复现与回归对照。JPEG 彩色变频条纹的汇报数据见页首的三轮实验。

**2026-10-04 新版入口：[深化检查、实现推导与实测结果](OPTIMIZATION_REVIEW.md)**，多图与滑块展示见 `results/refined/index.html`。新增宽谱候选的空间一致性验证、解析梯度和联合参数精修，修复了原二阶方案的部分条纹漏检。已完成 70 次开发回归、冻结参数后的 108 次新图确认、36 次同 DSP 的 BM3D 对照，以及原始分辨率和纹理负例。随机变频条纹确认均值：原二阶 27.88 → 新版 28.99 dB，仅 CNN 为 17.80 dB。

使用新版处理已知含条纹图片：`python demo_restoration.py --noisy "你的图片.png" --method robust --out results/my_refined`。未知真实图片仍默认 `continuous`，可用 `--no-periodic` 关闭条纹去除，避免误删天然周期纹理。无 `--noisy` 的 quick_demo 是保留的历史整数条纹演示；新版展示请使用 refined 目录。

[课程基础理论与旧版答辩问答](COURSE_MAINLINE.md)、`results/advanced/course_showcase.html` 和现有 Word 文档描述此前版本，新的参数、结果和边界以深化补充为准。原 0040～0049 工程留出图已用于此次问题诊断，现在归为开发回归；新增 0050～0067 是对本次改动的工程确认，未独立核验预训练 CNN 的训练数据交集。

2026-09-20 已在当前 CPU 环境从头复现全部开发集、二阶复评与留出实验，9/9 单元测试通过。环境、执行清单、结果完整性和汇报边界见 [实验复现与验收记录](EXPERIMENT_VERIFICATION.md)。

该早期阶段用于替代原 ADMM 方案（原 ADMM 实现的问题保留在 [检查报告](PROJECT_REVIEW.md) 中，旧报告中的 43 dB 不能作为可部署去噪性能）；后续均已由上方 JPEG 因子实验、三阶盲估计与拍屏莫尔纹主线取代。

## 直接看结果

新版打开 `results/refined/index.html`：包含 18 张固定高噪声确认图片、同图饱和结果、原失败修复、768 分辨率展示、BM3D 对照和纹理误删负例。逐案数据与冻结协议在 `results/refined/`。

以下表格是 2026-09-20 旧版成绩，保留用于复现与配对比较：

用浏览器打开 `results/advanced/course_showcase.html`：包含最终主线、开发集、留出集、二阶变频条纹展示和失败案例说明。
完整数值在 `results/advanced/final_summary.md`，逐案原始数据在 `results/advanced/metrics.json`、`quadratic_metrics.json`、`holdout_metrics.json`。

关键实测平均 PSNR（dB），图像长边缩至 256，固定种子：

| 实验 | 输入 | CNN | 整数频点 + CNN | 连续一阶/二阶 + CNN |
|---|---:|---:|---:|---:|
| 非整数频率条纹，50 案例开发集子项 | 13.65 | 15.31 | 17.86 | 29.16 |
| 二阶变频条纹，50 案例开发集子项 | 13.64 | 15.27 | 15.22 | 27.68 |
| 随机二阶条纹，20 案例留出集子项 | 14.67 | 17.24 | 17.99 | 29.50 |

这些是本地受控合成实验，不是完整 Kodak/CBSD68/SIDD 官方评测。预训练模型的原始训练集与本地图片是否存在交集未独立核验。

## 运行

```powershell
python -m pip install -r requirements.txt
python download_drunet.py
python demo_restoration.py
python -m unittest test_restoration -v
```

新版完整实验：

```powershell
python -m unittest test_restoration test_robust_spectral -v
python benchmark_refined.py --stage development
python benchmark_refined.py --stage confirmation
python benchmark_extensions.py --experiment traditional
python benchmark_extensions.py --experiment resolution
python benchmark_extensions.py --experiment negative
python analyze_refined.py
python build_refined_showcase.py
python audit_refined.py
```

确认实验会核对冻结源码与数据哈希；修改核心算法后不能静默覆盖协议，把同一批已查看数据重新称为未见确认集。

已下载权重，当前 CPU 环境可运行。程序设置 `MKL_THREADING_LAYER=SEQUENTIAL`，避免本机 Anaconda MKL 与 PyTorch 的重复 OpenMP 初始化错误。

处理自己的噪声图（不需要原图，不计算无依据的 PSNR）：

```powershell
python demo_restoration.py --noisy "你的图片.png" --out results/my_photo
# 仅随机噪声、手动指定标准差 25/255：
python demo_restoration.py --noisy "你的图片.png" --no-periodic --sigma 25 --out results/my_photo
```

输出 `restored.png` 与 `inference.json`。真实输入按原始分辨率处理；当前采用整图推理，大图片占用较多内存。噪声估计采用对角 Haar 高频系数 MAD，纹理密集、压缩、相关噪声会使估计偏差；可以手动调整 `--sigma`。

## 早期 DRUNet 方案的课程讲解

题目建议：**《基于自适应频域抑制与卷积神经网络的图像混合噪声去除》**。

1. 建模：`y = x + n + s`，`n` 为随机高斯噪声，`s` 为周期干扰。
2. DSP：二维 DFT 将周期干扰集中到共轭尖峰；与局部中值谱比较，自动发现异常频率并衰减。保留直流及低频，不靠干净图确定频率。
3. DSP：对角 Haar 高频系数的 MAD 估计残余随机噪声标准差。
4. CNN：将 RGB 图和噪声水平图输入 DRUNet，恢复结构并去除宽带随机噪声。
5. 消融：仅 FFT 保留随机颗粒；仅 CNN 保留周期条纹；组合才同时去掉两类噪声。没有条纹时，保守检测器在本次五图实验中不修改频谱。

这一早期方案使用 Kai Zhang 等作者公开的 **DRUNet 预训练模型**。后续 JPEG 主实验使用项目训练并按恢复任务微调的课程 CNN。[DRUNet 来源与许可](third_party/dpir/PROVENANCE.md) · [课程 CNN 的训练与比较](results/factorial/README.md)

## 实验边界

- 合成观测不截断，以维持加性噪声模型。保存的 `*_observation.npy` 是实际输入；PNG/JPG 显示图截断到 [0,1]，不能用显示图精确复算浮点指标。
- 当前覆盖整数、非整数频率与有限二阶变频条纹；近邻交叠、摩尔纹、局部非平稳干扰和饱和截断仍有边界。
- 频域检测器也可能误伤天然周期纹理。旧方法阈值 18；新版候选阈值 6，并要求独立像素与空间一致性验证，所有门槛固定，没有逐图真值调参。
- CNN 会平滑部分真实细纹理；没有生成式补细节或参考图混合。
- 此方案不宣称解决真实手机泊松噪声、JPEG 失真、低照度曝光恢复或达到新的学术最优水平。
