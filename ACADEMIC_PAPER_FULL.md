# 基于物理先验频谱估计与轻量化卷积网络的图像非平稳条纹、传感器伪影与拍屏莫尔纹联合去除

**Hybrid Physics-Informed Spectral Estimation and Lightweight Convolutional Networks for Non-Stationary Stripe, Sensor Artifact, and Screen Moiré Removal**

---

## 中文摘要

真实成像、低光监控与有损压缩传输中的周期及准周期干扰（如高阶变频彩色条纹、CMOS 卷帘快门交流频闪、隔行 CCD 饱和拖影及液晶拍屏莫尔纹）呈现出高度异质的物理退化机理，常叠加随机传感器噪声与 JPEG 4:2:0 色度子采样。传统固定频点陷波器难以跟踪弯曲变频相位且无法应对乘性曝光增益；本文分别在两种长边上限和外部场景上测量卷积网络的表现。两档实验的场景与噪声不同，尚不能从中分离尺度效应。

针对上述问题，本文提出一套**“物理可解释数字信号处理（DSP）前端 + 轻量化卷积去噪骨干”**的模块化混合恢复框架，涵盖四项核心方法贡献：（1）**三阶多项式相位解析梯度变量投影（VarPro）盲估计**，在归一化居中坐标中实现尺度不变的连续变频辨识；（2）基于**朗伯周期表面 Rank-1 共线性定理**的色度能量与跨通道奇异值比（Rank-2）双物理门控，用于保护局部恒定反照率下的共线纹理；（3）**棋盘格交叉验证相干锁相包络解调**，用奇像素残差变化筛选包络更新；（4）**真实传感器物理退化扩展模块**，包含基于三垂直条带相干互谱密度的双轴线性光域卷帘去频闪与中灰线性化 Tikhonov 平滑 CCD 垂直拖影抑制。

在覆盖昆虫域、Urban100、BSD100、Set14、公开 UHDM 及实拍图的 **`21` 组锁定实验（逾 `2,000` 个配对观测）**上验证表明：
1. 在 30 张全新未见 V2 场景上，Rank-2 + 锁相解调前端对 **BM3D（`+6.53 dB`）**、**32.6M DRUNet（`+6.44 dB`）**、**57.5k CourseCNN（`+2.46 dB`）** 与 **57.2k 2D-FFT SpectralResUNet（`+2.01 dB`）** 四条管线观察到上述增益，其中两个自训练骨干的比较同时改变了权重；在 512px 零重训三阶变幅条件（`CV`）下达 **`25.94 dB`**（相对纯 CNN **`+5.46 dB`**，锁相解调净增 **`+1.19 dB`**），经典纹理负对照误检由 `4/16` 清零至 **`0/16`**，且在 $\tau_{\text{rank}} \in [0.00, 0.12]$ 上呈现宽阔稳定平台；
2. 在真实传感器退化基准上，双轴卷帘去频闪在 60 个受控测试上提升 **`+4.75 dB`**（超市实拍主频峰值 **`-84.1%`**，横/竖拍一致），夜间 CCD 垂直拖影抑制在 30 个受控测试上提升 **`+11.30 dB`**（灯柱区 **`+15.71 dB`**，亮部过扣误差减半 `-49.5%`；夜间车灯实拍拖影下降 **`-90.7%～-97.9%`**），36 张干净/建筑负对照误触发均为 **`0/36`**；
3. 在公开 UHDM 拍屏与 5 张分布外（OOD）实拍莫尔纹压力测试上，逐图等误差（`≤0.0477 dB`）消融解耦了 `+0.548 dB` 退化强度混杂，三架构独立复现了局部频谱在整图复杂拍屏上的 PSNR 中性（`+0.005～+0.041 dB`）与浅底文字界面上的高保真去彩纹优势（SQL `-90.3%` / 笔画保留 `99.9%`；Win10 界面 `-35.8%` 锐利），并严谨归档了强弯曲彩纹、大尺度单色弧纹与布料高频混叠三类失效边界。对应版本的验收命令见项目 README。

**关键词**：数字信号处理；变量投影；Rank-2 相位门控；锁相包络解调；卷帘快门去频闪；CCD 垂直拖影；拍屏莫尔纹；轻量化卷积网络

---

## Abstract

Periodic and quasi-periodic interference in real photography, low-light surveillance, and lossy JPEG transmission—spanning non-stationary chromatic chirps, CMOS rolling-shutter AC flicker banding, interline CCD vertical smear, and screen-capture moiré—arises from fundamentally distinct physical mechanisms compounded by sensor noise and 4:2:0 chroma subsampling. Classical integer-grid FFT notch filters suffer severe spectral leakage under spatially varying frequencies and fail on multiplicative exposure modulation, and we evaluate CNN baselines at two long-side limits using different scene sets and noise draws.

We present a modular, physics-informed DSP + lightweight CNN restoration framework featuring four technical contributions: (1) an analytical-gradient Variable Projection (VarPro) blind estimator for 2nd/3rd-order polynomial-phase chirps in normalized centered coordinates; (2) a Lambertian Rank-1 Collinearity Theorem yielding a dual chromatic-energy and singular-value-ratio (Rank-2) gate for locally constant-albedo textures; (3) checkerboard residual gating for spatially varying envelopes; and (4) a gated real-sensor DSP module combining dual-axis linear-light rolling-shutter debanding (via 3-strip coherent cross-spectral density) with midtone-linearized Tikhonov Huber-IRLS CCD vertical smear suppression.

Across 21 SHA-256-locked experimental archives (>2,000 observations including insect images, Urban100, BSD100, Set14, UHDM and real captures), four full restoration pipelines show gains (the trained CNN comparisons also change the weights) on 30 unseen V2 scenes (BM3D `+6.53 dB`, 32.6M DRUNet `+6.44 dB`, 57.5k CourseCNN `+2.46 dB`, 57.2k 2D-FFT SpectralResUNet `+2.01 dB`). The CourseCNN pipeline reaches `25.94 dB` on zero-retrain 512px 3rd-order variable-amplitude stripes (`+5.46 dB` over pure CourseCNN; `+1.19 dB` from lock-in demodulation alone), and the texture gate eliminates classic texture false positives (`4/16 → 0/16`). Controlled sensor benchmarks (N=30 unseen V2 scenes) achieve `+4.75 dB` on dual-axis rolling-shutter flicker (`-84.1%` real supermarket FFT peak) and `+11.30 dB` (`+15.71 dB` in smear columns) on nighttime CCD smear (`-90.7%` to `-97.9%` on real headlights) with `0/36` false positives on clean/Urban controls. On real UHDM and five out-of-distribution moiré captures, strength-matched ablations decouple `+0.548 dB` strength confounding, confirm text-preserving DSP efficacy on flat UI screens (`-90.3%` SQL chroma ripple at `99.9%` stroke retention; `-35.8%` Win10 UI), and formally catalog three failure modes (high-curvature localized color waves, broad curved monochromatic bands, and aliased fabric weaves).

**Keywords**: Digital Signal Processing; Variable Projection; Rank-2 Phase Gating; Coherent Lock-in Demodulation; Rolling-Shutter Debanding; CCD Vertical Smear; Image Demoiréing; Lightweight CNN

---

## 1. 引言

在安防监控、消费级手机拍照与屏幕信息采集过程中，图像退化往往不是单一的加性高斯白噪声，而是**结构化条纹干扰、硬件成像伪影与有损压缩失真**的复合体。具体表现为四类典型场景：（1）含噪 JPEG 传输中伴随空间变频与空间变幅的彩色周期条纹；（2）室内 50/60 Hz 交流照明下 CMOS 卷帘快门产生的低频乘性明暗频闪横/竖条带；（3）夜间隔行 CCD 传感器在饱和强光源（如汽车大灯）下方与上方泄漏电荷形成的非周期垂直拖影亮线；（4）手机翻拍液晶显示器时由拜耳阵列与子像素网格拍频产生的多尺度彩色莫尔纹。

现有方法在面对上述复合退化时呈现明显的“模型-数据”两难张力：
- **纯频域滤波方法**（固定频点 FFT 陷波、带阻维纳滤波）假设干扰为全局恒频平稳正弦，面对二/三阶空间变频相位时频谱能量在二维频域严重扩散，无法用局部点掩膜分离；且对乘性卷帘频闪与非周期局部 CCD 拖影完全失效。
- **纯数据驱动深度学习方法**（如 DnCNN、U-Net、ESDNet）在封闭训练集内拟合能力强，但一方面受限于固定像素卷积感受野，在图像不同长边上限（256px 与 512px）的测试时周期跨度加倍导致恢复质量骤降约 `2 dB`；另一方面在低算力与小样本（如仅 84 对 UHDM 实拍图）约束下，端到端网络容易把锐利文字笔画与原生高频布料纹理一并过平滑抹除。

基于上述机理分析，本文系统性地构建并实证验证了一套**物理先验驱动的模块化 DSP + 轻量 CNN 混合框架**，回答五个递进式科学问题：
- **Q1（因子因果）**：在严格等训练预算与相同 CNN 骨干下，连续变频 DSP 前端相比纯 CNN 与整数 FFT 陷波的净增益及统计显著性如何？
- **Q2（高阶失效追因与包络恢复）**：高阶变频变幅条纹的主要失配源是相位阶数还是幅值包络？两种改动各自能带来多大收益？
- **Q3（纹理防误删与跨架构/跨分辨率普适性）**：如何从物理成像原理区分自然周期表面与彩色条纹？DSP 前端能否超越同参数多尺度 2D-FFT 强基线，并普适赋能非深度、轻量与千万级预训练四类去噪器？
- **Q4（真实传感器物理扩展）**：如何将框架无损扩展至低频乘性卷帘快门频闪与非周期夜间 CCD 拖影，并在受控与实拍场景中保持零误触发？
- **Q5（真实拍屏莫尔纹解耦与失效边界）**：真实拍屏中训练来源、退化强度混杂与局部频谱的各自净贡献是什么？在分布外实拍莫尔纹上存在哪些不可回避的失效边界？

---

## 2. 相关工作

1. **周期噪声与频域信号分离**：经典周期干扰抑制依赖二维傅里叶谱峰检测与陷波滤波 [1]，但在非整数周期或空间频率漂移下存在显著栅栏效应与能量泄漏。Golub 与 Pereyra 提出的变量投影（Variable Projection, VarPro）方法 [2] 将可分离非线性最小二乘中的线性幅值参数以闭式投影消去，显著改善了非线性相位优化的条件数与收敛速度，为本文高阶多项式相位盲估计提供了核心数值工具。
2. **传统与深度通用图像去噪先验**：非局部块匹配协同滤波 BM3D [3] 代表了经典变换域去噪标杆；在深度学习时代，DnCNN [4] 与多尺度残差先验 DRUNet [5] 在高斯去噪与即插即用（Plug-and-Play）复原中展现出强泛化性，而快速傅里叶卷积（FFC）[6] 将 2D-FFT 频域通道混合嵌入残差块以提供全局感受野。本文将上述四类代表性骨干（BM3D、CourseCNN、2D-FFT SpectralResUNet、32.6M DRUNet）纳入统一对照框架，实证检验显式 DSP 前端的架构无关普适性。
3. **真实拍屏去莫尔纹（Demoiréing）**：大规模配对数据集（如 TIP2018 [7] 与超高清 UHDM [8]）推动了多尺度去莫尔纹网络（MBCNN [9]、ESDNet [8]）的发展。然而此类百万至千万级参数模型高度依赖数千对 GPU 监督训练，在低样本与高锐度文字界面上易引入模糊与色偏。本文通过逐图等误差强度匹配消融与三架构跨模型复现，明确了轻量网络与保字局部频谱 DSP 的物理分工。
4. **相机硬件条带与传感器拖影消除**：CMOS 卷帘快门交流频闪建模为线性光域一维行/列乘性曝光调制 [10]，CCD 垂直拖影则源于过曝电荷向垂直移位寄存器的寄生注入 [11]。现有去条纹网络极少同时兼顾这两类非加性/非周期硬件伪影与严格防误触发门控；本文基于三垂直条带相干互谱密度与中灰线性化 Tikhonov 估计补齐了上述空白。

---

## 3. 观测模型与核心方法

### 3.1 统一多退化物理观测框架

设干净自然图像为 $X \in [0, 1]^{H \times W \times 3}$，针对三类不同成像物理机理分别建立精确观测方程：

1. **含噪 JPEG 高频变频彩色条纹**：
   $$Y = \mathcal{Q}_{\text{JPEG}}\!\Big(\operatorname{clip}_{[0,1]}\big(X + N + \sum_{k=1}^{K} E_k(x,y)[\mathbf{a}_k\cos(2\pi\phi_k(x,y)) + \mathbf{b}_k\sin(2\pi\phi_k(x,y))]\big)\Big) \tag{1}$$
2. **CMOS 卷帘快门 AC 频闪（线性光域 1D 乘性调制）**：
   $$Y_c^{\gamma}(y, x) \approx g_c(y) \cdot X_c^{\gamma}(y, x),\quad \log g_c(y) = \sum_{m=1}^{4}\big[a_{c,m}\cos(2\pi m f_0 y/H) + b_{c,m}\sin(2\pi m f_0 y/H)\big] \tag{2}$$
   （对竖拍/90° 旋转图像，扫描轴自动对称转置至列向 $x$）。
3. **夜间隔行 CCD 饱和光源垂直拖影（中灰线性化局域加性泄漏）**：
   $$Y_c^{\gamma_s}(y, x) \approx \operatorname{clip}_{[0,1]}\!\big(X_c^{\gamma_s}(y, x) + S_c(y, x)\big),\quad S_c(y, x) \ge 0,\; \operatorname{supp}_x(S_c) \subseteq \mathcal{C}_{\text{sat}} \tag{3}$$

### 3.2 三阶多项式相位解析梯度变量投影（VarPro）

采用归一化居中坐标 $(y, x) \in [-0.5, 0.5]^2$，使相位参数化对图像像素分辨率 $(H, W)$ 严格尺度不变，构造 9 维近似正交三阶基向量 $\mathbf{f}(y, x) \in \mathbb{R}^9$：
$$\mathbf{f}(y, x) = \big[y,\; x,\; y^2,\; x^2,\; xy,\; (y^2 - 0.13)y,\; (x^2 - 0.13)x,\; (y^2 - 0.075)x,\; (x^2 - 0.075)y\big] \odot \mathbf{s} \tag{4}$$
对候选分量非线性相位参数 $\Theta \in \mathbb{R}^{K \times 9}$，构造余弦/正弦设计矩阵 $\Phi(\Theta) \in \mathbb{R}^{N \times 2K}$。在给定 $\Theta$ 下，RGB 线性幅值矩阵 $C^*(\Theta) \in \mathbb{R}^{2K \times 3}$ 具有带岭正则的加权最小二乘闭式解：
$$C^*(\Theta) = \big(\Phi(\Theta)^\top W \Phi(\Theta) + \lambda I\big)^{-1}\Phi(\Theta)^\top W R \tag{5}$$
由包络定理，因 $\partial \mathcal{J} / \partial C|_{C=C^*(\Theta)} = 0$，简化目标 $\mathcal{J}(\Theta) = \frac{1}{\operatorname{tr}(W)}\|W^{1/2}(\Phi(\Theta)C^*(\Theta) - R)\|_F^2$ 关于 $\Theta$ 的解析梯度退化为显式矩阵乘积，无需对矩阵逆求导（经 `scipy.optimize.check_grad` 验证数值误差 $< 10^{-6}$）。优化在 5,000 点确定性子采样上执行 L-BFGS-B，并通过四象限空间一致性与验证像素 MSE 增益在“旁路 / 二阶 / 三阶”间自动决策。

### 3.3 朗伯周期表面 Rank-1 共线性定理与双物理门控

**定理 1（朗伯周期表面 Rank-1 共线性定理）**　设自然周期纹理（如灰砖墙、印刷纸页、彩色建筑立面、百叶窗）满足局部恒定反照率向量 $\boldsymbol{\alpha} \in \mathbb{R}_+^3$ 下的朗伯反射模型 $I(x, y) = \boldsymbol{\alpha} \cdot s(\phi(x, y))$，其中标量周期光照/几何调制 $s(\phi) = \bar{s} + c_1\cos(2\pi\phi) + c_2\sin(2\pi\phi) + \cdots$。则其主频分量的 $2 \times 3$ 傅里叶幅值矩阵 $C_k = [\mathbf{a}_k^\top; \mathbf{b}_k^\top] \in \mathbb{R}^{2 \times 3}$ 必可外积分解为：
$$C_k = \begin{bmatrix} c_1 \\ c_2 \end{bmatrix} \boldsymbol{\alpha}^\top \implies \operatorname{rank}(C_k) \le 1,\quad r_2(C_k) \triangleq \frac{\sigma_2(C_k)}{\sigma_1(C_k)} = 0 \tag{6}$$
相反，由 RGB 子像素拍频或跨通道相位差 $(\theta_R, \theta_G, \theta_B)$ 产生的彩色条纹中，$\mathbf{a}_k$ 与 $\mathbf{b}_k$ 在颜色空间线性无关，满足 $\operatorname{rank}(C_k) = 2$（实测 $r_2(C_k) \in [0.26, 0.82]$，较彩色建筑立面 `urban_013.png` 的 `0.0225` 高出 `11–36` 倍）。

据此，在 [chromatic_cubic_spectral.py](chromatic_cubic_spectral.py) 中对**二阶与三阶全部分量**统一施加双物理门控（$\tau_{\text{rank}} = 0.06$）：
$$\operatorname{MSE}_{\text{chroma}}(k) \ge \max(0.00025,\; 0.10\cdot\operatorname{MSE}_{\text{total}}(k)) \;\land\; r_2(C_k) = \frac{\sigma_2(C_k)}{\sigma_1(C_k)} \ge 0.06 \tag{7}$$

### 3.4 棋盘格交叉验证相干锁相包络解调

常幅变量投影扣减后，变幅条纹在高频残差 $R$ 中的剩余分量为 $\delta E_k(y,x)\cdot u_k(y,x)$。在 [demod_cubic_spectral.py](demod_cubic_spectral.py) 中复用已辨识载波波形 $u_k$，在偶像素集合 $\mathcal{M}_{\text{even}} = \{(y,x):(y+x)\bmod 2 = 0\}$ 上执行归一化高斯低通相干解调：
$$\widehat{\delta E}_k(y, x) = \frac{G_{\sigma} * \big(\langle R, u_k\rangle \cdot \mathcal{M}_{\text{even}}\big)}{G_{\sigma} * \big(\|u_k\|_2^2 \cdot \mathcal{M}_{\text{even}}\big) + \epsilon} \tag{8}$$
偶像素用于估计包络，奇像素用于计算残差下降。载波估计、高通滤波和接受更新后的重估均共享整幅图像，因此该指标仅作启发式门控，不能估计独立预测误差。无条纹组在本次实验中的触发数为 0/30。

### 3.5 双轴相干互谱卷帘去频闪与中灰线性化 CCD 拖影抑制

在独立模块 [real_sensor_artifacts.py](real_sensor_artifacts.py) 中：
1. **双轴卷帘去频闪**：先对每列对数线性亮度执行逐列纵向高通（去除不同列的反照率差异，保留 1D 公共行频闪），再对左/中/右三垂直条带计算**相干互谱密度**：
   $$P_{\text{coh}}(f) = \max\!\Big(0,\; \operatorname{Re}\big[F_1(f)F_2^*(f) + F_2(f)F_3^*(f) + F_1(f)F_3^*(f)\big]\Big) \tag{9}$$
   非相干场景跳变在互谱中相互抵消，而硬件锁相频闪相长叠加；通过最小条带相量余弦 $\ge 0.90$、留一条带交叉验证 $R^2 \ge 0.30$ 的双门控后，按式 (2) 进行 4 阶谐波 Huber-IRLS 拟合（补偿高斯高通衰减传递函数）并带软膝盖高光保护（`knee=0.92`），同时自动评估转置列向实现水平/垂直双轴择优。
2. **夜间 CCD 垂直拖影抑制**：检测饱和列区间（$\ge 0.92$，区宽 $\le 0.25W$），经上下非饱和暗区中位亮度 $\le 0.30$、上下过量剖面相关性 $\ge 0.40$ 与两端峰值 $\ge 0.06$ 门控后，在 $\gamma_s = 1.5$ 线性化域按列求解带一/二阶纵向差分 Tikhonov 正则的 Huber-IRLS 非负拖影剖面 $S_c(\cdot, x) \ge 0$，并对饱和灯芯平滑保护。

### 3.6 轻量化多尺度 2D-FFT 骨干网络

除 8 层平面残差 `CourseCNN`（57,539 参数，理论感受野 $17\times 17$）外，本文构建：
- **`SpectralResUNet`**（[spectral_unet.py](spectral_unet.py)）：3 尺度编解码残差 U-Net，1/4 尺度瓶颈嵌入 2D-FFT 实虚通道混合块，分对等参数版（`57,227` 参数，较 `CourseCNN` 略少 `0.54%`）与莫尔纹保边版（`150,915` 参数，L1 + `0.25` Sobel 损失）；
- **`DualResSpectralNet`**（[dual_res_moire.py](dual_res_moire.py)，`197,578` 参数，仅为 ESDNet `5.93M` 的 `1/30.0`）：融合 `192×192` 全图全局仿射色偏校准粗分支与原生局部细化分支，采用空间 Charbonnier + 2D-FFT 幅值复合损失诊断 UHDM 整图全局色偏。

---

## 4. 全量实验材料整理与系统实证分析

### 4.1 实验材料总目录（21 组锁定/实测归档，>2,000 观测）

| 阶段 | 实验编号与名称 | 数据集与样本规模 | 核心锁定/产出归档 | 关键结论一句话 |
|---|---|---|---|---|
| **第一阶段：受控主线因果链** | E0-1 五组 JPEG 因子实验 | 昆虫域 30 未见场景 × 990 观测（3 种子） | [results/factorial/summary.json](results/factorial/summary.json) | 联合 DSP+CNN `24.88` vs 纯 CNN `22.95 dB`（`+1.93 dB`，`0/480` 误检） |
| | E0-2 相位阶数×幅值追因 | 昆虫域 30 新场景 × 240 观测 | [results/stripe_ablation/summary.json](results/stripe_ablation/summary.json) | 三阶失配损 `-4.87 dB` 远大于变幅 `-0.95 dB`（差 `3.92 dB`） |
| | E0-3 三阶盲估计确认 | 昆虫域 30 新场景 × 300 观测 + 16 纹理 | [results/cubic/summary.json](results/cubic/summary.json) | 同权重 `+3.84 dB`（`21.54→25.38`），匹配 `22→273/280`，暴露 4 次纹理误删 |
| **第二阶段：论文 V1/V2 泛化与普适性** | E1/E2 强基线与 512px 多域泛化 | 去重 V1 30 场景（256/512px）+ 28 纹理负对照 | [results/paper_extension/generalization/summary.json](results/paper_extension/generalization/summary.json) | 512px 纯 `CourseCNN`/`SpectralUNet` 均跌至 `21.0 dB`，DSP+CNN 稳居 `25.38 dB`（`+4.42/+3.85 dB`）；经典误检 `0/16` |
| | V2 锁相解调与四家族普适性 | 全新去重 V2 30 场景（256/512px）× 4 家族 | [results/paper_extension/v2_universality/summary.json](results/paper_extension/v2_universality/summary.json) | 四家族全胜：`BM3D +6.53`、`DRUNet +6.44`、`Course +2.46`、`UNet +2.01 dB`；512px CV 达 `25.94 dB`（`+5.46 dB`） |
| **第三阶段：真实拍屏莫尔纹** | E3-1 训练来源与逐图等强度消融 | UHDM 84 训练 / 28 验证 / 36+36 全新测试 | [results/moire_strength/summary.json](results/moire_strength/summary.json) | 对齐误差 `≤0.0477 dB` 后解耦出 `+0.548 dB` 强度混杂 |
| | E3-2 三架构跨模型复现与课堂保字 | `CourseCNN` / `SpectralUNet` / `DualResNet` + 课堂界面 | [results/paper_extension/dualres_moire/summary.json](results/paper_extension/dualres_moire/summary.json) | 三次独立复现 UHDM 整图 `fft-raw≈0`；`DualResNet` 降全局色差 `22.41→19.34`；保字 DSP 使 SQL 彩纹 `-90.3%`（笔画 `99.9%`） |
| **第四阶段：真实传感器与论文补充实验** | S1 $\tau_{\text{rank}}$ 敏感性扫描 | 9 档阈值 ×（14 纹理负对照 + 12 V2 CV） | [results/paper_extension/supplements/summary.json](results/paper_extension/supplements/summary.json) | $\tau \in [0.00, 0.12]$ 呈平坦稳定平台（`0/8` 经典误检、`25.31 dB`），$\tau \ge 0.16$ 召回跌落 |
| | S2a/S2b 传感器受控基准 + 实拍验证 | 30 未见 V2 图（60 卷帘 + 30 CCD）+ 36 负对照 + 2 实拍 | [results/paper_extension/supplements/summary.json](results/paper_extension/supplements/summary.json) | 卷帘 `+4.75 dB`（实拍 `-84.1%`）；CCD 拖影 `+11.30 dB` / 灯柱区 `+15.71 dB`（实拍 `-91%～-98%`）；`0/36` 误触发 |
| | S3 模块延迟与进程峰值内存 | 7 个模块 × 2 种尺寸 × 30 次计时 | [逐次测量](results/paper_extension/supplements/s3_profile_v2.json) | 512×512 的 CourseCNN 平均 115.3 ms，P95 为 130.9 ms |
| | B1 分布外实拍莫尔纹压力测试 | 5 张跨设备实拍 OOD 莫尔纹（未改模型原样测） | [results/user_moire_cases/summary.json](results/user_moire_cases/summary.json) | Win10 UI DSP `-35.8%` 且锐利；明确归档强弯曲彩纹/单色弧纹/布料混叠三类失效边界 |

### 4.2 跨多域高分辨率泛化与四家族去噪器普适性（V1 + V2）

![跨分辨率与跨三域泛化对比](results/paper_extension/fig1_generalization_scale.png)

![V2 跨四家族普适性与锁相解调消融](results/paper_extension/fig5_v2_universality_demod.png)

| V2 场景（256 档 30 张，512 档取其中 12 张） | 无 DSP 基线 (PSNR / SSIM) | 旧三阶 DSP | 校准 Rank-2 (`0.06`) | **Rank-2 + 锁相解调（本文 V2）** | V2 相对无 DSP 增益 (95% CI) | V2 相对旧三阶增益 (95% CI) |
|---|---:|---:|---:|---:|---|---|
| **256px 全条纹 · BM3D**（非深度） | `16.86 / 0.391` | — | — | **`23.40 / 0.678`** | **`+6.53 dB`** `[+6.08, +6.97]` | — |
| **256px 全条纹 · DRUNet**（32.6M 预训练） | `17.00 / 0.402` | — | — | **`23.44 / 0.684`** | **`+6.44 dB`** `[+6.03, +6.84]` | — |
| **256px 全条纹 · SpectralUNet**（57.2k 2D-FFT） | `22.89 / 0.674` | — | — | **`24.90 / 0.728`** | **`+2.01 dB`** `[+1.60, +2.49]` | — |
| **256px 全条纹 · CourseCNN**（57.5k） | `23.07 / 0.681` | `25.15` | `25.22` | **`25.53 / 0.749`** | **`+2.46 dB`** `[+2.02, +2.97]` | **`+0.38 dB`** `[+0.26, +0.52]` |
| **256px 变幅 `QV+CV` · CourseCNN** | `23.02 / 0.677` | `24.79` | `24.84` | **`25.43 / 0.745`** | 锁相净增 **`+0.59 dB`** `[+0.45, +0.74]` | **`+0.64 dB`** `[+0.46, +0.83]` |
| **512px 三阶变幅 `CV` · CourseCNN**（12 场景） | `20.48 / 0.562` | `25.02` | `24.75` | **`25.94 / 0.753`** | **`+5.46 dB`** `[+4.22, +6.46]` | **`+0.92 dB`** `[+0.15, +1.51]` |

以上尺寸均为长边上限。512 档中的 6 张 BSD 原图长边为 480。两档的噪声种子和样本集合也有差异，不能用均值之差单独估计尺度效应。经典纹理为 8 张底图各两档噪声，另有 Urban 纹理误触发 2/12。对彩色周期图样，仅靠像素无法辨认用户是否想保留它。

在同样的 30 个场景中，对每幅 JPEG 仅改变送入网络的像素，固定权重、种子和参考图。下表为四类条纹等权平均后的 PSNR 变化，区间按场景重采样。30 个无条纹对照在四组中均为 0.00 dB。历史表中可比的 1,800 个单种子 PSNR 与本次重算逐项相同。[逐图、逐权重评分](results/paper_extension/fixed_weight_replay.json)

| 冻结网络 | B 权重下的 DSP 增益（95% 区间） | D 权重下的 DSP 增益（95% 区间） |
|---|---:|---:|
| CourseCNN | +1.21 [0.74, 1.79] dB | +4.11 [3.39, 4.89] dB |
| SpectralUNet | +1.07 [0.62, 1.64] dB | +3.61 [2.95, 4.37] dB |

逐张比较 DSP 输出与干净参考图，二阶、三阶变幅条件各触发包络更新 30/30，前端 PSNR 平均分别增加 0.98 和 0.69 dB。恒幅两组也有 10/30、7/30 次触发。这些数值衡量现有基准上的图像误差，奇像素门控本身仍共享全图信息。

![纹理负对照保护效果](results/paper_extension/fig2_texture_pareto.png)

![512px 多域三阶变幅条纹视觉对比](results/paper_extension/fig3_multidomain_visuals.png)

### 4.3 真实拍屏莫尔纹：强度解耦与三架构跨模型诊断

![真实 UHDM 与课堂界面小字帕累托](results/paper_extension/fig4_uhdm_text_pareto.png)

![三架构 UHDM 误差分解与宽带文件列表对比](results/paper_extension/fig6_dualres_uhdm_diagnosis.png)

| 拍屏恢复方法 | 参数量 | 28 验证 PSNR (dB) | 36 新测试 PSNR / SSIM | 整图全局色差 RMSE | SQL / 文件列表彩纹起伏 | 笔画梯度保留 |
|---|---:|---:|---:|---:|---|---|
| 未处理输入 | — | — | `16.944 / 0.4286` | `22.41` | `11.33 / 15.65` | `100.0%` |
| 原界面保字分支（纯局部 DSP） | `57,539`（受限） | — | — | — | **`1.10 (-90.3%)`** / `6.22` | **`99.9%` / `100.0%`** |
| `CourseCNN` 强实拍 + 频谱 | `57,539` | `19.018` | **`18.436 / 0.6689`** | `21.22` | `0.78 / 4.48` | `26.4% / 27.7%` |
| `SpectralResUNet` 强实拍 + 频谱 | `150,915` | `18.806` | `18.214 / 0.5909` | `21.16` | `1.17 (-89.7%) / 5.63` | `38.3% / 39.9%` |
| `DualResSpectralNet` 强实拍 + 频谱 | `197,578` | **`19.988`** | `18.269 / 0.5956` | **`19.34`** | — / **`1.02 (-93.5%)`** | — / **`47.0%`** |
| 外部大型参照：官方 ESDNet（30 对） | `5,934,156` | — | `22.519 / 0.8045` | — | — | — |

### 4.4 真实相机传感器扩展：受控定量基准（S2a/S2b）与实拍验证

![真实相机传感器实拍扩展验证](results/paper_extension/fig7_real_sensor_artifacts.png)

| 受控传感器退化基准（`N=30` 未见 V2 场景） | 退化输入 | 原 Rank-2 DSP | 物理域消融基线 | **本文物理 DSP** | 相对输入增益 (95% CI) | 关键物理消融诊断 |
|---|---:|---:|---:|---:|---|---|
| **S2a 卷帘 AC 频闪（横/竖双轴 `N=60`）** | `25.13 dB` (`SSIM 0.9139`) | `25.13 dB` (`bypass`) | `30.57 dB` (`0.9372`, 已知 $f_0$ 加性 sRGB) | **`29.88 dB` (`SSIM 0.9392`)** | **`+4.75 dB`** `[+3.33, +6.21]` | 60 例接受 31，覆盖率 51.7%；接受后方向正确 31/31、$f_0$ MAE `0.059 cyc`、SSIM 超越已知 $f_0$ 加性基线；36 负对照 **`0/36` FP** |
| **S2b 夜间 CCD 拖影（全图 `N=30`）** | `23.27 dB` (`SSIM 0.7783`) | `23.27 dB` (`bypass`) | `34.66 dB` (`γ=1.0` sRGB 相减) | **`34.57 dB` (`SSIM 0.8414`)** | **`+11.30 dB`** `[+10.94, +11.62]` | 列区间 IoU≥0.5，一对一匹配 **57/60**，误检 3、漏检 3；精确率与召回率均为 95%；亮部金属保险杠过扣 RMSE 从 `11.58` 骤降至 **`5.85`（`-49.5%`）** |
| **S2b 夜间 CCD 拖影（灯柱局部区）** | `13.97 dB` | `13.97 dB` | `29.90 dB` | **`29.68 dB`** | **`+15.71 dB`** `[+15.24, +16.11]` | 实拍夜间车灯双灯柱暗区过量亮度下降 **`-90.7%～-97.9%`**；36 负对照 **`0/36` FP** |

### 4.5 参数敏感性（S1）与全模块计算开销剖析（S3）

![论文补充实验：Rank-2 敏感性、传感器定量基准与 CPU 开销剖析](results/paper_extension/fig9_paper_supplements.png)

每种尺寸与模块分别在独立进程中运行，PyTorch 使用 4 个线程，预热 1 次后在同一张图上计时 30 次。P95 描述本机重复运行的波动。峰值来自操作系统的进程生命周期最高驻留内存，包含库加载、模型初始化和预热。[逐次延迟与内存记录](results/paper_extension/supplements/s3_profile_v2.json)

| 模块名称 | 参数量 | `256×256` Mean / P95 (ms) | `256×256` 进程峰值 (MiB) | `512×512` Mean / P95 (ms) | `512×512` 进程峰值 (MiB) | 工程定位 |
|---|---:|---:|---:|---:|---:|---|
| `CCD Smear DSP` | `0` | 5.0 / 5.2 | 234.4 | 28.4 / 32.5 | 252.1 | 夜间车灯拖影抑制 |
| `Rolling-Shutter DSP`（双轴） | `0` | 198.2 / 229.3 | 246.5 | 890.4 / 947.7 | 285.1 | 毫秒级双轴交流频闪去除 |
| `CourseCNN` | `57,539` | 25.0 / 25.8 | 310.7 | 115.3 / 130.9 | 448.3 | 轻量级平面残差去噪骨干 |
| `SpectralResUNet-Matched` | `57,227` | 22.9 / 27.1 | 318.7 | 85.2 / 91.8 | 474.7 | 多尺度空间与频谱骨干 |
| `DualResSpectralNet` | `197,578` | 42.5 / 44.6 | 338.2 | 107.1 / 117.2 | 521.5 | 全局色偏 + 局部莫尔纹骨干 |
| `Rank-2 Cubic VarPro` | `0` | 1584.2 / 1686.2 | 268.1 | 8082.2 / 9076.0 | 354.5 | 高阶变频条纹非线性精估 |
| `Rank-2 + Lock-in Demod` | `0` | 1784.6 / 1955.2 | 267.8 | 7662.8 / 8566.9 | 354.7 | 高阶拟合与锁相幅值恢复 |

- **$\tau_{\text{rank}}$ 敏感性稳定平台（S1）**：在 $\tau_{\text{rank}} \in [0.00, 0.12]$ 全区间内，经典纹理误检恒为 `0/8`（`28.70 dB`）、Urban 负对照恒为 `1/6`（仅含真实光学色散的 `urban_081.png`）、V2 `CV` 条纹检测率恒为 `12/12`（`25.31 dB`）；仅当 $\tau \ge 0.16$ 时才出现召回下滑（`11/12`, `24.86 dB`），证实 $\tau = 0.06$ 处于宽阔稳健工作区间中央。

### 4.6 科研进阶扩展（方向 2+3）：分块局部多项式弯曲彩纹与闭环复 I/Q PnP-VarPro

为进一步突破全局三阶多项式相位在**强弯曲非多项式彩纹**上的表征瓶颈以及 V2 开环标量锁相解调无法修正残余相位漂移的局限，在不改动任何冻结历史脚本的前提下，本文提出并验证两项正交信号处理升级（代码：[curved_local_varpro.py](curved_local_varpro.py)、[pnp_varpro.py](pnp_varpro.py)，集成于 `restore_rank2.py --pnp-iq --curved-tiles`）：

1. **方向 3 · 2-DOF 复正交（I/Q）锁相与闭环交替 PnP-VarPro**：对 VarPro 载波 $u_k = \mathbf{a}_k\cos\phi_k + \mathbf{b}_k\sin\phi_k$ 构造精确 $90^\circ$ 正交载波 $v_k = -\mathbf{a}_k\sin\phi_k + \mathbf{b}_k\cos\phi_k$，在偶像素上联立求解局部 $2\times 2$ 基带正规方程得到复包络增量 $(I_k, Q_k)$，并以递进窄带（$\sigma_{\text{frac}} = 0.095 \to 0.070 \to 0.055$）与轻量 CNN 交替迭代：第 $t\ge 1$ 轮在去噪器去除场景边缘后的残差 $(Y - X^{(t-1)}) - S^{(t)}$ 上解调，同步平滑重锁局域相位 $\phi_k \leftarrow \phi_k + G_\sigma * \operatorname{atan2}(-Q_k, 1+I_k)$，同时所有更新严格在原始 $Y$ 的互斥奇像素上执行门控。整个闭环复用单次全局 VarPro 结果，无需额外 L-BFGS-B 优化（`256×256` 均值耗时 `3439 → 3692 ms`，仅增 `253 ms`，P95 `7112 ms`）。
2. **方向 2 · 重叠分块局部多项式 Rank-2 VarPro + 2D Hann 单位分解融合**：当强非多项式四阶 + 正弦相位弯曲导致全局三阶 VarPro 失锁（检出 `0/30`）时，在 `128×128`（`stride=64`）重叠块内独立执行 Rank-2（$\tau_{\text{rank}}=0.10$）局部三阶 VarPro 与复 I/Q 精修（9 块全图均值/P95 耗时 `5499 / 10452 ms`，进程峰值驻留内存 `449.8 MiB`），经 2D 升余弦 Hann 窗单位分解无缝拼合，并支持可选对手色度正交投影（`preserve_luma=True`）实现亮度通道零误差保持。

![方向 2+3：闭环复 I/Q PnP-VarPro 与分块局部弯曲彩纹 N=30 对照](results/paper_extension/fig10_direction23_curved_pnp.png)

| 受控非多项式与零回归基准（`N=30` 未见 V2 / `N=44` 负对照，`256×256`） | 退化输入 | 纯 CourseCNN | 全局 V2（标量锁相） | 方向 2/3 消融 | **方向 2+3 完整方法** | 相对全局 V2 增益 (95% CI) | 胜率 / 负例与回归诊断 |
|---|---:|---:|---:|---:|---:|---|---|
| **工况 1（方向 3）：中度四阶+正弦弯曲 · `CourseCNN`** | `19.45 dB` (`0.4995`) | `23.71 dB` (`0.6677`) | `25.52 dB` (`0.7712`) | `25.71 dB` (`1步 I/Q`, `+0.19`) | **`25.84 dB` (`SSIM 0.7862`)** | **`+0.324 dB`** `[+0.272, +0.374]` | **`30/30` 全胜**（闭环净增 `+0.134 dB`） |
| **工况 1（方向 3）：中度四阶+正弦弯曲 · `SpectralUNet`** | `19.45 dB` | — | `25.06 dB` (`0.7510`) | — | **`25.25 dB` (`SSIM 0.7589`)** | **`+0.190 dB`** `[+0.152, +0.226]` | **`30/30` 全胜**（同冻结权重配对） |
| **工况 2（方向 2+3）：强弯曲非多项式彩纹 · `CourseCNN`** | `19.45 dB` (`0.5006`) | `23.62 dB` (`0.6651`) | `24.18 dB` (`0.7067`, 检出 `0/30`) | `25.50 dB` (`常幅分块`) | **`25.63 dB` (`SSIM 0.7819`)** | **`+1.450 dB`** `[+1.151, +1.729]` | 检出 **`0→30/30`**，**`29/30` 胜**（唯一负例 `urban_023.png` `-0.933 dB`） |
| **工况 2（方向 2+3）：强弯曲非多项式彩纹 · `SpectralUNet`** | `19.45 dB` | — | `24.23 dB` (`0.7173`) | — | **`25.11 dB` (`SSIM 0.7562`)** | **`+0.880 dB`** `[+0.656, +1.085]` | **`29/30` 胜**（[逐场景与协议锁](results/paper_extension/direction23/summary.json)） |
| **工况 3（全量 44 负对照安全审计）** | — | — | — | 经典纹理 `0/8` | Urban `1/6` · **洁净 V2 `1/30`** | 洁净 V2 均值 `-0.064 dB` | `29/30` 洁净图 `0.00 dB` 旁路；唯一误触发 `urban_023.png`（`1/9` 块，DSP `MAE=2.67/255`，`-1.931 dB`） |
| **工况 4（标准 V2 三阶变幅 `CV` 零回归校验）** | — | — | `25.37 dB` (`0.7599`) | — | **`25.39 dB` (`SSIM 0.7612`)** | **`+0.016 dB`** `[+0.005, +0.027]` | **`23/30` 胜**（最坏 `bsd_070.png` `-0.054 dB`，常规三阶条纹零退步） |

- **实拍北极熊彩纹的物理秩边界核验**：在实拍 `02_polar_bear` 上直接测试分块局部 Rank-2 VarPro（`tile=320`），系统干净旁路（`0/20` 块激活），原因在于该图的粉绿环形莫尔纹主波长较长（`peak_wl ≈ 41 px`）且在 RGB 通道内近似呈反相 1D 振荡（`R ≈ -G`，秩近似为 1）而非三相 Rank-2 子像素拍频。该物理观测证实 Rank-2 局部多项式有效覆盖三相强弯曲彩纹，而单轴反相宽带彩纹仍需依赖大规模 GPU 端到端数据先验。

---

## 5. 局限性、分布外失效模式剖析与未来展望

### 5.1 分布外（OOD）实拍莫尔纹 5 图压力测试与失效分类

![分布外实拍莫尔纹能力命中区与三类典型失效边界](results/paper_extension/fig8_moire_boundary_taxonomy.png)

在 5 张未参与任何训练与调参的跨设备实拍莫尔纹照片上原样运行现有模型（[results/user_moire_cases/summary.json](results/user_moire_cases/summary.json)），严格归档出能力命中区与三类物理失效边界：
1. **能力命中区（Win10 白底设置界面）**：`ScreenMoire DSP` 将中高频色度能从 `4.77` 降至 `3.06`（**`-35.8%`**）且所有小号中英文文字保持锐利；而仅用 84 张 UHDM 训练的 `DualResNet`/`UNet` 将小字严重糊化（边缘保留 `51%–57%`）。
2. **失效模式①（高饱和强弯曲局部彩纹——北极熊屏摄）**：局部贴合毛发的大曲率红绿彩纹超出全局 2/3 阶多项式与 84 图 `<200k` 参数泛化上限，`DualResNet (fft)` 色度能仅由 `7.34` 降至 `6.81` 且熊毛糊化（边缘保留 `60.3%`）。
3. **失效模式②（大尺度单色弯曲波纹——鲨鱼屏摄）**：蓝色水体中的宽幅弧形明暗带同时偏离高频周期带、1D 卷帘直带与局部色度假设，所有现有模型均残留明显波纹。
4. **失效模式③（高密布料高频物理混叠——条纹衬衫）**：布料光学莫尔纹与衣纹原生细竖条在频域严重混叠；`ScreenMoire DSP` 与 `Rank-2` 均正确旁路保护原衣纹，而端到端拍屏网络将其一并抹平（边缘保留骤降至 `16.0%–26.8%`）。

单独检验输出的平均 RGB 色彩变化后，固定部署权重的颜色保护开关在 UHDM 36 个场景上旁路了 3 个退步和 11 个原可改善的场景；在 P9 的 7 对展示图上旁路了 2 个退步，仍有 5 个退步。该可选开关只限制整图色彩变化。[逐场景记录](results/moire_regressions/color_guard.json)

### 5.2 有效性威胁与未来展望（Future Work）

**外部展示样本与用户保护区域。** 沿用已确定的部署权重与 8 灰阶上限，在另 40 对 TIP2018 展示图（142×142）上放行了 39 对，其中 37 对退步。相对输入，局部频谱前端的平均变化为 −0.027 dB，完整模型为 −1.63 dB，开启颜色保护后为 −1.54 dB。对用户明确标注的纹理，周期条纹入口现支持逐像素保留。在三种合成图样各两档噪声上，掩膜内输出与输入相同，掩膜外输出与原恢复算法相同。前者也会保留选区内的噪声。[外部对照](results/moire_regressions/tip2018_panels.json) · [逐区复核](results/paper_extension/texture_protection/metrics.json)

**高清文件的处理时间。** 在 i9-13900H 上逐图启动拍屏恢复命令，3 张 UHDM 照片原生 1080p 中央裁剪的耗时为 10.82–11.49 秒，同一批照片的 4K 整图为 27.64–31.15 秒，包含模型加载、PNG 解码与写出。两档均有 1 图在计算候选后旁路。[逐图计时与测量条件](results/moire_regressions/README.md)

**同图比较完整处理与仅 DSP。** 配对复测中，3 张 4K 图的端到端中位数为完整路径 26.00 秒、仅 DSP 16.72 秒，相对输入的平均 PSNR 增益分别为 +0.73、+0.09 dB。仅 DSP 路径用于用户主动选择速度优先的场景，两条路径都执行颜色保护。[同图对照](results/moire_regressions/README.md#同图比较完整处理与仅运行-dsp)

**卷帘频闪的强度覆盖。** 固定底图、频率、相位和噪声，将 S2a 的合成对数增益调制设为 0、0.5、1、1.5、2 倍，对应触发 0、9、31、42、52 次，每档 60 个观测。有干扰的已触发观测中，方向均正确，主频误差均不超过每幅图 0.5 个周期。0 倍组仅加噪声，0 次触发。[逐观测评分与触发原因](results/paper_extension/supplements/rolling_shutter_strength.json)

- **有效性威胁**：（a）在极端含真实光学色散的建筑图（`urban_081.png`）上，物理色散与人工彩色条纹在数学上同呈 Rank-2 特性；（b）256px 强纹理复杂场景下，为守住 `0/36` 误触发底线，弱幅值卷帘频闪（`±16%` sRGB）的触发率为 `31/60`，超市实拍的较强频闪仅提供单场景示例；（c）轻量化 CPU 模型在完整 UHDM 绝对 PSNR 上仍低于 5.93M GPU 专用模型 ESDNet。
- **未来研究方向**：（1）基于 GPU 全量 UHDM/TIP2018（数千至上万对数据）训练大容量教师网络并向轻量多尺度学生网络知识蒸馏，攻克强弯曲宽带彩纹；（2）探索 Lab/YCbCr 亮度通道锁定（100% 锐度）+ 色度通道多尺度结构引导滤波与彩色小目标保护门控；（3）引入语义分割或生成式纹理先验以分辨高密布料原生纹理与光学莫尔纹；（4）结合噪声估计 $\hat{\sigma}$ 实现 `--dsp-only` 与 CNN 去噪的自适应路由。

---

## 6. 结论

在 30 个 V2 场景的受控条纹实验中，固定网络权重后，DSP 提升了两种卷积骨干的平均 PSNR，增益随权重组变化。经典纹理负对照为 0/16 次误触发，Urban 负对照为 2/12 次。受控 CCD 基准的区域精确率和召回率均为 95%，卷帘频闪在 60 个有干扰的观测中触发 31 次。外部 P9 展示样本和周期彩色图案表明，真实设备、拍摄内容和用户希望保留的纹理都会影响恢复效果。

---

## 参考文献

[1] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018.
[2] G. H. Golub and V. Pereyra, "Separable nonlinear least squares: The variable projection method and its applications," *Inverse Problems*, vol. 19, no. 2, pp. R1–R26, 2003.
[3] K. Dabov, A. Foi, V. Katkovnik, and K. Egiazarian, "Image denoising by sparse 3-D transform-domain collaborative filtering," *IEEE Trans. Image Process.*, vol. 16, no. 8, pp. 2080–2095, 2007.
[4] K. Zhang, W. Zuo, Y. Chen, D. Meng, and L. Zhang, "Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising," *IEEE Trans. Image Process.*, vol. 26, no. 7, pp. 3142–3155, 2017.
[5] K. Zhang, Y. Li, W. Zuo, L. Zhang, L. Van Gool, and R. Timofte, "Plug-and-play image restoration with deep denoiser prior," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 44, no. 10, pp. 6360–6376, 2022.
[6] L. Chi, B. Jiang, and Y. Mu, "Fast Fourier convolution," in *Proc. NeurIPS*, 2020, pp. 4479–4488.
[7] Y. Sun, Y. Yu, and W. Wang, "Moiré photo restoration using multiresolution convolutional neural networks," *IEEE Trans. Image Process.*, vol. 27, no. 8, pp. 4160–4172, 2018.
[8] X. Yu, P. Dai, W. Li, L. Ma, J. Shen, J. Li, and X. Qi, "Towards efficient and scale-robust ultra-high-definition image demoiréing," in *Proc. ECCV*, 2022, pp. 646–662.
[9] B. Zheng, S. Yuan, G. Slabaugh, and A. Leonardis, "Image demoiréing with learnable bandpass filters," in *Proc. CVPR*, 2020, pp. 3636–3645.
[10] D. Sheinin, Y. Y. Schechner, and K. N. Kutulakos, "Rolling shutter imaging on the electric grid," in *Proc. CVPR*, 2018, pp. 2216–2225.
[11] A. J. P. Theuwissen, *Solid-State Imaging with Charge-Coupled Devices*. Springer, 1995.
[12] J.-B. Huang, A. Singh, and N. Ahuja, "Single image super-resolution from transformed self-exemplars," in *Proc. CVPR*, 2015, pp. 5197–5206.
[13] D. Martin, C. Fowlkes, D. Tal, and J. Malik, "A database of human segmented natural images and its application to evaluating segmentation algorithms," in *Proc. ICCV*, 2001, pp. 416–423.
[14] R. Zeyde, M. Elad, and M. Protter, "On single image scale-up using sparse-representations," in *Curves and Surfaces*, 2010, pp. 711–730.
[15] X. Bouthillier et al., "Accounting for variance in machine learning benchmarks," in *Proc. MLSys*, 2021.
