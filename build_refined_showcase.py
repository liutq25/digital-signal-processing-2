"""Build honest multi-image presentation assets from the recorded experiments."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from benchmark_refined import DIRECTORY
from demo_restoration import read

LABELS = dict(Reference='Reference', Input='Observed', DSP='DSP only', CNN='CNN only',
              Quadratic='Legacy quadratic + CNN', Refined='Validated joint fit + CNN')
MODES = dict(gaussian='仅高斯噪声', random_quadratic='随机彩色变频条纹 + 高斯噪声',
             clipped_quadratic='饱和与 8-bit 量化后的混合噪声')
plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False,
                     'savefig.facecolor':'white'})


def load(name):
    return json.loads((DIRECTORY/name).read_text(encoding='utf-8'))


def comparison(row, filename):
    folder = DIRECTORY/row['artifacts']
    methods = ['Reference', 'Input', 'DSP', 'CNN', 'Quadratic', 'Refined']
    fig, axes = plt.subplots(2, len(methods), figsize=(18, 7.2), facecolor='#101827')
    shape = read(folder/'reference.png').shape
    side = max(40, min(shape[:2])//3); cy, cx = shape[0]//2, shape[1]//2
    sy, sx = max(0, cy-side//2), max(0, cx-side//2)
    for col, method in enumerate(methods):
        array = read(folder/(method.lower()+'.png'))
        axes[0, col].imshow(array)
        metric = row['metrics'].get(method)
        title = LABELS[method]+(f'\n{metric["psnr"]:.2f} dB | SSIM {metric["ssim"]:.3f}' if metric else '')
        axes[0, col].set_title(title, color='white', fontsize=11)
        axes[0, col].add_patch(Rectangle((sx, sy), side, side, fill=False, edgecolor='#29dfc4', linewidth=1.5))
        axes[1, col].imshow(array[sy:sy+side, sx:sx+side], interpolation='nearest')
        axes[1, col].set_title('Same center crop', color='#a9bacd', fontsize=10)
        for ax in axes[:, col]:
            ax.axis('off')
    fig.suptitle(f"{row['image']} | seed {row['seed']} | all outputs from the SAME observation", color='white', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(DIRECTORY/filename, dpi=145, facecolor=fig.get_facecolor()); plt.close(fig)


def hero(row):
    folder = DIRECTORY/row['artifacts']
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), facecolor='#101827')
    for ax, method in zip(axes, ('Input', 'Quadratic', 'Refined')):
        ax.imshow(read(folder/(method.lower()+'.png')))
        ax.set_title(f"{LABELS[method]}\n{row['metrics'][method]['psnr']:.2f} dB", color='white', fontsize=13)
        ax.axis('off')
    fig.tight_layout(); fig.savefig(DIRECTORY/'showcase_hero.png', dpi=150, facecolor=fig.get_facecolor()); plt.close(fig)


def summary_charts(rows, summary, traditional):
    groups = {g['mode']:g for g in summary['groups']}
    order = ['gaussian', 'random_quadratic', 'clipped_quadratic']
    names = ['Input', 'DSP', 'CNN', 'Quadratic', 'Refined']; colors = ['#92a1b5', '#e7b866', '#e38675', '#7f89c5', '#008d86']
    fig, ax = plt.subplots(figsize=(12, 5.4))
    x = np.arange(3); width = .15
    for j, (name, color) in enumerate(zip(names, colors)):
        vals = [groups[mode]['metrics'][name]['psnr'] for mode in order]
        bars = ax.bar(x+(j-2)*width, vals, width, label=LABELS.get(name, name), color=color)
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
    ax.set_xticks(x, ['Gaussian', 'Random quadratic + Gaussian', 'Clipped + quantized mixed'])
    ax.set_ylim(0, 38); ax.set_ylabel('Mean RGB PSNR (dB)'); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    ax.set_title('Frozen confirmation: 18 images x 2 seeds per condition (108 observations)')
    ax.legend(ncol=3, loc='upper left', fontsize=9)
    fig.tight_layout(); fig.savefig(DIRECTORY/'confirmation_summary.png', dpi=180); plt.close(fig)

    mixed = [r for r in rows if r['mode'] == 'random_quadratic']
    old = np.array([r['metrics']['Quadratic']['psnr'] for r in mixed])
    new = np.array([r['metrics']['Refined']['psnr'] for r in mixed])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    axes[0].plot([14, 37], [14, 37], '--', color='#92a1b5', label='Same quality')
    axes[0].scatter(old, new, c=new-old, cmap='viridis', s=45, edgecolor='white')
    axes[0].set(xlim=(14, 37), ylim=(14, 37), xlabel='Legacy quadratic + CNN PSNR (dB)',
                ylabel='Refined + CNN PSNR (dB)', title='Every one of the 36 mixed observations')
    axes[0].legend(fontsize=9); axes[0].grid(alpha=.15)
    q = np.array([r['seconds']['quadratic_dsp'] for r in mixed])
    refined = np.array([r['seconds']['refined_dsp'] for r in mixed])
    bars = axes[1].bar(['Legacy DSP', 'Refined DSP'], [q.mean(), refined.mean()], color=['#7f89c5', '#008d86'])
    axes[1].bar_label(bars, fmt='%.3f s', padding=5)
    axes[1].set(ylabel='Mean DSP time (seconds)', title='Same CPU / same images / same run')
    axes[1].set_ylim(0, max(q.mean(), refined.mean())*1.28); axes[1].grid(axis='y', alpha=.15); axes[1].set_axisbelow(True)
    fig.tight_layout(); fig.savefig(DIRECTORY/'quality_and_speed.png', dpi=180); plt.close(fig)

    bs = traditional['summary']; names = ['DSP + BM3D', 'DSP + CNN']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, vals, label in [(axes[0], [bs['metrics']['DSP_BM3D']['psnr'], bs['metrics']['DSP_CNN']['psnr']], 'Mean PSNR (dB)'),
                            (axes[1], [bs['seconds']['total'], bs['seconds']['cnn_system']], 'Mean total CPU time (seconds)')]:
        bars = ax.bar(names, vals, color=['#b6a076', '#008d86']); ax.bar_label(bars, fmt='%.2f', padding=5)
        ax.set_ylabel(label); ax.set_ylim(0, max(vals)*1.25); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('36 paired cases: identical DSP output and estimated sigma for both denoisers')
    fig.tight_layout(); fig.savefig(DIRECTORY/'traditional_comparison.png', dpi=180); plt.close(fig)


def reasoning(row, negatives):
    folder = DIRECTORY/row['artifacts']; y = np.load(folder/'observation.npy')
    dsp = read(folder/'dsp.png'); original = read(folder/'reference.png')
    # For the interference display only, PNG DSP is quantized/clipped; recompute
    # the float DSP from the saved observation to avoid hiding the actual signal.
    from robust_spectral import estimate_interference_robust
    from benchmark_refined import CONFIG
    filtered, peaks = estimate_interference_robust(y, **CONFIG)
    removed = y-filtered
    def spectrum(a):
        h, w = a.shape[:2]; window = np.hanning(h)[:, None]*np.hanning(w)[None, :]
        return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a.mean(axis=2)*window))))
    before, after = spectrum(y), spectrum(filtered)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.7))
    axes[0].imshow(y.clip(0, 1)); axes[0].set_title('Observed')
    axes[1].imshow((.5+removed).clip(0, 1)); axes[1].set_title('Estimated interference + 0.5')
    maximum = max(before.max(), after.max())
    axes[2].imshow(before, cmap='magma', vmin=0, vmax=maximum); axes[2].set_title('Windowed log spectrum: before')
    axes[3].imshow(after, cmap='magma', vmin=0, vmax=maximum); axes[3].set_title('Windowed log spectrum: after')
    for ax in axes: ax.axis('off')
    fig.suptitle(f"Observation-only explanation: {len(peaks)} accepted components; spectra share the SAME color scale")
    fig.tight_layout(); fig.savefig(DIRECTORY/'spectral_explanation.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for j, row in enumerate(negatives):
        for k, kind in enumerate(['input', 'dsp']):
            axes[j, k].imshow(read(DIRECTORY/'negative_controls'/(row['name']+'_'+kind+'.png')))
            axes[j, k].axis('off')
        axes[j, 0].set_title('Global true texture' if j == 0 else 'Texture confined to one quadrant')
        axes[j, 1].set_title(f"DSP result | accepted: {len(row['peaks'])}")
    fig.suptitle('Negative controls: a coherent natural texture is STILL fundamentally ambiguous')
    fig.tight_layout(); fig.savefig(DIRECTORY/'texture_boundary.png', dpi=170); plt.close(fig)


def card(row, index):
    folder = row['artifacts']; m = row['metrics']; gain = m['Refined']['psnr']-m['Quadratic']['psnr']
    methods = ['Reference', 'Input', 'DSP', 'CNN', 'Quadratic', 'Refined']
    labels = dict(Reference='干净参考（仅评估）', Input='含噪输入', DSP='仅 DSP', CNN='仅 CNN',
                  Quadratic='原二阶方案', Refined='空间验证 + 联合精修')
    cells = ''
    for name in methods:
        score = '' if name == 'Reference' else f"<span>{m[name]['psnr']:.2f} dB · SSIM {m[name]['ssim']:.3f}</span>"
        cells += f'<figure><img loading="lazy" src="{folder}/{name.lower()}.png" alt="{labels[name]}"><figcaption>{labels[name]}{score}</figcaption></figure>'
    bm = f'<a href="{folder}/bm3d.png">查看同输入 DSP + BM3D 结果</a>' if (DIRECTORY/folder/'bm3d.png').exists() else ''
    truth_count = len(row.get('truth', [])) if isinstance(row.get('truth'), list) else 2
    return f'''<article id="case-{index}" data-mode="{row['mode']}"><header><h3>{html.escape(row['image'])} <small>seed {row['seed']}</small></h3><b>相比原版 {gain:+.2f} dB</b></header><p>{MODES.get(row['mode'], '开发集变频条纹')} · 估计分量 {len(row['peaks']['Refined'])} / 合成分量 {truth_count}</p><div class="grid">{cells}</div><div class="compare"><img loading="lazy" src="{folder}/refined.png" alt="恢复结果"><div class="overlay" style="width:50%"><img loading="lazy" src="{folder}/input.png" alt="含噪输入"></div><span class="tag left">输入</span><span class="tag right">新版恢复</span></div><label class="slider">拖动比较<input type="range" min="0" max="100" value="50" aria-label="输入与恢复图分界位置"></label><p class="links"><a href="{folder}/observation.npy">实际浮点观测</a> {bm}</p></article>'''


def documentation(rows, summary, development, traditional, resolution, negatives):
    groups = {g['mode']:g for g in summary['groups']}
    mixed = groups['random_quadratic']; clipped = groups['clipped_quadratic']; gaussian = groups['gaussian']
    bs = traditional['summary']
    parameters = load('parameter_diagnostics.json')['methods']['Refined']
    sigma_rows = [r for r in rows if r['mode'] == 'random_quadratic']
    sigma_gain = float(np.mean([r['metrics']['RefinedOracleSigma']['psnr']-r['metrics']['Refined']['psnr'] for r in sigma_rows]))
    sigma_error = float(np.mean([abs(r['sigma_estimate']-r['sigma_true'])*255 for r in sigma_rows]))
    dev = {g['mode']:g for g in development['groups'] if g['source'] == 'development50'}
    miss = [r for r in sigma_rows if len(r['peaks']['Refined']) != len(r['truth'])]
    def nearest_spacing(row):
        f = np.array([[p['ky'], p['kx']] for p in row['truth']])
        return min(min(np.linalg.norm(f[i]-f[j]), np.linalg.norm(f[i]+f[j]))
                   for i in range(len(f)) for j in range(i))
    miss_spacings = [nearest_spacing(r) for r in miss if len(r['truth']) > 1]
    for row in sigma_rows:
        row['diagnostic_gain'] = row['metrics']['Refined']['psnr']-row['metrics']['Quadratic']['psnr']
    weakest = sorted(sigma_rows, key=lambda r:r['metrics']['Refined']['psnr'])[:3]
    table = ['| 条件（每项 36 次） | 输入 | 仅 DSP | 仅 CNN | 原二阶 + CNN | 新版 + CNN |',
             '|---|---:|---:|---:|---:|---:|']
    for mode in ('gaussian', 'random_quadratic', 'clipped_quadratic'):
        table.append('| '+MODES[mode]+' | '+' | '.join(f"{groups[mode]['metrics'][name]['psnr']:.2f}" for name in ('Input','DSP','CNN','Quadratic','Refined'))+' |')
    text = f'''# 项目深化检查与已完成优化（2026-10-04）

## 1. 最有价值的主线

建议最终题目：**《基于空间一致性验证与联合多项式相位估计的 DSP–CNN 图像混合噪声去除》**。

课程展示的核心贡献是可解释的干扰估计，而不只是调用 CNN：从“整数频点滤波”递进到“连续相位建模”，再到“宽谱候选的空间验证与联合精修”。CNN 使用公开预训练 DRUNet；本项目没有重新训练或原创 DRUNet。不要把系统改进说成首创算法或最新最优结果。

## 2. 原版为什么还有明显失败

1. **检测比拟合更早成为瓶颈。** 原版阈值 R>18 对孤立窄峰有效，却会漏掉分散到多个频点的变频条纹。摩托车开发图只找到两组中的一组，CNN 无法补救强结构化残留。
2. **快速抽样会带来精度损失。** 本次第一轮实现虽然补回漏检，但部分成功案例下降约 0.1～0.5 dB，因此没有把它作为最终版本。最终版补上受限联合精修，完成全量回归后再冻结。
3. **旧版抽样数量没有真正受限。** `arange(0,H*W,stride)` 中 stride 取平方根，像素数增大时样本数仍持续增大，还可能出现栅格抽样偏差。
4. **原展示偏重单张人物图。** 同一张图换噪声条件不能替代场景多样性，本次补上 18 张固定图片的完整高噪声展示，包括失败图。
5. **旧留出集已被查看并用于问题诊断。** 0040～0049 现在应称开发回归数据，不能继续把它说成独立未见测试。本次另取 0050～0067，先记录参数、代码 SHA-256、图像 SHA-256、随机种子和权重 SHA-256，再执行确认实验。

## 3. 本次实际完成的算法改动

代码入口：[robust_spectral.py](robust_spectral.py)，调用 `estimate_interference_robust(image)`。恢复流程只有含噪观测输入，不接收干净图、合成频率、分量数或真实 σ。

### 3.1 宽谱候选与空间验证

去平面趋势 → 二维 Hann 窗 → FFT → 用 9×9 邻域中值归一化幅度。候选阈值固定为 6，最多检查 8 个强候选、接受 6 个分量。低阈值只用于提议，不能直接触发减法。

只有满足以下固定门槛的候选才进入恢复：

- 拟合出的 RGB 振幅均方根 ≥0.035。
- 用拟合像素之外的像素检验，预测正弦项带来的未加权 MSE 减少 ≥0.0004。
- 分别在四个象限拟合六维 RGB 正余弦系数，至少三个象限与全局系数余弦相似度 ≥0.75，投影幅度比例 ≥0.35。

前两项验证全局信号是否确实存在，第三项降低局部天然纹理误触发的风险。它们是启发式门槛，不是校准的 p 值、统计显著性检验或“百分百区分纹理与噪声”的保证。

频率截断用“整图周期数 >6”，使相同场景缩放后不因 cycles/pixel 变化而被固定低频阈值忽略。这个选择也意味着整图少于六个周期的缓慢干扰尚未覆盖。

### 3.2 多项式相位与变量投影

中心归一化坐标 u=x/W−1/2、v=y/H−1/2：

`φ = 2π[ky·v + kx·u + qyy·v² + qxx·u² + qxy·uv]`

RGB 共用相位函数，每通道独立 `a·cosφ+b·sinφ`。给定五个相位参数，平面趋势、RGB 幅度和初相位由加权线性最小二乘求出。只把相位参数交给 L-BFGS-B。频率初值附近 ±1.5 周期搜索，二阶系数约束 [−6,6]；仍是有界局部优化，不承诺全局最优。

设 `B(θ)=[1,u,v,cosφ,sinφ]`，`Ĉ=(BᵀWB)⁻¹BᵀWY`，`E=Y−BĈ`。实际代码解线性方程，不显式求逆；加 1e-10 极小对角项防数值崩溃。

目标 `L=Σᵢwᵢ‖Eᵢ‖²/Σᵢwᵢ`。对于相位参数 θₚ，令 `tₚ∈[v,u,v²,u²,uv]`，预测导数为：

`∂ŷᵢc/∂θₚ = 2π·tᵢp·(−a_c sinφᵢ + b_c cosφᵢ)`

利用线性最小二乘残差正交性，变量投影梯度：

`∂L/∂θₚ = −2/Σw · Σᵢc wᵢ Eᵢc · ∂ŷᵢc/∂θₚ`

这个解析梯度避免对每个相位参数反复做有限差分。单分量与联合多分量的梯度均用中心差分数值验证，作为单元测试的一部分。

### 3.3 联合拟合，而非逐组减法后直接结束

每接收一个分量，针对**原始观测**重新联合求全部正余弦系数，降低逐次减法的幅度偏差。确认分量数后，再联合优化所有分量的五个相位参数，每个参数只允许在当前估计 ±0.3 内精修，最多 40 轮，然后在全图解最终幅度。

初步相位优化最多 20,000 个固定随机空间样本；验证最多 8,000 个互不重叠样本；联合精修最多 80,000 个样本。小图精修用全图，大图保持上限。全图 FFT、最终线性幅度求解和 CNN 仍随分辨率增加，不是整套算法恒定耗时。

注意：空间验证记录描述**精修之前**的候选；最终精修和幅度重拟合会使用验证像素。这是模型接受门槛，不是最终参数的独立泛化误差估计。

### 3.4 DSP 与 CNN 的责任分工

DSP 减去估计的结构化条纹，保留随机噪声；Haar HH 子带 MAD 估计残余 σ；DRUNet 接收 RGB 与 σ 图，去掉随机颗粒并恢复结构。σ 不由干净图选取，输出统一裁剪到 [0,1]。

公开 CNN 与本项目估计器分别承担数据先验和信号模型；创新性可表述为“课程实现中的候选验证、联合估计与完整实验设计”，不要称为自研 CNN。

## 4. 完整实验结果

### 4.1 已查看数据的开发回归：70 个观测

五张开发图、两档噪声、五种条件共 50 次，另有原工程留出 20 次。新算法在原相同观测上配对比较，输入 PSNR 与存档逐项核对。开发变频条纹均值从 {dev['chirp']['metrics']['Quadratic']['psnr']:.2f} 提升到 {dev['chirp']['metrics']['Refined']['psnr']:.2f} dB；已经成功的窄带条件不应被宣传为大幅提升。

摩托车 seed141：原二阶 18.60 dB，新版约 24.67 dB。原 0048 彩色三组条纹案例：16.89 → 25.23 dB。两张均属于已知失败案例的修复展示，不能作为独立验证证据。

### 4.2 冻结后的新图片确认：108 个观测

18 张图片 × 两个不同种子/噪声档（25/255、50/255）× 三种条件。每个噪声档只有一个种子，因此不能说“每档多种子验证”。每图干扰分量数 1～3，RGB 幅度和相位独立，频率与二阶系数随机。全部参数一视同仁，无按干净图挑超参数。

{chr(10).join(table)}

全部为平均 RGB PSNR，单位 dB。相同观测、相同 CNN、相同 MAD、相同 CPU。SSIM 和逐案检测参数见 JSON 原始记录。

随机变频条纹：新版 SSIM={mixed['metrics']['Refined']['ssim']:.4f}，旧版={mixed['metrics']['Quadratic']['ssim']:.4f}；配对平均增益 {mixed['mean_gain']:+.3f} dB，按图片平均增益做 5,000 次 bootstrap 的 95% 区间 [{mixed['paired_image_bootstrap95'][0]:+.3f}, {mixed['paired_image_bootstrap95'][1]:+.3f}] dB。{mixed['wins']}/36 次提升超过 0.1 dB，{mixed['losses']}/36 次下降超过 0.1 dB。报告这些分布比只展示最高提升更可信。

纯高斯条件，新版 {sum(n != 0 for n in gaussian['refined_peak_counts'])}/36 次检测到分量；本次结果只能支持该批数据上的误触发结论，不代表所有真实纹理安全。

### 4.2.1 估计参数到底准不准

离线补充诊断用共轭符号下的最小中心频率距离做 Hungarian 配对，中心误差 ≤0.5 周期/整图算频率匹配。新版匹配 {parameters['matched']}/{parameters['truth_components']} 个合成分量（{parameters['matched_fraction']*100:.2f}%），未匹配检测 {parameters['unmatched_detections']} 个；在匹配分量上，平均中心频率二维误差 {parameters['matched_center_error_mean']:.5f} 周期/整图，二阶系数 MAE={parameters['matched_curvature_mae']:.5f}，RGB 振幅 MAE={parameters['matched_amplitude_mae']:.5f}。初始与联合优化在这批数据上均返回成功状态。

这项配对统计属于看完结果后的诊断，未在冻结协议中预先登记，不作为严格预注册检测性能；误差只统计成功匹配的分量，不能掩盖漏掉的分量。真值仅用于这里的离线分析。

### 4.3 CNN 是否只是“替换成传统去噪也一样”

额外完整跑了 18 图 × 两个种子 =36 次 **同一个 DSP 输出 + 同一个估计 σ** 的 BM3D 对照，使用 `bm3d {traditional['package_version']}`、默认 np 配置、RGB opponent 色彩变换、4 线程。

| 随机变频条纹 | 平均 PSNR | 平均 SSIM | 平均总 CPU 时间 |
|---|---:|---:|---:|
| 新 DSP + BM3D | {bs['metrics']['DSP_BM3D']['psnr']:.2f} | {bs['metrics']['DSP_BM3D']['ssim']:.4f} | {bs['seconds']['total']:.3f} s |
| 新 DSP + DRUNet | {bs['metrics']['DSP_CNN']['psnr']:.2f} | {bs['metrics']['DSP_CNN']['ssim']:.4f} | {bs['seconds']['cnn_system']:.3f} s |

CNN 配对增益 {bs['cnn_gain']:+.3f} dB，按图 bootstrap 区间 [{bs['paired_image_bootstrap95'][0]:+.3f}, {bs['paired_image_bootstrap95'][1]:+.3f}] dB，超过 0.1 dB 的胜/负为 {bs['cnn_wins']}/{bs['cnn_losses']}。这是本配置下的对照，不是穷尽 BM3D 的颜色空间、噪声 PSD 或 profile 最优配置。

### 4.4 噪声估计消融

36 个随机条纹观测中，MAD 的 σ 平均绝对偏差 {sigma_error:.3f}/255；诊断性地替换为真实 σ 后平均 PSNR 变化 {sigma_gain:+.3f} dB。真实 σ 仅用于诊断上限，展示方案仍使用估计值。它只能说明本次合成条件下 σ 估计影响多大，不能解释为已解决低照度、JPEG 或相关噪声估计。

### 4.5 速度与分辨率

新确认随机条纹中，DSP 平均 {mixed['seconds']['refined_dsp']:.3f}s，旧版 {mixed['seconds']['quadratic_dsp']:.3f}s；整套 DSP+CNN 平均 {mixed['seconds']['refined_total']:.3f}s。计时为一次运行墙钟时间，具有系统负载波动，不应当作严格硬件基准或实时性能承诺。

同一开发场景另做长边 256、512、768 的分辨率实验，保存原始 768 图的实际结果，避免只展示 256 小图。不同分辨率对应不同像素与噪声实现，指标不是完全相同观测的直接优劣比较。

| 长边 | 原二阶 PSNR | 新版 PSNR | 新版 DSP | 新版总时间 |
|---:|---:|---:|---:|---:|
{chr(10).join('| '+str(r['max_side'])+' | '+f"{r['metrics']['Quadratic']['psnr']:.2f} | {r['metrics']['Refined']['psnr']:.2f} | {r['seconds']['Refined']['dsp']:.3f}s | {r['seconds']['Refined']['total']:.3f}s |" for r in resolution)}

## 5. 应当主动展示的失败与边界

- **天然全局周期纹理仍无法仅凭一个观测区分。** 无噪声正弦纹理负对照被估计器减去，误删 RMS={negatives[0]['removed_rms']:.4f}，相对原纹理 PSNR={negatives[0]['psnr_against_input']:.2f} dB。这是信号模型的可辨识性问题，空间一致性不能解决。局限在一个象限的纹理被本次门槛拒绝，不能推广到所有局部纹理。
- **近邻/交叠分量仍可能漏检。** 确认随机条纹中 {len(miss)}/36 次估计数量与合成数量不同。该计数不等价于严格检测召回率，因为并未做频率匹配或验证“数量相等即全对”。
- **已定位一个明确的实现限制。** 上述漏检案例的最近共轭中心频率间距分别为 {', '.join(f'{v:.3f}' for v in miss_spacings)} 周期/整图，都落入当前 3 周期的去重排除半径。这是当前实现用于防止重复提取的规则，不是数学上不可分离的极限。下一轮应在新开发数据上设计近邻候选联合初始化，再用另一批数据验证，不能看完本次确认集后调半径又称它为独立测试。
- **非加性饱和与量化造成信息损失。** 裁剪条纹平均 {clipped['metrics']['Refined']['psnr']:.2f} dB，不能指望后处理完全恢复过曝/欠曝细节。
- **二阶相位只是近似。** 急剧局部变化、摩尔纹、空间遮挡、非正弦干扰、强相关噪声、少于六周期的条纹不属于当前充分验证范围。
- **预训练数据交集没有独立核验。** 新 18 图是对本次参数修改的工程确认，不能认证 DRUNet 从未在训练中见过这些图片，不能称标准数据集排行榜结果。
- **目前没有自行训练 CNN、训练消融或真实噪声配对评测。** 已有 Word 汇报文档描述此前版本；上台时用本补充与新结果校正，不应沿用旧平均数当作新版成绩。

最弱三个随机条纹确认观测（全量结果中保留，不删除）：

{chr(10).join('- '+r['image']+'，seed '+str(r['seed'])+'：'+f"{r['metrics']['Refined']['psnr']:.2f} dB，检测 {len(r['peaks']['Refined'])}/{len(r['truth'])} 个分量。" for r in weakest)}

## 6. 如果继续深挖，按收益排序

| 方向 | 为什么值得做 | 必须增加的证据 | 当前状态 |
|---|---|---|---|
| 局部 STFT / 分块相位与多分量联合初始化 | 处理相邻交叠频率、非全局条纹 | 在另一批新数据上画频率间隔、曲率、遮挡比例的成功率边界；固定门槛 | 未实现；优先算法扩展 |
| 纹理保护与可控干扰去除 | 全局自然周期纹理和干扰存在不可辨识性 | 真实栅栏/布料/砖墙图、误删率；允许用户关闭周期去除或指定 ROI | 已有空间验证和 `--no-periodic`，仍有根本边界 |
| 自训练轻量 CNN 或小规模微调 | 若评分强调网络训练贡献，价值大于换更大预训练模型 | 严格独立训练/验证/测试；学习曲线、参数量、消融；GPU 与训练预算 | 未训练；不能宣称完成 |
| 非加性饱和感知损失 / 联合观测模型 | PNG/JPEG 输入常已裁剪，线性减法不准确 | 截断比例曲线、过曝区域误差、真实噪声样本 | 仅做了饱和验证 |
| 大图重叠分块 CNN 推理 | 方便现场处理大图片、控制峰值内存 | 接缝误差、整图对照、峰值内存、交互延迟 | 未实现，当前整图推理 |

不要把这些未完成方向混入“已实现创新点”。如果课程只要求 DSP+CNN，目前的估计器、对照、负例和复现实验已经足以支撑比原来更有深度的汇报。

## 7. 上台展示顺序（建议 8～10 分钟）

1. 先展示摩托车原始分辨率前后滑块，说明“强结构化条纹 + 随机噪声”。
2. 同屏展示仅 CNN、原二阶、新版三结果，指出是检测漏掉了条纹，不是 CNN 调个参数就能修好。
3. 展示频谱与估计干扰，把 DSP 与 CNN 分工讲清楚。
4. 解释变量投影和解析梯度；强调逐组确认、最终联合精修。
5. 展示 18 张新图的全量高噪声结果与 108 次均值，不只展示最好的一张。
6. 展示 BM3D 对照与真实 σ 诊断，回答“CNN 和噪声估计到底有什么贡献”。
7. 主动展示天然周期纹理误删和漏检样例，给出下一步 STFT/纹理保护方向。

一句话贡献表述：**我们通过可解释的相位参数估计先减去结构化干扰，再交给噪声条件 CNN；新增空间验证、联合精修与冻结参数确认实验，修复了可见漏检，并明确了近邻干扰和天然周期纹理的边界。**

## 8. 文件、运行与验收

```powershell
python -m unittest test_restoration test_robust_spectral -v
python demo_restoration.py --noisy "你的噪声图.png" --method robust --out results/my_refined
python benchmark_refined.py --stage development
python benchmark_refined.py --stage confirmation
python benchmark_extensions.py --experiment traditional
python benchmark_extensions.py --experiment resolution
python benchmark_extensions.py --experiment negative
python analyze_refined.py
python build_refined_showcase.py
python audit_refined.py
```

需要 `requirements.txt` 与已下载 DRUNet 权重。确认协议包含源码哈希；修改算法后重跑同一批图属于回归，不应悄悄重新称它为未见确认集。代码将拒绝协议被静默更换。

- [交互展示页](results/refined/index.html)：18 张固定高噪声图片、对应饱和结果、已知失败修复、完整分辨率演示。
- [新图均值](results/refined/confirmation_summary.json)、[逐案原始记录](results/refined/confirmation_metrics.json)、[冻结协议](results/refined/frozen_protocol.json)。
- [开发回归](results/refined/development_metrics.json)、[传统基线](results/refined/traditional_baseline.json)、[分辨率](results/refined/resolution_metrics.json)、[纹理负例](results/refined/negative_controls.json)。
- [参数恢复诊断](results/refined/parameter_diagnostics.json) 与 [原始结果和资源验收](results/refined/integrity_audit.json)。
- `results/refined/cases/*/observation.npy` 为实际浮点输入；PNG 是截断/量化的展示图，不能拿它复算浮点输入指标。图片导出不锐化、不生成补细节、不混合参考图。
- 本次 15/15 单元测试通过；108 个确认观测、70 个开发回归观测、36 个传统对照、3 个分辨率案例、2 个纹理负例全部执行完成。HTML 与图片另做本地渲染/资源完整性检查。

## 9. 引用与贡献归属

- 预训练 DRUNet：[作者 DPIR 官方仓库](https://github.com/cszn/DPIR)，作者给出的论文为 *Plug-and-Play Image Restoration with Deep Denoiser Prior*；本地来源记录见 [PROVENANCE](third_party/dpir/PROVENANCE.md)。本项目是前置干扰估计加一次 CNN 去噪，未实现论文的完整 plug-and-play 迭代求解流程。
- BM3D：[作者官方算法与软件页面](https://webpages.tuni.fi/foi/GCF-BM3D/)。传统对照使用发布的 Python 实现，算法和软件贡献属于原作者。
- Hann、FFT、Haar MAD、最小二乘、变量投影、L-BFGS-B 均是已有方法。本课程贡献是具体系统实现、候选验证、联合精修、诊断和本地可复现实验。
'''
    (DIRECTORY.parents[1]/'OPTIMIZATION_REVIEW.md').write_text(text, encoding='utf-8')


def main():
    rows = load('confirmation_metrics.json'); summary = load('confirmation_summary.json')
    development_rows = load('development_metrics.json'); development = load('development_summary.json')
    traditional = load('traditional_baseline.json'); resolution = load('resolution_metrics.json'); negatives = load('negative_controls.json')
    if len(rows) != 108 or traditional['observations'] != 36 or len(resolution) != 3:
        raise ValueError('Refusing to present incomplete results')
    motorcycle = next(r for r in development_rows if r['image'] == 'kodim05_motorcycle.png' and r['seed'] == 141 and r['mode'] == 'chirp')
    failure = next(r for r in development_rows if r['image'] == '0048.png' and r['mode'] == 'random_quadratic')
    for row, filename in [(motorcycle, 'motorcycle_recovery.png'), (failure, 'three_component_recovery.png'),
                          (resolution[-1], 'native_resolution.png')]:
        # Resolution experiment did not record DSP metrics in its comparison dict.
        if 'DSP' not in row['metrics']:
            from benchmark_refined import metrics
            folder = DIRECTORY/row['artifacts']; row['metrics']['DSP'] = metrics(read(folder/'dsp.png'), read(folder/'reference.png'))
        comparison(row, filename)
    hero(resolution[-1])
    summary_charts(rows, summary, traditional); reasoning(failure, negatives)
    gallery = [r for r in rows if r.get('repeat') == 1 and 'artifacts' in r]
    for i, row in enumerate(gallery):
        if row['mode'] == 'random_quadratic':
            comparison(row, 'confirmation_'+Path(row['image']).stem+'.png')
    sections = ''.join(card(r, i) for i, r in enumerate(gallery))
    groups = {g['mode']:g for g in summary['groups']}; mixed = groups['random_quadratic']; bs = traditional['summary']
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DSP + CNN 深化实验与展示</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#0b1320;color:#e9f0f8;font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}}main{{max-width:1500px;margin:auto;padding:42px 28px}}h1{{font-size:clamp(30px,4vw,52px);line-height:1.2;margin:14px 0 24px}}h2{{margin-top:52px;font-size:28px}}p{{color:#aebed2}}a{{color:#41d7c6}}.eyebrow{{color:#41d7c6;letter-spacing:2px}}.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}}.stat,article{{background:#142034;border:1px solid #25364e;border-radius:16px;padding:22px}}.stat b{{display:block;color:#41d7c6;font-size:34px}}.stat small{{color:#acbed2}}.full{{width:100%;border-radius:12px}}.notice{{background:#2b2430;border-left:4px solid #e5a766;padding:15px 22px}}nav{{display:flex;gap:10px;position:sticky;top:0;padding:14px;background:#0b1320ed;z-index:5;flex-wrap:wrap}}button{{font:inherit;color:#cce0ee;background:#223148;border:1px solid #3a536e;border-radius:8px;padding:8px 14px;cursor:pointer}}button.active{{background:#008d86;color:white}}article{{margin:24px 0}}article header{{display:flex;align-items:center;justify-content:space-between;gap:12px}}h3{{margin:0;font-size:22px}}small{{font-size:13px;color:#9bb1c8}}article b{{color:#54dbc5;white-space:nowrap}}.grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px}}figure{{margin:0}}figure img{{width:100%;display:block;border-radius:7px}}figcaption{{font-size:13px;margin-top:7px}}figcaption span{{display:block;color:#91aac4;font-size:12px}}.compare{{position:relative;margin:24px auto 8px;max-width:800px;overflow:hidden;line-height:0;border-radius:10px}}.compare>img{{width:100%;display:block}}.overlay{{position:absolute;left:0;top:0;bottom:0;overflow:hidden;border-right:2px solid #41d7c6}}.overlay img{{height:100%;width:auto;max-width:none;display:block}}.tag{{position:absolute;top:12px;background:#0b1320ba;padding:10px 12px;border-radius:7px;line-height:1;font-size:13px}}.left{{left:12px}}.right{{right:12px}}.slider{{display:flex;gap:20px;align-items:center;max-width:800px;margin:auto;color:#aec3d8}}input[type=range]{{flex:1;accent-color:#41d7c6}}.links{{font-size:13px;display:flex;gap:24px}}[hidden]{{display:none!important}}@media(max-width:1000px){{.grid{{grid-template-columns:repeat(3,1fr)}}.stats{{grid-template-columns:repeat(2,1fr)}}}}@media(max-width:600px){{main{{padding:20px 12px}}.grid{{grid-template-columns:repeat(2,1fr)}}article{{padding:14px}}article header{{display:block}}}}
</style></head><body><main><div class="eyebrow">数字信号处理课程 · 实际输出 · 可复现</div><h1>先估计条纹的相位，<br>再让 CNN 去掉随机噪声。</h1><p>宽谱候选 → 独立像素与空间一致性验证 → 联合参数精修 → Haar MAD → 公开预训练 DRUNet</p><div class="stats"><div class="stat"><b>108</b><small>冻结参数后的新图观测</small></div><div class="stat"><b>{mixed['metrics']['Refined']['psnr']:.2f} dB</b><small>随机条纹新版均值 · 原版 {mixed['metrics']['Quadratic']['psnr']:.2f}</small></div><div class="stat"><b>{mixed['metrics']['Refined']['psnr']-mixed['metrics']['CNN']['psnr']:+.2f} dB</b><small>相对仅 CNN 的平均增益</small></div><div class="stat"><b>36</b><small>同 DSP、同 σ 的 BM3D 对照</small></div></div><p class="notice">图片来自本地受控合成实验。18 张图用于本次参数修改后的工程确认，未核验与预训练 CNN 的训练数据交集。失败案例、误删纹理与饱和损失均保留。所有 PNG 都只是显示图；精确输入是 observation.npy。</p>
<h2>原来明显失败的案例，现在恢复了什么</h2><p>下面属于已查看开发数据上的修复展示。它们用于解释问题，不充当独立验证。</p><img class="full" src="motorcycle_recovery.png" alt="摩托车六种处理结果及相同局部放大"><img class="full" src="three_component_recovery.png" alt="三组彩色条纹恢复"><h2>完整分辨率展示</h2><p>原始摩托车场景长边 768，同一含噪输入、相同裁剪位置，各方法实际输出。</p><img class="full" src="native_resolution.png" alt="原始分辨率六种结果"><h2>总体收益、速度和传统对照</h2><img class="full" src="confirmation_summary.png" alt="108 次确认的 PSNR"><img class="full" src="quality_and_speed.png" alt="每个混合观测的配对质量与 DSP 时间"><img class="full" src="traditional_comparison.png" alt="同 DSP 输出 BM3D 与 DRUNet 对照"><p>同 DSP 下 CNN 平均增益 {bs['cnn_gain']:+.3f} dB，按图片重采样的 95% 区间 [{bs['paired_image_bootstrap95'][0]:+.3f}, {bs['paired_image_bootstrap95'][1]:+.3f}]。这是默认 BM3D 配置对照，不是全部传统方法的最优结果。</p><h2>为什么有效，又在哪里不可靠</h2><img class="full" src="spectral_explanation.png" alt="观测、估计干扰和统一颜色尺度频谱"><img class="full" src="texture_boundary.png" alt="天然纹理误删和局部纹理保护负对照"><p class="notice">全局天然周期纹理与干扰可能有相同数学形式：空间一致性可以减少局部误删，但不能证明一个周期分量就是噪声。未知真实图片可使用 --no-periodic 关闭条纹去除。</p><h2>18 张新图片：固定高噪声档的全部结果</h2><p>按文件顺序展示每张图 50/255 的种子；同时可查看对应饱和输入。没有按指标筛掉困难图片。另一个 25/255 种子也全部纳入 108 次统计。</p><nav><button class="active" data-filter="random_quadratic">随机变频条纹（18 张）</button><button data-filter="clipped_quadratic">饱和与量化（18 张）</button><button data-filter="all">全部 36 个展示观测</button></nav>{sections}<h2>原始记录与详细解释</h2><p><a href="../../OPTIMIZATION_REVIEW.md">深化检查与实现解释</a> · <a href="confirmation_metrics.json">108 次逐案结果</a> · <a href="confirmation_summary.json">确认均值与区间</a> · <a href="frozen_protocol.json">冻结参数和哈希</a> · <a href="traditional_baseline.json">36 次 BM3D 对照</a></p></main><script>
function filter(mode){{document.querySelectorAll('article[data-mode]').forEach(e=>e.hidden=mode!=='all'&&e.dataset.mode!==mode);document.querySelectorAll('button[data-filter]').forEach(e=>e.classList.toggle('active',e.dataset.filter===mode));}}
document.querySelectorAll('button[data-filter]').forEach(e=>e.addEventListener('click',()=>filter(e.dataset.filter)));
document.querySelectorAll('input[type=range]').forEach(e=>e.addEventListener('input',()=>e.closest('article').querySelector('.overlay').style.width=e.value+'%'));
filter('random_quadratic');
</script></body></html>'''
    (DIRECTORY/'index.html').write_text(page, encoding='utf-8')
    documentation(rows, summary, development, traditional, resolution, negatives)
    # All local media/hrefs must resolve. HTML may reference .npy and .json too.
    import re
    refs = re.findall(r'(?:src|href)="([^"]+)"', page)
    missing = [ref for ref in refs if not (DIRECTORY/ref).exists()]
    if missing:
        raise ValueError(f'Missing gallery resources: {missing}')
    print('Built gallery:', len(gallery), 'cases;', len(refs), 'resolved resources', flush=True)


if __name__ == '__main__':
    main()
