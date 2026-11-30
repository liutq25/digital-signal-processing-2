"""Report blocks based only on completed, frozen v3 measurements."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent;E=ROOT/'results/extreme'


def content_extreme():
    reg=json.loads((E/'regression_summary.json').read_text(encoding='utf-8'))['groups'][0]
    verification=json.loads((E/'verification_summary.json').read_text(encoding='utf-8'))['groups']
    tile=json.loads((E/'tiling.json').read_text(encoding='utf-8'))['cases']
    rows=json.loads((E/'regression_metrics.json').read_text(encoding='utf-8'))
    gain=reg['gains']['Optimized_DRUNet_vs_V2_DRUNet'];ci=gain['image_bootstrap95']
    blocks=[]
    def p(s):blocks.append(('p',s))
    def h(s):blocks.append(('heading',s))
    def eq(key,latex):blocks.append(('equation',(key,latex)))
    def img(file,caption):blocks.append(('image',('../extreme/'+file,caption)))
    h('18 饱和截断感知恢复与推理优化')
    p(f'V3 沿用 V2 的谱估计与两个 CNN 权重，将饱和输入纳入恢复模型。全部38次已暴露的饱和近邻回归，公开 DRUNet 后端平均 PSNR 由 {reg["metrics"]["V2_DRUNet"]["psnr"]:.2f} 提升到 {reg["metrics"]["Optimized_DRUNet"]["psnr"]:.2f} dB，自训练后端由 {reg["metrics"]["V2_CourseCNN"]["psnr"]:.2f} 提升到 {reg["metrics"]["Optimized_CourseCNN"]["psnr"]:.2f} dB。改善来自测量模型和推理流程，没有重新训练、替换权重或混入参考图。未截断输入继续使用 V2 主线。')
    p('前面的19张 Kodak 图片在 V2 阶段首次用于项目确认，但在 V3 阶段已经暴露。V3 用0000～0007课程图像的16个观测做开发，再冻结四次更新、0.25中间区域边界及至少128个样本。旧38次属于回归；另用20261014+100×图像序号+重复序号生成76个新噪声实例，包含饱和条纹和饱和纯高斯各38次。新噪声验证仍使用这些已暴露的场景，不是未见图像验证。')
    eq('clipped',r'y=Q_8(\operatorname{clip}(z,0,1)),\quad z=x+s+n')
    p('强条纹与噪声会把部分观测压到0或1。直接减去正弦项无法抵消这个非线性变换，原来的白高斯噪声假设也不再成立；Haar MAD 在饱和区域往往低估噪声。Q8表示8 bit量化。本实现将内部量化点近似为原始测量值，将端点近似为0和1处的截断；忽略半个量化格1/510，因此并非精确量化似然求解。')
    p('第一步，用 V2 输出得到初始干净图预测，结合已估计条纹构成测量均值预测 μ。只选择四个预测测量均值都落在0.25～0.75的2×2 Haar单元，按通道汇集其对角高频系数并计算MAD。选择依据是预测均值，而不是实际噪声碰巧是否没有饱和，以减少直接按观测筛选造成的偏差。样本不足128则退回全图MAD；人工指定σ时跳过这一步。密集纹理与极端饱和仍可能使估计有偏。')
    p('不对“含噪图减CNN输出”的残差直接估计σ，因为CNN可能已经吸收一部分噪声，残差方差偏低。开发实验验证了这种偏差。也没有在每次迭代中递归缩小σ；全局噪声强度估计一次后固定，避免把条件均值中的噪声方差减少误认为原始噪声变小。')
    eq('lower_moment',r'\mathbb E[z\mid y=0]=\mu-\sigma\frac{\phi(\mu/\sigma)}{\Phi(-\mu/\sigma)}')
    eq('upper_moment',r'\mathbb E[z\mid y=1]=\mu+\sigma\frac{\phi((1-\mu)/\sigma)}{1-\Phi((1-\mu)/\sigma)}')
    p('φ和Φ分别是标准正态的密度与累积分布函数。黑端点表示潜在测量不大于0，白端点表示不小于1，因此以对应截断正态分布的条件均值替代端点；内部观测保持原值。以上公式可由高斯密度在半直线上的积分推导，计算中采用log-CDF避免尾部除法溢出，并单独处理σ=0。单元测试与SciPy截断正态的独立统计实现比较，验证条件均值、方差与极端尾部。')
    p('第二步，固定 V2 已通过验证的连续频率和二阶相位，用条件均值减去当前CNN预测作为目标，重新联合拟合所有RGB正余弦系数。加权最小二乘同时包含常数及平面趋势，重建时只减去周期部分。这样可逐步修正被截断压低的条纹幅值，不新增分量、不根据真实相位调参。')
    p('第三步，把潜在测量条件均值减去更新后的条纹输入同一个CNN，得到下一次干净图预测，重复固定四次。程序保存每次图像变化RMS和幅值，正式输出固定为第四次，不以每张图的PSNR挑选次数。它借鉴EM的潜变量思路，但CNN不是解析的M步，也没有证明目标或PSNR单调改善，应称截断感知交替恢复或近似EM思路。完全饱和的细节仍可能不可恢复。')
    labels={'clipped_close':'新噪声饱和条纹','clipped_gaussian':'新噪声饱和高斯'}
    groups=[('旧输入饱和回归',reg)]+[(labels[g['mode']],g) for g in verification]
    blocks.append(('table',(['组别','次数','V2 DRU','V3 DRU','V2 自训','V3 自训'],
                            [[label,str(g['n'])]+[f'{g["metrics"][k]["psnr"]:.2f}' for k in ['V2_DRUNet','Optimized_DRUNet','V2_CourseCNN','Optimized_CourseCNN']] for label,g in groups],
                            [1.8,.6,1.,1.,1.,1.])))
    p(f'旧输入回归的DRUNet配对平均增益为 {gain["mean"]:.2f} dB，按19张图像均值进行5000次bootstrap的95%区间为 [{ci[0]:.2f}, {ci[1]:.2f}] dB；超过0.1 dB改善 {gain["wins_over_point1"]}/38，下降超过0.1 dB {gain["losses_below_minus_point1"]}/38，最差增益 {gain["min"]:.2f} dB。区间仅描述这批已暴露图像，不是跨真实相机或未见场景的普遍保证。')
    for g in verification:
        value=g['gains']['Optimized_DRUNet_vs_V2_DRUNet'];interval=value['image_bootstrap95']
        p(f'{labels[g["mode"]]}的平均配对增益 {value["mean"]:.2f} dB，图像聚类bootstrap 95%区间 [{interval[0]:.2f}, {interval[1]:.2f}] dB；改善超过0.1 dB {value["wins_over_point1"]}/38，下降超过0.1 dB {value["losses_below_minus_point1"]}/38。所有案例均保留在新图库中。')
    img('summary.png','图 18 V3 全部38次回归与76次新噪声实例的统计及逐案增益')
    means={m:sum(r['metrics'][m]['psnr'] for r in rows)/len(rows) for m in ['V2_DRUNet','Sigma_only','Censored_old_sigma','Optimized_DRUNet']}
    p(f'同一38次回归的消融均值：V2 {means["V2_DRUNet"]:.2f} dB，仅修改噪声估计 {means["Sigma_only"]:.2f} dB，仅做四次潜在测量恢复且沿用旧σ {means["Censored_old_sigma"]:.2f} dB，两项共同使用 {means["Optimized_DRUNet"]:.2f} dB。这说明增加迭代次数本身不是充分条件，测量模型与噪声估计必须一致。')
    p(f'旧输入回归的噪声标准差平均绝对误差从 {reg["noise_mae"]["sigma_estimate"]*255:.2f}/255 降至 {reg["noise_mae"]["middle_sigma"]*255:.2f}/255。这里的真实σ只用于离线评估，从未传入正式自动恢复。')
    img('ablation.png','图 19 V3 测量恢复与噪声估计消融 真值σ仅用于评价')
    selection=json.loads((E/'visual_selection.json').read_text(encoding='utf-8'))['hero']
    img('cover.png',f'图 20 饱和高噪声回归的中位数增益场景 {selection["image"]} seed {selection["seed"]} 从左至右为输入 V2 V3')
    failure=min(rows,key=lambda row:row['metrics']['V2_DRUNet']['psnr'])
    p(f'另展示旧V2在38次饱和回归中PSNR最低的 {failure["image"]}，seed={failure["seed"]}。同一含噪输入从 {failure["metrics"]["V2_DRUNet"]["psnr"]:.2f} 恢复到 {failure["metrics"]["Optimized_DRUNet"]["psnr"]:.2f} dB。该场景按旧版最差成绩选取，用于解释饱和失配修复，不能替代全部案例的均值。这张图属于已暴露回归。')
    img('report_failure_repair.png','图 21 V2最差饱和回归案例的修复 从左至右为输入 V2 V3')
    p('分块推理的另一项改动不涉及输出质量。旧核心网格在图像边缘仍使用固定核心尺寸，却因缺少一侧上下文而没有用满单次输入预算。新划分将这部分预算用于输出核心：若整图已小于单次上下文上限，就只推理一次；较大图像则合并边缘核心。192像素DRUNet上下文、16像素自训练CNN上下文和8像素坐标对齐保持一致，单次输入上限仍为tile_size+2×halo。全图DSP的内存开销没有因此受到限制。')
    for t in tile:
        p(f'{t["shape"][0]}×{t["shape"][1]}、tile_size=128、halo=192 的四线程CPU诊断，CNN调用从 {t["v2_cnn_calls"]} 次减为 {t["optimized_info"]["cnn_calls"]} 次；分块时延 {t["v2_tiled_seconds"]:.3f}→{t["optimized_tiled_seconds"]:.3f} 秒，约 {t["speedup"]:.2f} 倍，整图时延 {t["full_seconds"]:.3f} 秒，输出相对整图最大误差 {t["max_error"]:.8g}。这是预热后各一次本机测量，并非稳定延迟分布或跨硬件加速保证。')
    img('tiling.png','图 22 相同上下文内存上限的分块调用与本机运行代价')
    p(f'截断迭代有额外代价。38次回归的DRUNet平均端到端时延为 {reg["seconds"]["V2_DRUNet"]:.3f}→{reg["seconds"]["Optimized_DRUNet"]:.3f} 秒，自训练后端为 {reg["seconds"]["V2_CourseCNN"]:.3f}→{reg["seconds"]["Optimized_CourseCNN"]:.3f} 秒。自动模式包含初始预测、修正σ后的预测及四次更新共六次CNN调用。消融Sigma_only复用了初始预测，其记录时延不是独立端到端时延，不用于加速比较。')
    h('19 新增实现运行与汇报表述')
    p('新入口 demo_optimized.py 保留两套CNN后端。明确观测由加性高斯噪声加周期干扰后截断到0～1时，才开启 --clipped。未截断数据省略该参数；天然周期纹理可以 --no-periodic。截断迭代仅允许周期减法strength为0或1，避免部分减法与完整条纹潜变量模型冲突。人工σ、迭代次数及分块尺寸都写入推理记录。真实图无干净参考时不计算PSNR。')
    blocks.append(('code','python demo_optimized.py --noisy "饱和含噪图.png" --clipped --cnn drunet --out results/my_clipped\npython demo_optimized.py --noisy "饱和含噪图.png" --clipped --cnn course --out results/my_course_clipped\npython demo_optimized.py --noisy "大图片.png" --tile-size 128 --out results/my_tiles\npython -m unittest test_censored_restoration test_final_pipeline test_restoration test_robust_spectral -v\npython benchmark_extreme.py --stage regression\npython benchmark_extreme.py --stage verification\npython benchmark_extreme.py --stage tiling\npython build_extreme_assets.py\npython audit_extreme.py'))
    p('恢复实现位于censored_restoration.py，边缘合并位于optimized_tiling.py。results/extreme保存冻结协议、38次回归、76次新噪声记录、原始观测和未量化恢复输出；index.html可离线筛选全部114次并逐案拖动对比。V2源码和冻结原始结果保留，两个模型权重SHA-256保持不变。')
    p('汇报可在联合谱估计之后补充：“当噪声和条纹被截断到纯黑纯白，测量模型变了；我们先减少饱和对噪声估计的影响，再以截断正态条件均值更新潜在测量，联合修正条纹幅值并交给CNN。四次固定更新的消融和新噪声实例证明了本次工程改进。”用未截断案例说明主线，用饱和案例说明深入点，并主动标明额外推理时间与场景暴露范围。')
    p('仍可深挖但本次没有宣称完成的方向包括真实相机干扰数据、空间变化幅值、超二阶相位、密集摩尔纹、全图DSP内存约束和独立场景的统计评测。0.5 cycles/image近邻诊断中的两个漏检仍保留；不能为了声称“完美”而放宽门槛后隐藏误删风险。')
    limited=next(r for r in json.loads((E/'verification_metrics.json').read_text(encoding='utf-8')) if r['image']=='kodim19.png' and r['seed']==20262514 and r['mode']=='clipped_close')
    p(f'一个具体的剩余瓶颈是新噪声案例kodim19，seed=20262514：三个分量的中心频率均落入0.5 cycles/image匹配容差，但近邻两项的二阶相位系数平均绝对误差约为0.55和0.59，DRUNet仅由 {limited["metrics"]["V2_DRUNet"]["psnr"]:.2f} 提升到 {limited["metrics"]["Optimized_DRUNet"]["psnr"]:.2f} dB。分量检出并不保证相位曲面准确；V3固定相位只更新幅值，无法直接修正这类偏差。后续可研究截断模型下的联合相位更新和多起点优化，但需要重新冻结算法并以新的独立场景评测，不能用这个已暴露案例调参后声称泛化成功。')
    p('统计建模背景：Alessandro Foi，Clipped noisy images: heteroskedastic modeling and practical denoising，Signal Processing 89，2609～2629，2009，doi:10.1016/j.sigpro.2009.04.035；作者资料页 https://webpages.tuni.fi/foi/sensornoise.html 。该文讨论截断引起的偏置及信号相关噪声。本项目采用条件高斯潜变量与CNN交替更新，不是该文同态变换算法的复现。')
    return blocks
