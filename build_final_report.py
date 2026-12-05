"""Create a detailed Chinese report from recorded results, using bundled Python."""
import json
from pathlib import Path
from statistics import fmean
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent; D=ROOT/'results/final'
OUT=ROOT/'项目最终实现与汇报详解.docx'
def load(name):return json.loads((D/name).read_text(encoding='utf-8'))
def num(value):return f'{value:.2f}'


def content():
    summary=load('confirmation_summary.json'); rows=load('confirmation_metrics.json');g={r['mode']:r for r in summary['groups']}
    train=json.loads((ROOT/'results/course_training/training_summary.json').read_text())
    regression=load('regression_metrics.json');native=load('resolution_diagnostic.json');tile=load('tiling_diagnostic.json')
    negative=load('negative_diagnostic.json')['cases'];spacing=load('spacing_diagnostic.json')['cases']
    close=g['close'];gain=close['gains']['Joint_DRUNet_vs_V1_DRUNet']; ci=gain['image_bootstrap95']
    blocks=[]
    def heading(text):blocks.append(('heading',text))
    def p(text):blocks.append(('p',text))
    def table(headers,data,widths=None):blocks.append(('table',(headers,data,widths)))
    def image(name,caption):blocks.append(('image',(name,caption)))
    def eq(key,latex):blocks.append(('equation',(key,latex)))
    def code(text):blocks.append(('code',text))
    heading('1 项目结论与汇报主线')
    p('本项目研究彩色变频周期条纹与随机噪声共同存在时的图像恢复。我们先用数字信号处理方法估计可解释的条纹模型，再用 CNN 恢复残余随机噪声。最终实现采用连续二阶相位、多分量条件联合拟合和空间验证；同时训练了一个轻量 CNN，保留公开预训练 DRUNet 作为高质量后端。')
    p(f'V2阶段冻结参数后，在19张当时未参与本项目调参的图像上完成152个合成案例。近邻条纹组平均PSNR由旧版 {num(close["metrics"]["V1_DRUNet"]["psnr"])} dB 提升到 {num(close["metrics"]["Joint_DRUNet"]["psnr"])} dB，仅DRUNet为 {num(close["metrics"]["CNN_only"]["psnr"])} dB，自训练CNN配合联合DSP为 {num(close["metrics"]["Joint_CourseCNN"]["psnr"])} dB。饱和输入的V3拓展见第18章。汇报应以同图消融与全部案例统计为证据。')
    image('cover.png','图 1 同一近邻条纹观测的输入 旧版 新版对比 首图按 19 个高噪声案例的配对增益取中位数')
    p('建议项目题目为“基于条件联合谱估计与噪声条件 CNN 的混合干扰图像恢复”。自主贡献包括连续相位估计、近邻分量联合优化、误删防护、训练和评测流程。可称为课程层面的改进与实现；没有文献优先权验证，不能宣称首次提出或达到领域最先进水平。')
    heading('2 观测模型与数字信号处理含义')
    eq('observation',r'y=x+s+n')
    p('y 是输入观测，x 是干净图像，s 是结构化条纹，n 是零均值独立高斯噪声。干净图像仅用于生成合成噪声和离线评价，恢复接口不接收 x。实际部署只需要一张含噪 RGB 图片，可自动估计噪声强度或手动指定。')
    eq('phase',r'\theta_r(u,v)=2\pi(k_{y,r}u+k_{x,r}v+q_{yy,r}u^2+q_{xx,r}v^2+q_{xy,r}uv)')
    p('归一化坐标 u=i/H−0.5、v=j/W−0.5，频率单位是 cycles/image，即整幅图像中的周期数。k 表示中心频率，q 表示随位置变化的相位曲率。一阶相位描述直条纹，二阶项可以描述轻微弯曲或扫频条纹。三通道共享相位轨迹，但各自具有独立幅值和初相，因此能处理彩色干扰。')
    eq('rgb',r's_c(u,v)=\sum_{r=1}^{K}\left[a_{r,c}\cos\theta_r(u,v)+b_{r,c}\sin\theta_r(u,v)\right]')
    p('用正弦和余弦系数表示幅相，使给定相位后的幅值估计成为线性最小二乘。幅值为两系数平方和的平方根；初相可以由 atan2(−b,a) 求得。不同分量的中心频率很近时，条纹之间会形成拍频，FFT 峰可能合并或互相污染。这个现象正是旧版漏检的主要来源。')
    p('对离散采样而言，超出 Nyquist 的频率会混叠；相差共轭符号的正弦模型表示同一个实信号。因此检测只搜索半个频谱，参数匹配也同时考虑正负频率。这里的频率分辨效果依赖相位模型、全局空间一致性和信噪比，不能推广为任意信号的超分辨保证。')
    heading('3 FFT 初值与线性幅相估计')
    image('pipeline.png','图 2 最终处理流程 FFT 仅用于提出候选 减去条纹由连续模型重建完成')
    p('首先拟合并去除一阶平面趋势，再施加二维 Hann 窗，以降低边界不连续引起的谱泄漏。对 RGB 的 FFT 幅度取通道均值，利用 9×9 环绕中值滤波估计局部谱底；候选峰必须高于谱底 6 倍，并且是 3×3 局部极大值。忽略中心半径 6 cycles/image 内的低频，以降低对场景明暗变化的影响。')
    p('谱峰只是初始化依据。整频点陷波只能删除少数 FFT 栅格，对非整数频率泄漏和二阶变频条纹不充分。最终方法在连续频率空间内估计条纹，把模型在每个像素重建后相减。每轮最多检查 8 个强候选，最多接受 6 个分量。')
    eq('coefficients',r'B^*=(A^TWA+\varepsilon I)^{-1}A^TWY')
    p('A 的前三列为常数、水平和垂直坐标，之后按分量依次添加 cosθ 和 sinθ；Y 是像素数乘三通道的观测矩阵，W 是 Hann 权重。实现用线性方程求解而不显式求逆。ε=10⁻¹⁰ 仅用于缓解数值退化，不能理解为强正则先验。最终只减去周期列的贡献，平面趋势保留在图像中。')
    heading('4 条件联合拟合与变量投影')
    p('旧版对顺序相减后的残差独立拟合新分量，并在已接受峰附近排除 3 个频率周期。这会直接挡住真实的近邻频率；第一个分量参数受到第二个分量污染时，后续拟合还会放大误差。新版每增加一个候选，都回到原始观测，联合调整已有分量和新分量，比较增加候选前后的预测收益。')
    eq('objective',r'E(p)=\frac{\left\|W^{1/2}(Y-A(p)B^*(p))\right\|_F^2}{\sum_i w_i}')
    p('把线性系数 B 在每次相位参数更新时直接解出，仅对每个分量的五个非线性相位参数优化，这就是变量投影。L-BFGS-B 使用解析梯度，每次最多 100 次迭代。候选新频率可在初值 ±1.5 cycles/image 内搜索，已有频率可移动 ±0.65；曲率限制在 [−6,6]。新增分量的曲率半径为 6，已有分量为 2。参数尺度固定，所有图像使用同一配置。')
    p('解析梯度来自加权残差与相位导数的乘积。最小二乘最优系数满足残差与基函数正交，线性最优系数的隐式导数项因此消去；实际极小岭项使其成为高精度近似，已有有限差分测试验证数值一致。相位对五个参数的导数分别为 2πu、2πv、2πu²、2πv²、2πuv。相较每个参数反复有限差分，这减少了线性求解次数。')
    p('候选排除半径缩至 0.65，接受模型内的中心频率间距至少为 0.5。当单峰单分量拟合无法通过验证，且尚未接受分量时，会沿两个坐标方向尝试 ±0.8 的双分量初始化，处理合并谱峰。双分量成功并不意味着有两根独立尖峰，而是联合模型获得了可验证收益。最终用最多 80,000 个像素做联合精修，再用全图估计幅相。')
    image('spectral_evidence.png','图 3 恢复前后的窗口频谱与估计干扰 两张频谱使用相同颜色范围 干扰显示加 0.5 便于观看')
    heading('5 防止过拟合与空间验证')
    p('优化像素和候选验证像素来自固定种子的随机空间划分，最多分别使用 20,000 和 8,000 个不同像素。避免按固定步长抽样造成条纹混叠。每个候选必须同时满足模型矩阵条件数不超过 10⁵、RGB 幅值均方根至少 0.035、完整模型在验证像素上的 MSE 改善至少 0.0004。这里 MSE 使用归一化 RGB 像素值。')
    p('再把验证像素分为四象限。整体模型必须在至少三个象限各获得超过 0.0001 的 MSE 收益；每个分量还要在减去其他分量后独立做象限幅相拟合，至少三个象限的系数方向余弦不小于 0.75、投影幅值比不小于 0.35。这使模型倾向于全局稳定的干扰。')
    p('完整模型的象限收益检查十分必要：两个伪分量可能在局部纹理之外互相抵消，导致单分量条件幅相看似一致。新增检查在局部纹理回归测试中阻止了这类误删。验证样本仍用于自适应候选选择，最终精修又使用更多像素，因此它是模型选择规则，不是对最终误差的严格独立统计证明。真正的泛化证据来自冻结后的新图确认。')
    image('negative.png','图 4 全局天然周期纹理会被误判 局部周期纹理被保护 两者均为明确的负例诊断')
    p(f'全局天然正弦纹理负例删除 RMS={negative[0]["removed_rms"]:.4f}，处理后相对真实纹理参考的 PSNR 为 {negative[0]["psnr_after"]:.2f} dB。单幅观测无法判断同一个正弦分量来自纹理还是噪声。实际织物、栅栏或建筑重复纹理应关闭周期处理，或降低 strength，保留人工判断。')
    heading('6 自训练 CNN 的实现与训练')
    p('CourseCNN 从随机初始化开始训练，不导入预训练权重，不进行教师蒸馏。输入为 RGB 和一张常量 σ 图，共四通道；头部为 3×3 卷积加 ReLU，将通道数增到 32；中间有三个残差块，每块两层 3×3 卷积；尾部三通道卷积预测噪声，从输入 RGB 中减去预测值得到恢复图。残差块分支缩放为 0.1，卷积边界采用复制填充。')
    eq('cnn',r'\hat{x}=z-N_\theta([z,\hat{\sigma}])')
    p('网络总参数量为 57,539。尾层初始化为零，因此第 0 步近似直接输出输入；固定验证 PSNR 从 17.79 dB 提升至 27.58 dB。训练只学习高斯噪声先验，条纹由 DSP 显式建模，这使两个模块的职责和消融更清楚。')
    table(['训练项目','固定设置'],[
        ['数据划分','0000～0029 共30张训练；0030～0039 共10张验证；0040～0067及新增Kodak不训练'],
        ['采样与增强','48×48随机裁剪；90度旋转与水平翻转；batch 8'],
        ['优化','AdamW；初始学习率0.001；权重衰减0.0001；梯度范数上限1'],
        ['噪声与损失','一半选25/255或50/255，一半均匀采样5～60/255；未裁剪预测与干净图MSE'],
        ['训练与选模',f'2000步；余弦学习率至0.00002；每100步验证；选择第1600步；CPU约{train["total_seconds"]:.1f}秒']],[1.15,5.25])
    image('training.png','图 5 自训练验证曲线与训练损失 只根据验证集选择权重')
    p('既有 data/test_clean 目录中的图被重新定义为课程内部训练与验证划分，不能继续把这个划分叫作标准 CBSD68 测试。新增 19 张 Kodak 图不参与该 CNN 的训练和选模。训练协议、图像哈希、损失记录和权重哈希均已保存。')
    heading('7 高质量后端与噪声估计')
    p('DRUNet 使用作者公开的彩色预训练权重及残差 U-Net 实现，输入同样是 RGB 加 σ 图。当前配置的各层通道为 64、128、256、512，各阶段有四个残差块，通过三次下采样和上采样融合多尺度特征。我们使用其去噪器前向推理，没有实现 DPIR 原论文中的完整 HQS 迭代框架，不能把整个项目称为复现完整 DPIR。模型出处为 cszn/DPIR 官方仓库。')
    p(f'近邻确认组中，联合 DSP 加 DRUNet 平均领先联合 DSP 加 CourseCNN {close["gains"]["Joint_DRUNet_vs_Joint_CourseCNN"]["mean"]:.2f} dB。高质量展示采用 DRUNet，自主 CNN 用来证明训练、网络设计和部署能力，并给出速度与质量对照。不能把预训练网络的训练成果归为本课程独立训练成果。')
    eq('sigma',r'\hat{\sigma}=\frac{\operatorname{median}|HH-\operatorname{median}(HH)|}{0.67448975}')
    p('条纹相减后，用对角 Haar 高频系数的中位绝对偏差估计随机噪声 σ。2×2 系数为 (左上−右上−左下+右下)/2，对独立同方差高斯噪声保持方差。先按通道去中位数，再汇总估计。该估计面对丰富高频纹理、压缩和相关噪声可能偏高，可用 --sigma 手动指定。正式对照使用相同的自动估计流程，没有用真实 σ 帮最终方法。')
    heading('8 冻结实验协议与结果')
    p('开发诊断使用既有 0000～0007 图像，近邻条纹 38 个真实分量：V1 找回 24 个，新版 38 个；纯高斯 16 次均未检出周期分量。另有原版三个失败图用于回归。这些已经暴露的图像都不能被称为新的泛化验证。')
    p('V2阶段随后冻结核心源码、参数和两个模型权重，使用当时未参与本项目调参的19张Kodak图。原本已用过的04、05、08、21、23被排除。每图两个固定种子对应σ=25/255、50/255，四种条件为纯高斯、分离变频条纹、近邻变频条纹、饱和量化后的近邻条纹，共152个观测。每图含两或三个彩色分量，近邻间距均匀采样1～3.5 cycles/image，曲率随机采样，图像长边缩至256。这些场景后来已暴露给V3检查，不能再次称为V3的未见图像。')
    p('所有方法处理相同观测并使用统一 RGB PSNR 与 SSIM。饱和模式先把观测裁剪到 [0,1] 并量化到 8 bit；其他模式保留浮点负值及大于 1 的值供算法处理。指标在裁剪输出后计算，PNG 仅用于可视化；保存 observation.npy 避免展示时的裁剪和量化掩盖输入差异。公开 DRUNet 的原训练图交集未独立核验。')
    labels={'gaussian':'纯高斯','separated':'分离条纹','close':'近邻条纹','clipped_close':'饱和近邻'}
    table(['条件 38次','输入','仅DRU','V1 DRU','联合自训','联合DRU'],[[labels[mode]]+[num(g[mode]['metrics'][key]['psnr']) for key in ('Input','CNN_only','V1_DRUNet','Joint_CourseCNN','Joint_DRUNet')] for mode in ('gaussian','separated','close','clipped_close')],[1.30,1.02,1.02,1.02,1.02,1.02])
    image('summary.png','图 6 四类条件的完整平均 PSNR DRU 表示公开预训练 DRUNet')
    p(f'近邻组平均 SSIM：仅 DRUNet {close["metrics"]["CNN_only"]["ssim"]:.4f}，V1 加 DRUNet {close["metrics"]["V1_DRUNet"]["ssim"]:.4f}，联合 DSP 加自训练 CNN {close["metrics"]["Joint_CourseCNN"]["ssim"]:.4f}，联合 DSP 加 DRUNet {close["metrics"]["Joint_DRUNet"]["ssim"]:.4f}。SSIM由scikit-image对RGB三通道计算，data_range固定为1，使用默认窗口设置。')
    p(f'近邻组新版相对 V1 平均增益 {gain["mean"]:.2f} dB，按图像聚类的 5,000 次配对 bootstrap 95% 区间为 [{ci[0]:.2f}, {ci[1]:.2f}] dB，超过 0.1 dB 的改善为 {gain["wins_over_point1"]}/38，下降超过 0.1 dB 为 {gain["losses_below_minus_point1"]}/38。同一图的两个噪声实例有关联，因此按图像均值重采样，不能把 38 次当成 38 张独立图。')
    heading('9 参数恢复与分辨能力')
    p('将估计中心频率与合成真值做一对一最小代价匹配，同时考虑共轭符号；匹配容差为 0.5 cycles/image。曲率误差必须随频率共轭一起翻转符号。这个评价衡量是否找到真实条纹，而不只看图像变平滑。未匹配真分量计为漏检，多检分量计为假阳性，所有案例保留。')
    table(['条件','真实分量','V1匹配','联合匹配','联合检出'],[[labels[mode],str(g[mode]['detection']['Joint']['expected']),str(g[mode]['detection']['V1']['matched']),str(g[mode]['detection']['Joint']['matched']),str(g[mode]['detection']['Joint']['detected'])] for mode in ('gaussian','separated','close','clipped_close')],[1.6,1.2,1.2,1.2,1.2])
    errors=[e for row in rows if row['mode']=='close' for e in row['matching']['Joint']['errors']]
    p(f'近邻组成功匹配分量的平均中心频率误差为 {fmean(e["frequency_cycles"] for e in errors):.4f} cycles/image，平均曲率系数 MAE 为 {fmean(e["curvature_mae"] for e in errors):.4f}。分量恢复率高不代表无偏估计，也不代表真实图噪声参数都已知。')
    image('paired_and_parameters.png','图 7 全部 38 个近邻观测的配对质量与匹配参数误差')
    image('spacing.png','图 8 平坦场景中的间距诊断 每个间距三个种子两个噪声水平 共六个实例')
    p('额外扫频从 0.5 到 6 cycles/image，只用于边界诊断。0.5间距的六个观测共有12个真实分量，旧版匹配6个，新版匹配10个，仍有两个未匹配；1～6间距的本次控制实例中新版全部匹配。分量曲率不同可能提供更多空间可辨信息，所以中心频率间距并不是唯一决定因素。完全重叠或几乎共线的分量、极弱幅值、幅值随位置强烈改变，以及超出二阶模型的条纹都可能失败。不能把有限控制实验解释为所有近邻干扰都能完美分离。')
    heading('10 传统基线与运行代价')
    p('在 19 个高噪声近邻案例以及同图饱和版本中比较 BM3D 和 DRUNet。两者接收完全相同的联合 DSP 输出和相同 σ，使用 RGB BM3D 的默认 normal profile 和四线程，从而控制前端差异。BM3D 将相似块组成三维组并在变换域协同滤波，是有实际竞争力的传统基线，不采用故意较弱的均值滤波来夸大提升。')
    for t in summary['traditional']['groups']:
        p(f'{labels[t["mode"]]}的19次对照：联合 BM3D {t["bm3d_psnr"]:.2f} dB，联合 DRUNet {t["drunet_psnr"]:.2f} dB；包含 DSP 的平均时间分别为 {t["bm3d_seconds"]:.3f} 秒和 {t["drunet_seconds"]:.3f} 秒。')
    image('speed_and_bm3d.png','图 9 同次运行的 CPU 时延与 BM3D 对照 时间受机器环境影响')
    p(f'近邻组四线程 CPU 平均端到端时延：V1 加 DRUNet {close["seconds"]["V1_DRUNet"]:.3f} 秒，联合 DSP 加 DRUNet {close["seconds"]["Joint_DRUNet"]:.3f} 秒，联合 DSP 加自训练 CNN {close["seconds"]["Joint_CourseCNN"]:.3f} 秒。更复杂的联合估计可能增加 DSP 时间，不能只报告 CNN 前向时间来声称整个系统更快。')
    heading('11 多图与原失败案例回归')
    p('展示图库默认包含全部 19 张高噪声近邻条纹图，也可切换全部 152 次观测、旧版或单 CNN 基线以及两种 CNN 后端。文档抽取图像序号排序后的固定六张图，展示输入、旧版和新版，以覆盖场景差异。图库保留完整六种方法与同位置中心裁剪；完整案例与种子均可核对。')
    fixed = load('visual_selection.json').get('report_examples')
    if fixed is None:
        fixed = [path.name for path in sorted(D.glob('report_comparison_*.png'))]
    for i,name in enumerate(fixed):
        image(name,f'图 {10+i} 固定序号场景对比 从左至右为输入 V1加DRUNet 联合加DRUNet 完整六方法与裁剪见图库')
    table(['原失败图','V1分量','新版分量','V1 PSNR','新版 PSNR'],[[r['image'],f'{r["matching"]["V1"]["matched"]}/{len(r["truth"])}',f'{r["matching"]["Joint"]["matched"]}/{len(r["truth"])}',num(r['metrics']['V1_DRUNet']['psnr']),num(r['metrics']['Joint_DRUNet']['psnr'])] for r in regression],[1.3,1.15,1.15,1.4,1.4])
    p('0050、0054、0067 的三个旧版漏检观测都恢复了全部真实分量。它们用于排查和回归，不能纳入新增冻结图像的泛化成绩。无需隐去旧失败；展示失败机制和修复验证能体现工程深度。')
    image('report_regression_0050.png','图 16 已暴露的 0050 失败修复回归 另外两例见交互图库')
    heading('12 原始分辨率与分块推理')
    image('native.png','图 17 768乘512摩托车图的近邻条纹回归 采用已暴露图片与条纹参数')
    p(f'该原始分辨率案例的输入为 {native["input_metrics"]["psnr"]:.2f} dB，V1 为 {native["outputs"]["V1"]["metrics"]["psnr"]:.2f} dB，新版为 {native["outputs"]["Joint"]["metrics"]["psnr"]:.2f} dB。它证明当前实现可处理该尺寸，但只是一个补充案例，不能代替多图高分辨率统计。')
    p('DSP 仍在全图上估计空间相位，CNN 可分块处理。每块带上下文，恢复后只保留中心核心区；DRUNet 上下文为 192 像素，自训练 CNN 为 16 像素，所有坐标对齐到 8 的倍数。整图只估计一次 σ，避免逐块噪声水平跳变。此选项限制 CNN 中间激活内存，没有限制全图 DSP 特征矩阵内存，也不保证加速。')
    p(f'401×473 非整倍数测试，核心块128、上下文192：分块与整图最大像素误差为 {tile["max_error"]:.8g}，平均误差为 {tile["mean_error"]:.8g}；整图 {tile["full_seconds"]:.3f} 秒，分块 {tile["tiled_seconds"]:.3f} 秒。边界、填充和核心裁剪验证均通过。')
    heading('13 上台汇报顺序与讲解要点')
    table(['时间','展示内容','讲解目的'],[
        ['0～1分钟','多图滑块先展示近邻条纹输入与新版','交代混合噪声问题和明显视觉变化'],
        ['1～3分钟','观测模型 相位模型 FFT和频谱前后','解释条纹集中在谱域 变频条纹需要连续模型'],
        ['3～5分钟','旧版漏检 联合模型 空间验证','解释为什么近邻频率被排除 如何避免过拟合'],
        ['5～6分钟','自训练结构与训练曲线','说明CNN职责和自主训练证据'],
        ['6～8分钟','152次统计 参数恢复 BM3D对照','用同图消融与统计证明贡献'],
        ['8～10分钟','原始分辨率 纹理负例 结论','说明部署能力与明确边界']],[1.0,2.8,2.6])
    p('开场可说：“我们处理周期性变频条纹和随机噪声共存的图像。仅 CNN 会留下条纹，原来的独立拟合又会漏掉近邻分量。因此我们把连续谱估计、条件联合拟合和 CNN 随机噪声恢复组合起来，并用冻结实验验证。”随后直接拖动同一案例滑块，避免先讲多页公式而听众看不到问题。')
    p('介绍结果时必须同时说出数据量、噪声类型和模型来源。使用自训练后端时说明57,539个参数及训练划分；使用DRUNet时说明它是公开预训练后端。天然周期纹理负例最好主动展示，这说明我们知道模型的可辨识边界，并提供关闭条纹处理的实际控制。')
    heading('14 答辩问题与准确回答')
    questions=[
        ('为什么先 DSP 后 CNN','强条纹属于有结构的确定性分量，用相位模型能显式估计；去掉它之后，残余更接近 CNN 训练的高斯噪声。仅 DSP 保留随机噪声，仅 CNN 在混合噪声上明显落后，消融验证了分工。'),
        ('课程中的 DSP 在哪里','FFT、采样与混叠、Hann窗和谱泄漏、连续频率与二阶相位、加权最小二乘、正弦重建、Haar高频MAD都是实际执行的信号处理步骤，可以对应到源码。'),
        ('创新是什么','课程层面改进是把近邻分量放回原观测条件联合拟合，缩小候选盲区、尝试合并峰拆分，并用整体分区收益防止互相抵消伪分量。创新程度不能等同于经过文献检索证明的首创。'),
        ('为何不能全靠自训练网络','小模型和30张图训练能得到明确去噪收益，但新图平均质量仍低于公开大模型。给出两套后端的配对结果，可以同时体现自主实现和高质量展示，避免把公开训练贡献据为己有。'),
        ('是否用干净图调每张图的参数','恢复函数只接收观测，正式运行使用固定全局配置。干净图用于合成和算指标，真实相位只用于匹配评分，没有传给恢复器。开发图用于调规则，冻结后新图仅用于确认。'),
        ('PSNR 很高是否就一定好看','PSNR 是像素误差指标，因此还报告SSIM、同位置裁剪、频谱和真实分量参数误差。图像过平滑可能掩盖细节，所以所有对比使用相同输入及相同裁剪区域。'),
        ('真实手机照片一定有效吗','没有完成真实相机条纹、压缩或Poisson噪声数据评测，不能保证。可运行接口和人工参数调节已经提供，下一步应收集明确来源的实拍干扰数据并按噪声类型验证。'),
        ('为何近邻频率还会不可分','若多个分量轨迹几乎相同，基函数矩阵会病态；弱信号还可能被自然纹理淹没。中心间距、曲率差异、空间支持和噪声共同决定辨识，不能只凭一个FFT峰判断真实分量数。'),
        ('如何防止误删建筑或织物','空间检查能保护部分局部纹理，但全局周期纹理可与干扰完全同形。提供 --no-periodic 和 --strength，按场景决定条纹处理，且在报告中保留误删负例。'),
        ('是否复现深度展开或完整DPIR','当前主线为显式DSP估计加CNN恢复，不是端到端深度展开，也不是完整DPIR的HQS迭代。课程要求DSP加CNN已经满足，不应混用原始方案中未落地的名词。')]
    for question,answer in questions:p(question+'。'+answer)
    heading('15 运行方式与实验复核')
    p('当前 Windows CPU 环境已完成训练和实验，已有权重可直接使用。项目 Python 为 Anaconda 的3.13.5，PyTorch为2.12.0+cpu，统一四线程。入口在项目根目录，路径含中文时按示例加引号。输入为RGB图像，周期模式要求高宽至少16像素。')
    code('python demo_final.py --noisy "你的含噪图片.png" --cnn drunet --out results/my_photo\npython demo_final.py --noisy "你的含噪图片.png" --cnn course --out results/my_course\npython demo_final.py --noisy "天然重复纹理.png" --no-periodic --sigma 25 --out results/texture\npython demo_final.py --noisy "大图片.png" --tile-size 256 --strength 0.7 --out results/tiled')
    p('真实图片输出 restored.png 和 inference.json，包含噪声估计及条纹参数，不输出没有干净参考依据的 PSNR。σ命令参数单位为0～255；内部归一化为0～1。模型本身默认CPU推理，无需CUDA。')
    code('python -m unittest test_final_pipeline test_restoration test_robust_spectral -v\npython benchmark_final.py --stage development\npython benchmark_final.py --stage regression\npython benchmark_final.py --stage confirmation\npython benchmark_final_extensions.py\npython build_final_assets.py\npython audit_final.py')
    p('确认实验会核对冻结源码、图片与权重哈希，配置变化会拒绝静默复用已暴露确认集。训练脚本为 train_course_cnn.py，首次运行需要不存在同名课程权重，防止覆盖；重训应在独立副本运行并重新声明实验版本。图库可直接打开 results/final/index.html，无需网络；上台前检查浏览器缩放、图片加载和筛选。')
    table(['模块','职责'],[['joint_spectral.py','条件联合相位优化 变量投影 空间验证'],['tiny_cnn.py 与 train_course_cnn.py','自训练轻量CNN 网络与训练'],['final_restoration.py 与 demo_final.py','双后端 原始分辨率 分块与真实图入口'],['benchmark_final.py','开发诊断 回归 冻结152次验证'],['results/final 与 results/course_training','完整指标 原始观测 哈希 训练记录 图库']],[2.4,4.0])
    heading('16 成果边界与资料来源')
    p('当前已经完成的是受控合成混合噪声恢复、自训练CNN、公开CNN后端对照、传统BM3D对照、近邻频率诊断、原始分辨率案例、分块一致性及天然纹理负例。没有完成真实相机去噪、多设备统计、强非平稳幅值干扰或完整官方数据集评测。这些范围应随结果一起陈述，不能把演示中的明显改善扩写为任意图片都能完美恢复。')
    p('如果继续深入，优先增加可核验的实拍条纹数据，扩充训练图来源并重新隔离训练与测试，再考虑空间变化幅值模型或把可微 DSP 模块接入 CNN 联合训练。新增模型需要新的冻结确认集，不能用目前152次结果边看边调后继续称为未见验证。')
    heading('17 资料来源')
    p('DRUNet和DPIR作者代码：https://github.com/cszn/DPIR 。论文 Plug-and-Play Image Restoration with Deep Denoiser Prior 由 Kai Zhang 等提出，代码中的预训练去噪器在本项目中作为模块使用。')
    p('BM3D作者项目页：https://webpages.tuni.fi/foi/GCF-BM3D/ 。本项目采用Python bm3d_rgb作为传统RGB对照，具体版本与依赖见环境及既有扩展实验记录。')
    p('Kodak图像来源：https://r0k.us/graphics/kodak/ 。本次下载与图像哈希见 data/final_kodak/PROVENANCE.json；正式训练和确认协议分别见 results/course_training/training_protocol.json 与 results/final/frozen_protocol.json。')
    if (ROOT/'results/extreme/verification_summary.json').exists():
        from extreme_report_content import content_extreme
        blocks.extend(content_extreme())
    return blocks


def run_math(text):
    node=OxmlElement('m:r');t=OxmlElement('m:t');t.text=text;node.append(t);return node
def sub(base,index):
    n=OxmlElement('m:sSub');e=OxmlElement('m:e');e.append(run_math(base));s=OxmlElement('m:sub');s.append(run_math(index));n.extend([e,s]);return n
def sup(base,power):
    n=OxmlElement('m:sSup');e=OxmlElement('m:e')
    for item in ([run_math(base)] if isinstance(base,str) else base):e.append(item)
    s=OxmlElement('m:sup');s.append(run_math(power));n.extend([e,s]);return n
def sub_sup(base,index,power):
    n=OxmlElement('m:sSubSup');e=OxmlElement('m:e')
    for item in base:e.append(item)
    s=OxmlElement('m:sub');s.append(run_math(index));p=OxmlElement('m:sup');p.append(run_math(power));n.extend([e,s,p]);return n
def fraction(top,bottom):
    n=OxmlElement('m:f');num=OxmlElement('m:num');den=OxmlElement('m:den')
    for item in top:num.append(item)
    for item in bottom:den.append(item)
    n.extend([num,den]);return n
def equation(doc,key):
    paragraph=doc.add_paragraph();paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before=Pt(8);paragraph.paragraph_format.space_after=Pt(10)
    math=OxmlElement('m:oMath');r=run_math
    if key=='observation':items=[r('y = x + s + n')]
    elif key=='phase':items=[sub('θ','r'),r('(u,v) = 2π('),sub('k','y,r'),r('u + '),sub('k','x,r'),r('v + '),sub('q','yy,r'),sup('u','2'),r(' + '),sub('q','xx,r'),sup('v','2'),r(' + '),sub('q','xy,r'),r('uv)')]
    elif key=='rgb':
        nary=OxmlElement('m:nary');props=OxmlElement('m:naryPr');char=OxmlElement('m:chr');char.set(qn('m:val'),'∑');loc=OxmlElement('m:limLoc');loc.set(qn('m:val'),'undOvr');props.extend([char,loc]);nary.append(props)
        for tag,text in [('sub','r=1'),('sup','K')]:node=OxmlElement('m:'+tag);node.append(r(text));nary.append(node)
        e=OxmlElement('m:e')
        for item in [r('['),sub('a','r,c'),r('cos '),sub('θ','r'),r('(u,v) + '),sub('b','r,c'),r('sin '),sub('θ','r'),r('(u,v)]')]:e.append(item)
        nary.append(e);items=[sub('s','c'),r('(u,v) = '),nary]
    elif key=='coefficients':items=[sup('B','*'),r(' = '),sup([r('('),sup('A','T'),r('WA + εI)')],'−1'),sup('A','T'),r('WY')]
    elif key=='objective':items=[r('E(p) = '),fraction([sub_sup([r('‖'),sup('W','1/2'),r('(Y − A(p)'),sup('B','*'),r('(p))‖')],'F','2')],[r('∑'),sub('w','i')])]
    elif key=='cnn':items=[r('x̂ = z − '),sub('N','θ'),r('([z,σ̂])')]
    elif key=='sigma':items=[r('σ̂ = '),fraction([r('median | HH − median(HH) |')],[r('0.67448975')])]
    elif key=='clipped':items=[r('y = '),sub('Q','8'),r('(clip(z,0,1)),    z = x + s + n')]
    elif key=='lower_moment':items=[r('E[z | y = 0] = μ − σ '),fraction([r('φ(μ/σ)')],[r('Φ(−μ/σ)')])]
    elif key=='upper_moment':items=[r('E[z | y = 1] = μ + σ '),fraction([r('φ((1−μ)/σ)')],[r('1 − Φ((1−μ)/σ)')])]
    else:raise ValueError(key)
    for item in items:math.append(item)
    paragraph._p.append(math)


def add_table(doc,headers,rows,widths):
    table=doc.add_table(rows=1,cols=len(headers));table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
    widths=widths or [6.4/len(headers)]*len(headers)
    for cell,text in zip(table.rows[0].cells,headers):cell.text=str(text)
    for row in rows:
        for cell,text in zip(table.add_row().cells,row):cell.text=str(text)
    for i,row in enumerate(table.rows):
        props=row._tr.get_or_add_trPr();nosplit=OxmlElement('w:cantSplit');props.append(nosplit)
        if i==0:props.append(OxmlElement('w:tblHeader'))
        for j,cell in enumerate(row.cells):
            cell.width=Inches(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tc=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
            for side in ['top','left','bottom','right']:
                n=OxmlElement('w:'+side);n.set(qn('w:val'),'single');n.set(qn('w:sz'),'4');n.set(qn('w:color'),'D9D9D9');borders.append(n)
            tc.append(borders);shading=OxmlElement('w:shd');shading.set(qn('w:fill'),'17365D' if i==0 else ('F0F4F8' if i%2 else 'FFFFFF'));tc.append(shading)
            margins=OxmlElement('w:tcMar')
            for side in ['top','left','bottom','right']:
                node=OxmlElement('w:'+side);node.set(qn('w:w'),'95');node.set(qn('w:type'),'dxa');margins.append(node)
            tc.append(margins)
            for paragraph in cell.paragraphs:
                paragraph.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 or len(str(cell.text))>25 else WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_after=Pt(2);paragraph.paragraph_format.line_spacing=1.1
                paragraph.paragraph_format.keep_with_next=i<len(table.rows)-1
                for run in paragraph.runs:run.font.size=Pt(10);run.font.bold=i==0;run.font.color.rgb=RGBColor.from_string('FFFFFF' if i==0 else '000000')
    doc.add_paragraph().paragraph_format.space_after=Pt(2)


def main():
    blocks=content();doc=Document();section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11);section.top_margin=section.bottom_margin=Inches(.7);section.left_margin=section.right_margin=Inches(1.05)
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
        style=doc.styles[name];style.font.name='Microsoft YaHei';style.font.color.rgb=RGBColor(0,0,0)
        style._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    for style in doc.styles:
        for border in list(style._element.iter(qn('w:pBdr'))):border.getparent().remove(border)
    normal=doc.styles['Normal'];normal.font.size=Pt(11);normal.paragraph_format.line_spacing=1.18;normal.paragraph_format.space_after=Pt(8)
    doc.styles['Title'].font.size=Pt(24);doc.styles['Heading 1'].font.size=Pt(17);doc.styles['Heading 1'].paragraph_format.space_before=Pt(20);doc.styles['Heading 1'].paragraph_format.space_after=Pt(10)
    doc.styles['Caption'].font.size=Pt(9);doc.styles['Caption'].paragraph_format.space_after=Pt(12)
    doc.styles['Caption'].font.bold=False;doc.styles['Subtitle'].font.italic=False
    title=doc.add_paragraph('联合谱估计与 CNN 图像恢复\n项目实现与汇报详解',style='Title')
    title.paragraph_format.space_after=Pt(12)
    doc.add_paragraph('数字信号处理课程  最终实现与冻结实验结果',style='Subtitle')
    doc.add_paragraph('实验版本 V2及V3  条件联合拟合  截断感知恢复  双 CNN 后端')
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    md=['# 联合谱估计与 CNN 图像恢复项目实现与汇报详解','', '实验版本：2026-10-04。新版报告取代此前 Word 中的结果口径。','']
    for kind,value in blocks:
        if kind=='heading':
            doc.add_heading(value,level=1);md.extend(['## '+value,''])
            if value == '18 饱和截断感知恢复与推理优化':
                md.extend(['[完整 114 次交互图库](results/extreme/index.html)', ''])
        elif kind=='p':doc.add_paragraph(value);md.extend([value,''])
        elif kind=='equation':
            key,latex=value;equation(doc,key);md.extend(['$$'+latex+'$$',''])
        elif kind=='table':
            headers,rows,widths=value;add_table(doc,headers,rows,widths)
            md.extend(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in rows]+[''])
        elif kind=='image':
            name,caption=value;p=doc.add_paragraph();p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(4)
            run=p.add_run();run.add_picture(str(D/name),width=Inches(6.4))
            # Meaningful alt text and a separate caption.
            drawing=run._r.find(qn('w:drawing'))
            for node in drawing.iter():
                if node.tag.endswith('docPr'):node.set('descr',caption)
            doc.add_paragraph(caption,style='Caption')
            relative = (D/name).resolve().relative_to(ROOT).as_posix()
            md.extend([f'![{caption}]({relative})', ''])
        elif kind=='code':
            lines=value.splitlines()
            for i,line in enumerate(lines):
                p=doc.add_paragraph();p.paragraph_format.space_after=Pt(3);p.paragraph_format.line_spacing=1.1
                p.paragraph_format.keep_with_next=i<len(lines)-1
                run=p.add_run(line);run.font.name='Consolas';run.font.size=Pt(9)
            doc.add_paragraph();md.extend(['```powershell',value,'```',''])
    doc.core_properties.title='联合谱估计与 CNN 图像恢复项目实现与汇报详解';doc.core_properties.subject='数字信号处理课程项目实现与冻结验证';doc.core_properties.author='课程项目组'
    doc.save(OUT);(ROOT/'FINAL_REPORT.md').write_text('\n'.join(md),encoding='utf-8')
    print(OUT);print('Content blocks',len(blocks),'native equations',sum(k=='equation' for k,v in blocks))


if __name__=='__main__':main()
