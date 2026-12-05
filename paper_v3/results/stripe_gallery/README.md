# 条纹图像扩充与前后对照

2026-12-05 完成两批公开实拍和一批受控仿真。两个实拍来源共有 80 组配对图像，79 组保留输入，唯一一次应用修正使 PSNR 下降 1.62 dB。40 组仿真中有 36 组 PSNR 提高，等距彩条的改善最稳定。算法、门限和 CNN 权重沿用现有设置。

[总体与分组图表、纯 CNN 对照和目标条纹残留统计](metrics/README.md)

| 图像 | 数量 | PSNR 提高 | 相对输入平均变化 | 相对纯 CNN 平均变化 |
|---|---:|---:|---:|---:|
| Bricker 实拍频闪 · 全分辨率 RGB | 40 | 0 | +0.00 dB | — |
| RIFLE 真实拍屏频闪 · 512 × 512 官方配对裁剪 | 40 | 0 | −0.04 dB | — |
| 仿真等距彩条 | 10 | 10 | +7.10 dB | +4.79 dB |
| 仿真卷帘频闪 | 10 | 6 | +6.03 dB | — |
| 仿真类莫尔纹 | 10 | 10 | +3.54 dB | +1.81 dB |
| 高斯噪声，含 5 组方向相关条带 | 10 | 10 | +2.90 dB | +0.00 dB |

分组均值包含回退和下降的样本。PSNR 在八位 RGB 上与干净参考逐像素比较。分数也会受到少量空间错位、色调和曝光差异影响。实拍同时记录中心区域的小位移相关性诊断，未据此移动、过滤或重选图像。两批均有 35/40 对通过该诊断，RIFLE 的退步例也在其中。[汇总数据](summary.json)

## 实拍搜索与测量

- **Bricker**。固定公开数据版本 `5f6b963a41a2c1f69bcf75d98e4389bb0e25faee`，取 `real/Test` 全部 40 张同一采集场景目录下的不同屏幕内容，输入统一为 `rgb_I2.png`，配对参考为 `rgb_gt.png`。39 组出现相位一致性检查回退，其中记录到的跨条带留出 (R²) 最高为 0.2778，低于默认门槛 0.30。另 1 组超出频率范围。官方测试协议使用多曝光 RAW，本实验的结果对应单张 I2 RGB。[数据集](https://huggingface.co/datasets/ZZH-qwq/Bricker) · [来源与散列](real/sources.json) · [逐图结果](real/results.json)
- **RIFLE**。固定公开数据版本 `7e58aa9f234cddc88ac17a0867dd4e56ebb725c4`。将 424 个官方配对裁剪按其所属 4K 参考图的 SHA-256 分成 84 组，以固定哈希排序抽取 40 组，每组再以固定哈希取一个裁剪。分组去掉了完全相同的参考文件，仍可能存在相同设备、机位或内容的相关性。35 组相位一致性检查回退，4 组超出频率范围。唯一应用修正的样本以竖纹估计为准，输出出现额外竖向亮色带，PSNR 从 15.27 降至 13.65 dB。[官方项目](https://github.com/libozhu03/RIFLE) · [数据集](https://huggingface.co/datasets/Laborrrrrrrr/RIFLE) · [来源与散列](rifle/sources.json) · [逐图结果](rifle/results.json)
- **其他检索结果**。DCID 是配对拍屏莫尔纹来源，已有项目评估。BurstDeflicker-S 是相机在静态现场拍摄的频闪数据候选，包括室内照明和户外 LED，在本次统计之外。[DCID](https://github.com/Mrduckk/DCID) · [BurstDeflicker](https://github.com/qulishen/BurstDeflicker)

## 仿真设计

从已有 Exp9 的 BSDS500 Test 底图按固定哈希选 10 张，各取中心 256 × 256 区域。同一批底图分别生成四类干扰，共 40 个不同种子、40 个退化观测。参考图取自叠加干扰前的同一裁剪。[Berkeley 数据来源](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) · [固定底图和散列](synthetic_sources.json) · [参数记录](synthetic/protocol.json) · [逐图结果及种子](synthetic/results.json)

- **等距彩条**。随机改变方向、间距、起始相位和强度，添加少量独立噪声。每组检出并扣除一个周期分量，再由 CourseCNN 恢复。展示图中大部分规则条纹可消除，部分细纹理仍偏软。
- **卷帘频闪**。使用项目现有乘性亮度模型，加上方向和强度变化。横、竖各 5 组，同实拍一样使用自动轴向估计。6 组修正、4 组回退。
- **类莫尔纹**。加入弯曲变间距主分量和第二组波纹，叠加少量独立噪声。每组只扣除一个分量。部分输出保留方向不同的残纹。这类数字退化用于对照复杂度，真实拍屏的采样与显示链路由实拍数据检验。
- **高斯噪声**。前 5 组为空间独立高斯噪声，后 5 组将高斯噪声沿一个方向相关化，形成随机细条带。平均增益依次为 +2.39 和 +3.42 dB。周期模块在 10 组均未检出分量，输出与纯 CNN 逐像素一致。方向相关组处理后仍可看到涂抹和色块。

## Windows 复现与查看

从项目根目录运行以下命令。使用能够运行现有 Exp9 的 Python 环境和仓库内的固定 CourseCNN 权重。若十张底图已在 `data/exp9_bsds/test`，第三条可省略归档参数。也可下载官方归档并传入本地路径，由脚本校验归档散列并提取这十张图。[官方 BSDS500 归档](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz)

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:USE_PYTORCH_KERNEL_CACHE = '0'
python -m paper_v3.experiments.stripe_gallery_bricker
python -m paper_v3.experiments.stripe_gallery_rifle
python -m paper_v3.experiments.stripe_gallery_synthetic --bsds-archive "C:\path\to\BSR_bsds500.tgz"
python -m paper_v3.experiments.stripe_gallery_render
```

图库写到本机 `results/my_stripe_collection/index.html`。每组包含处理前、输出和参考，仿真有对应纯 CNN 时一并展示。图可以点开原尺寸。实拍以逐对可下载来源、文件散列、完整指标和脚本复现。本机持有全量图像。Bricker 官方许可为 CC BY-NC-SA 4.0，作者要求同时尊重上游内容条款。[Bricker 许可](https://huggingface.co/datasets/ZZH-qwq/Bricker#licensing)
