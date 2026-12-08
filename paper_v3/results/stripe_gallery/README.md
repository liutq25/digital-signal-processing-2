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

在 **Windows PowerShell** 中打开解压或克隆后的仓库根目录，当前目录应能看到 `requirements.txt`。首次使用时用 64 位 Python 3.13 建环境并安装依赖。已按仓库首页装好 `.venv` 的同学可直接执行第二个代码块。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

运行完整图库。CPU 即可运行，所有步骤使用同一个 Python 解释器。

```powershell
.\.venv\Scripts\python.exe -m paper_v3.experiments.stripe_gallery
```

程序从 Hugging Face 下载 Bricker、RIFLE 各 40 对图像。缺少仿真底图时，它会从 Berkeley 下载约 68 MiB 的 BSDS500 归档，校验归档和十张 JPEG，再用固定权重生成 40 组仿真。十张底图已备齐时会直接使用本地文件。已有官方归档也可以通过 `--bsds-archive` 指定实际文件路径。中途下载失败后重跑同一命令即可，已完成的分组通过校验后会跳过。[官方 BSDS500 归档](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz)

运行成功后打开 `results/my_stripe_collection/index.html` 查看 120 组对照，图片可点开原尺寸。本次复算的逐图指标、分类汇总和三张统计图在同目录的 `metrics/` 中。只想先试一张图，可以直接运行[仓库自带的 CPU 样例](../../../README.md#在-windows-上跑第一张)。

**2026-12-08 Windows 复算记录。** 在全新 Python 3.13.5 虚拟环境中，从上游重新下载两批实拍和 BSDS500，在 CPU 上生成了全部 120 组结果。图库 407 个本地资源链接均能打开，三张统计图均已生成。仿真平均 PSNR 增益为 +4.8935 dB，实拍为 −0.0202 dB，与发布值在四位小数上一致。生成和复核时均检查十张底图中央 256 × 256 区域的 RGB 像素散列，以避免不同 JPEG 解码器影响比较。[底图和裁剪散列](synthetic_sources.json)

Bricker 官方许可为 CC BY-NC-SA 4.0，作者要求同时尊重上游内容条款。[Bricker 许可](https://huggingface.co/datasets/ZZH-qwq/Bricker#licensing)
