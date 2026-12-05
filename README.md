# 数字信号处理与 CNN 图像恢复

本课程项目用频域方法估计图像里的周期条纹，再用轻量 CourseCNN 处理剩余噪声。实验比较规则彩条、变频条纹、拍屏莫尔纹、卷帘频闪和随机噪声，记录了哪些情况能改善，以及细节和原有纹样可能受什么影响。

[项目工作与创新点](paper_v3/PROJECT_OVERVIEW.md) · [统计图表和纯 CNN 对照](paper_v3/results/stripe_gallery/metrics/README.md) · [队友接手指南](paper_v3/TEAM_HANDOFF.md) · [执行与复现记录](paper_v3/EXECUTION.md)

**本仓库的 `main` 是课程交付入口。** 可以在线查看文件，或从 **Code → Download ZIP** 下载源码和课程样例。需要修改代码或获取全部权重时可克隆仓库。[资料导航](START_HERE.md)

## 看效果

下图是受控三阶彩条实验中的恢复样例。可直接在 GitHub 打开[输入图、纯 CNN、项目输出和干净参考](paper_v3/results/exp9/example)，或查看[课堂拍屏与公开实拍对照](paper_v3/PROJECT_OVERVIEW.md#三组效果图)。

![受控变频彩条恢复对照](results/cubic/recovery.png)

| 实验 | 这批数据上的结果 |
|---|---|
| 四类仿真，共 40 个观测、10 张底图 | 36/40 个观测的 PSNR 提高，平均 +4.89 dB，SSIM 平均 +0.1727。17 个观测的梯度误差上升。[分组图表与逐图数据](paper_v3/results/stripe_gallery/metrics/README.md) |
| 等距彩条、类莫尔纹各 10 组 | 与同权重的纯 CNN 相比，平均 PSNR 分别再提高 4.79、1.81 dB。类莫尔纹的主、次分量平均残留分别为 4.8%、89.2%。[残纹幅度图](paper_v3/results/stripe_gallery/metrics/stripe_residual.png) |
| Bricker 和 RIFLE 公开实拍频闪，各 40 组 | 单图频闪流程在 79 组返回原图，1 组修正后退步。[全部来源、结果和图库生成命令](paper_v3/results/stripe_gallery/README.md) |
| DCID / UHDM 公开拍屏，76 张图、152 个区域 | 单独使用周期滤波，平均 PSNR 分别提高 0.108、0.054 dB。接入带色差投影的 ESDNet 后，周期滤波的额外收益约为 0.009、0.002 dB。[实拍消融](paper_v3/results/exp22/README.md) |

## 在 Windows 上跑第一张

使用原生 PowerShell 和 Python 3.13。样例和冻结权重随仓库提供，CPU 即可运行。安装 Git LFS 后，克隆时会一并下载体积较大的 DRUNet 基线权重。若通过网页下载源码，在解压目录从创建环境开始。

```powershell
git lfs install
git clone https://github.com/liutq25/dsp-cnn-image-restoration.git
cd dsp-cnn-image-restoration
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
.\.venv\Scripts\python.exe -m paper_v3.restore_periodic --noisy paper_v3/results/exp9/example/observed.png --out results/my_team_demo --device cpu
```

在 `results/my_team_demo/` 打开 `restored.png` 和 `inference.json`。运行自己的图时，把 `--noisy` 换成图像路径，并给每次运行指定输出目录。内置 Exp9 样例可用[归档参考图](paper_v3/results/exp9/example/target.png)评分。

## 文件与下载

| 需要的材料 | GitHub 入口 |
|---|---|
| 周期条纹推理、训练和方法代码 | [主线入口](paper_v3/restore_periodic.py) · [周期滤波实现](paper_v3/src) · [CourseCNN](tiny_cnn.py) · [权重加载](restore_rank2.py) · [课程模型训练](train_course_cnn.py) |
| 频闪与拍屏实验代码 | [频闪估计](real_sensor_artifacts.py) · [颜色保护拍屏入口](color_guard_moire.py) · [研究实验脚本](paper_v3/experiments) |
| 主线模型权重 | [冻结 CourseCNN D_511.pt](results/factorial/D_511.pt) · [基础 CourseCNN 权重](results/checkpoints/course_cnn.pth) · [SHA-256 清单](results/factorial/frozen_weights.json)。主线加载两份权重，克隆时一并获取。 |
| 其他实验权重 | [SpectralUNet 权重和清单](results/paper_extension/unet_jpeg) · [拍屏微调权重](results/moire_strength/weights) · [ESDNet 权重](third_party/esdnet/uhdm_checkpoint.pth) · [DRUNet 权重](results/checkpoints/drunet_color.pth)（Git LFS，可在文件页下载） |
| 处理输入、输出、对照与干净参考 | [Exp9 样例四张图与推理记录](paper_v3/results/exp9/example) · [三阶恢复对比](results/cubic/recovery.png) · [课堂图对比](results/paired_moire/user_captures/comparison.png) · [公开实拍失败对比](results/paired_moire/esdnet_reference/median_case.png) |
| 统计图表、数据和分析脚本 | [总体和分组统计](paper_v3/results/stripe_gallery/metrics) · [逐图分数](paper_v3/results/stripe_gallery/metrics/per_case.json) · [批量计算](paper_v3/experiments/stripe_gallery_metrics.py) · [绘图代码](paper_v3/experiments/stripe_gallery_metric_figures.py) |
| 论文和答辩 | [研究总结](paper_v3/RESEARCH_SUMMARY.md) · [课程论文 Word](课程论文_数字信号处理与CNN图像条纹与莫尔纹去除.docx) · [答辩 PPTX](答辩汇报_数字信号处理与CNN图像去条纹与去莫尔纹.pptx) · [历史实验索引](COURSE_ARCHIVE.md) |

完整 120 组原尺寸对照可按[图库复现说明](paper_v3/results/stripe_gallery/README.md)从固定来源下载或生成。程序读取来源清单、校验图像、处理并生成本机的 `results/my_stripe_collection/index.html`。Exp15 的实拍原片使用[单独的来源清单](paper_v3/results/exp15/README.md#复现)。

早期大型图库和训练缓存可从本仓库的[历史实验附件](https://github.com/liutq25/dsp-cnn-image-restoration/releases/tag/course-project-v1)按需下载。

## 如何提交修改

仓库公开，任何人都可以查看和下载。登录后可以在网页打开 [README 编辑入口](https://github.com/liutq25/dsp-cnn-image-restoration/edit/main/README.md)并通过 Pull Request 提交修改。多文件变更可先 [Fork 仓库](https://github.com/liutq25/dsp-cnn-image-restoration/fork)，在自己的分支推送后发起 Pull Request，目标分支选 `main`。复算时可以在新目录保存结果，并在 PR 里附上使用的输入、权重、命令和验证结果。[GitHub 的 Fork 协作说明](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks)
