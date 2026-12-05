# 课程项目资料导航

从 [README](README.md) 进入。课程源码、权重、图表、样例、论文和答辩稿都可以在本仓库浏览。项目训练权重与 ESDNet、DRUNet 外部基线权重使用各自原有相对路径。

| 任务 | 从这里开始 |
|---|---|
| 看输入、处理结果、纯 CNN 对照与参考图 | [带纹输入](paper_v3/results/exp9/example/observed.png) · [项目输出](paper_v3/results/exp9/example/restored.png) · [纯 CNN](paper_v3/results/exp9/example/cnn.png) · [干净参考](paper_v3/results/exp9/example/target.png) |
| 看完整统计 | [总体和按类别对照](paper_v3/results/stripe_gallery/metrics/quality_changes.png) · [纯 CNN 消融](paper_v3/results/stripe_gallery/metrics/cnn_ablation.png) · [残纹幅度](paper_v3/results/stripe_gallery/metrics/stripe_residual.png) · [逐图记录](paper_v3/results/stripe_gallery/metrics/per_case.json) |
| 做汇报 | [项目结题总结](paper_v3/PROJECT_OVERVIEW.md) · [课程论文](课程论文_数字信号处理与CNN图像条纹与莫尔纹去除.docx) · [答辩 PPTX](答辩汇报_数字信号处理与CNN图像去条纹与去莫尔纹.pptx) |
| 获取外部权重 | [ESDNet 文件](third_party/esdnet/uhdm_checkpoint.pth) · [ESDNet 来源与校验](third_party/esdnet/sources.json) · [DRUNet 文件](results/checkpoints/drunet_color.pth) · [DRUNet 来源](third_party/dpir/PROVENANCE.md) |

## 在本机运行

使用原生 Windows PowerShell 和 Python 3.13，在克隆或解压后的项目根目录执行。首次安装 Python 依赖需要联网。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
.\.venv\Scripts\python.exe -m paper_v3.restore_periodic --noisy paper_v3/results/exp9/example/observed.png --out results/my_team_demo --device cpu
```

打开 `results/my_team_demo/restored.png` 查看效果。已有兼容环境时，可用该环境的 Python 直接运行。

## 全量实验数据

仓库提供示例图、120 组逐图统计和固定来源清单。Bricker、RIFLE 的全尺寸原片及 BSDS500 底图由各发布方提供。按[图库复现说明](paper_v3/results/stripe_gallery/README.md)可以在本机下载原片、重新运行并查看完整前后对照。历史训练缓存和大批量观测可从[旧课程实验附件](https://github.com/liutq25/dsp-cnn-image-restoration/releases/tag/course-project-v1)恢复。
