# 队友接手指南

先看[项目首页](../README.md)和[项目结题总览](PROJECT_OVERVIEW.md)。默认分支 `main` 汇集了课程实现、Exp1–23、公开频闪、四类仿真和后续统计。更改可通过 Fork 和 Pull Request 提交。[研究执行记录](EXECUTION.md)

## GitHub 保留哪些文件

| 用途 | 文件或位置 | 接手时需要知道的事 |
|---|---|---|
| 运行方法 | [依赖清单](../requirements.txt) · [主线推理入口](restore_periodic.py) · [周期滤波模块](src) · [CourseCNN](../tiny_cnn.py) · [权重加载与图像读写](../restore_rank2.py) | 主线先估计并扣除周期干扰，再用 CourseCNN 处理剩余误差。保留入口的依赖模块和测试。 |
| 固定模型权重 | [D_511.pt](../results/factorial/D_511.pt) · [初始 CourseCNN 权重](../results/checkpoints/course_cnn.pth) · [SHA-256 校验清单](../results/factorial/frozen_weights.json) | 主线用 `D_511.pt` 做恢复。加载时还会读初始权重构建 CourseCNN。历史实验的不同权重各有来源，复算时以对应协议为准。 |
| 代表图和失败图 | [Exp9 完整样例](results/exp9/example) · [真实拍屏成功与失败对照](PROJECT_OVERVIEW.md#三组效果图) | 样例要保留处理输入、项目输出、对照方法输出、可用的干净参考和同位置对比图。标明真实拍摄或人工退化、评分位置与指标。课堂拍屏的两例缺少同机位干净参考。 |
| 支撑结论的记录 | [实验代码](experiments) · [固定协议](results/exp9/protocol.json) · [合成逐图结果](results/exp9/confirmation.json) · [实拍开关对照](results/exp22/ablation.json) · [纹样对照](results/exp23/controls.json) | 保留选样、来源、数据划分、权重指纹和全部逐图结果。答辩图可以从中选择代表例，整体结论按全部预定样本计算。 |
| 最新可视化与完整图库 | [四指标和残纹图](results/stripe_gallery/metrics/README.md) · [120 组图库生成说明](results/stripe_gallery/README.md) | 图表及逐图指标可在 GitHub 查看。完整原尺寸图库按清单下载和生成，可打开 `results/my_stripe_collection/index.html`。 |
| 批量原片与大型附件 | [课程实验附件](https://github.com/liutq25/dsp-cnn-image-restoration/releases/tag/course-project-v1) · [后续实拍下载与来源清单](results/exp15/README.md#复现) | 课程 Release 提供批量数据、图库、训练缓存及 ESDNet 权重。后续实验的全量原片按各实验来源清单获取。自采原片保存于团队有权限的数据目录，仓库记录来源、编号、授权、校验值和获取方式。 |

展示新样例时，可用同一个样例编号关联以下四种图。已有文件可保持其归档名称，索引写清各自含义。

| 图像 | Exp9 对应文件 |
|---|---|
| 送入算法的待处理图 | [observed.png](results/exp9/example/observed.png) |
| 处理后的输出 | [restored.png](results/exp9/example/restored.png) |
| 相同位置的纯 CNN 对照 | [cnn.png](results/exp9/example/cnn.png) |
| 用于评分的干净参考 | [target.png](results/exp9/example/target.png) |

对应的[推理记录](results/exp9/example/inference.json)写明使用的权重、输入指纹和实际扣除的分量数。课堂照片的展示应注明「没有配对干净参考」，背景彩纹起伏和文字边缘梯度可以各自报告。

## 在 Windows 上跑一张

在 `main` 的项目根目录，用已经安装项目依赖的 Python 环境运行。命令读取仓库中的 Exp9 合成输入及权重，在输出目录生成 `restored.png` 和 `inference.json`。可把结果和仓库归档的对照图并排查看。

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -m paper_v3.restore_periodic --noisy paper_v3/results/exp9/example/observed.png --out results/my_team_demo --device cpu
```

这条命令已在仅包含 Git 跟踪文件的副本中跑通。当前机器上，原图、纯 CNN 归档输出和 CPU 重跑结果的 PSNR 分别为 27.04、28.26 和 28.40 dB。CPU 输出与 GPU 归档输出的最大差异为 1 个八位色阶，PSNR 保留两位小数时相同。这三个数字属于同一个演示样例。

## 已经验证了多少图

| 实验 | 底图或拍摄数量 | 同一图上的重复评估 |
|---|---:|---|
| JPEG 条纹因子实验 | 30 张底图 | 共 990 个合成观测，覆盖噪声、压缩设置和条纹条件。[记录](../results/factorial/README.md) |
| 二阶与三阶拟合对照 | 30 张新选底图 | 300 个配对观测，其中 120 个是三阶条件。[记录](../results/cubic/README.md) |
| 逐分量滤波的留出确认 | 48 张未用于开发的底图 | 每张测试 15 种条件，共 720 个观测。[记录](RESEARCH_SUMMARY.md#确认结果) |
| 新场景公开实拍 | 76 张拍摄，DCID 53 张、UHDM 23 张 | 每张量两个区域，共 152 个区域。Exp22 沿用同一批实拍，Exp23 使用对应参考图。[记录](results/exp15/README.md) |
| 公开频闪和四类仿真 | Bricker 40 张、RIFLE 40 个配对裁剪、仿真 10 张底图 | 80 组实拍单图处理未取得 PSNR 正增益。每张仿真底图生成四个观测，共 40 组。[逐图对照复现入口](results/stripe_gallery/README.md) |
| 已知纹样的物理标靶 | 0 组 | 三帧测量已经在数字样例上校准。[采集与测量](EXECUTION.md#下一次实拍) |

上述规模足以支持课程结题，也给出了受控条纹恢复的量化证据。若要主张对真实拍屏普遍有效，应增加**有配对参考的独立实拍场景**。同一照片的多个裁剪、不同合成噪声和重复曝光，分别衡量空间变化、受控稳定性和拍摄重复性。

## 最值得补哪一批

1. **先测已知纹样是否被误删。** 固定同一手机、屏幕和机位，拍两轮「空白 → 带纹样 → 空白」，共六张原片，记录三帧时间和设备设置。第一组用于检验测量的重复性。随后分别比较中央局部纹样与同一纹样延伸到外围的版本，并加入此前未参与开发的相机与屏幕组合。
2. **再测新设备和新内容的泛化。** 方法、权重、对照和选样规则先固定。优先覆盖文档小字、真实重复纹理、复杂网纹和没有额外彩条的场景。按独立拍摄或内容家族统计，报告平均增益、失败比例和各设备的结果。用先导实拍的波动和事先定义的实用收益决定后续样本量。

现有公开实拍上，周期滤波接入色差网络后的平均额外收益只有约 0.009 和 0.002 dB。增加独立图像可以让这个估计更可靠。如果目标是证明实际可感知的改善，需要先定义多大的变化值得关心，再用配对实拍验证。[实拍开关对照](results/exp22/README.md)
