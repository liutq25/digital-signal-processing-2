# 实验复现与验收记录

> 新版（2026-10-04）：空间验证与联合精修已执行 70 次开发回归、108 次冻结参数确认、36 次同 DSP 的 BM3D 对照、3 个分辨率案例、2 个纹理负例，15/15 单元测试通过。新解释见 [OPTIMIZATION_REVIEW.md](OPTIMIZATION_REVIEW.md)。以下是此前版本的验收记录。

验收日期：2026-09-20（Asia/Shanghai）

## 结论

项目已经从入口、核心算法、完整实验、留出验证、展示页面五个层面重新执行。全部脚本正常结束，结果与课程主线中的数值一致，可以作为课程汇报材料。

最适合汇报的核心结果是：

- 非整数频率条纹：单 CNN 为 15.31 dB，整数频点处理 + CNN 为 17.86 dB，连续相位估计 + CNN 为 29.16 dB。
- 变频条纹：连续一阶模型为 15.22 dB，二阶相位模型 + CNN 为 27.68 dB。
- 另外 10 张留出图上的随机二阶混合噪声：输入 14.67 dB，单 CNN 17.24 dB，二阶相位模型 + CNN 29.50 dB。
- 留出集的 10 张纯高斯图均检测到 0 个周期峰，说明在该受控实验中频域前端能够保守旁路。

## 本次实际执行

运行环境：Python 3.13.5、PyTorch 2.12.0 CPU、NumPy 2.1.3、SciPy 1.15.3、OpenCV 4.10.0、scikit-image 0.25.0。机器未启用 CUDA。

DRUNet 权重 SHA256：

`479ABE3C5327DFD10FF54A80EC7D4098CA80752A5C9492CDFF31CEE430BEC4B4`

执行并通过：

1. 全部 Python 文件编译检查。
2. `python -m unittest test_restoration -v`：9/9 测试通过。
3. `python benchmark_advanced.py`：重新生成 50 条开发集记录。
4. `python benchmark_chirp.py`：重新生成 50 条一阶/二阶配对记录。
5. `python validate_holdout.py`：重新生成 20 条留出集记录。
6. `python analyze_advanced.py`：重新计算增益、检测数量、频率误差和负对照。
7. `python plot_spectral_reasoning.py`：重新生成窗函数与频谱处理图。
8. `python build_course_results.py`：重新生成最终汇总与课程展示页。
9. `continuous` 与 `quadratic` 两条命令行推理入口均完成输出文件写入。

最终数据条数检查：`metrics.json` 50 条、`quadratic_metrics.json` 50 条、`holdout_metrics.json` 20 条。`course_showcase.html` 引用的本地结果文件全部存在。

## 汇报时应如何表述创新

可以将创新表述为“面向图像混合噪声的课程级组合方案与递进式模型设计”：先用频谱峰值定位给出初值，再用变量投影估计连续频率、RGB 幅相和二阶相位参数，最后通过 Haar-MAD 给噪声条件 CNN 提供噪声水平。真正有说服力的地方是同一 CNN、同一输入下，只替换 DSP 前端便获得约 11–12 dB 的平均提升，并且二阶模型解决了一阶模型明确失败的变频条纹。

不要声称发明了变量投影、DRUNet 或达到通用图像去噪最优。CNN 使用公开预训练权重；当前创新主要属于问题建模、二维参数估计、系统组合、实验设计和失败边界分析。

## 已知边界

- 所有显著数值来自有明确定义的合成混合噪声，不能直接外推到任意手机照片或扫描件。
- 摩托车图的多组变频干扰存在漏检，留出图 0048 的二阶结果只有 16.89 dB；这些失败案例已计入均值。
- 正常周期纹理与周期干扰存在不可辨识性，负对照输出只有 16.99 dB，因此真实图片应允许关闭周期处理或人工确认。
- 目前 CNN 不是自行训练。如果课程明确要求必须训练自己的网络，应补充轻量残差 CNN 的独立训练实验；否则应在汇报中清楚标注预训练模型来源。

## 汇报材料入口

- `results/advanced/course_showcase.html`：现场展示主入口。
- `results/advanced/final_summary.md`：最终数字表。
- `results/advanced/offgrid.jpg`：连续频率估计的代表图。
- `results/advanced/quadratic_chirp.jpg`：二阶相位模型的代表图。
- `results/advanced/spectral_process.png`：DSP 阶段频谱解释图。
- `COURSE_MAINLINE.md`：理论推导、实验边界与答辩问答。
