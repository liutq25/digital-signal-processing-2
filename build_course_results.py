"""Build the final reviewable course gallery from measured results only."""
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    directory=root/'results/advanced'
    linear=json.loads((directory/'summary.json').read_text())['summary']
    quadratic=json.loads((directory/'quadratic_summary.json').read_text())
    holdout=json.loads((directory/'holdout_summary.json').read_text())
    names={'gaussian':'仅随机噪声','grid':'整数频率条纹','offgrid':'非整数频率条纹','clipped':'截断与量化','chirp':'空间变频条纹'}
    lines=['# 最终课程实验汇总','','开发集：5 图 × 2 档噪声 × 5 条件，50 个配对案例；长边 256。',
           '指标均为 PSNR（dB）；评分前输入、输出统一截断到 [0,1]。','',
           '| 条件 | 单 CNN | FFT 单点 + CNN | 连续一阶 + CNN | 连续二阶 + CNN |','|---|---:|---:|---:|---:|']
    body=''
    for key,label in names.items():
        values=[linear[key]['CNN']['psnr'],linear[key]['Bin + CNN']['psnr'],linear[key]['Continuous + CNN']['psnr'],quadratic[key]['quadratic']]
        lines.append('| '+label+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
        body+='<tr><td>'+label+'</td>'+''.join(f'<td>{v:.2f}</td>' for v in values)+'</tr>'
    lines+=['','工程留出集：另外 10 图，每图纯高斯与随机二阶相位混合噪声各一次，20 个案例。',
            '未用于本轮估计器调参；不保证与公开 CNN 的原始训练数据独立。','',
            '| 条件 | 输入 | CNN | 一阶 + CNN | 二阶 + CNN |','|---|---:|---:|---:|---:|']
    hbody=''
    for key,label in [('gaussian','纯高斯'),('random_quadratic','随机变频混合噪声')]:
        values=[holdout[key][n] for n in ['Input','CNN','Linear','Quadratic']]
        lines.append('| '+label+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
        hbody+='<tr><td>'+label+'</td>'+''.join(f'<td>{v:.2f}</td>' for v in values)+'</tr>'
    lines+=['','二阶模型不是处处更好：固定频率时有轻微损失，变频时仍可能漏检。真实周期纹理的不可辨识性依然存在。',
            '不声称自训 CNN，不声称官方数据集最优；网络来源见 third_party/dpir/PROVENANCE.md。',
            '运行 python benchmark_advanced.py、benchmark_chirp.py、validate_holdout.py、build_course_results.py 可复现。']
    (directory/'final_summary.md').write_text('\n'.join(lines),encoding='utf-8')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DSP + CNN 课程实验</title><style>
    body{margin:0;background:#0c1422;color:#eaf1fb;font:17px/1.7 system-ui}main{max-width:1450px;margin:auto;padding:40px 24px}h1{font-size:clamp(28px,4vw,48px);line-height:1.25}h2{margin-top:36px}a{color:#62d9ca}.tag{color:#62d9ca;letter-spacing:2px}section{background:#152238;border:1px solid #2a3a50;border-radius:14px;padding:24px;margin:24px 0}img{max-width:100%;height:auto;border-radius:8px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:12px;text-align:right;border-bottom:1px solid #344258}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}.note{color:#b8c7da}.steps{font-size:20px;color:#62d9ca}details{margin:20px 0}summary{cursor:pointer;font-weight:600}</style><main>
    <div class="tag">数字信号处理 · 参数估计 · 卷积网络</div><h1>从固定条纹到变频干扰<br>多项式相位估计与 CNN 协同去噪</h1>
    <p class="steps">频谱发现干扰 → 相位模型解释干扰 → 最小二乘估计幅度 → CNN 去除随机噪声</p>
    <p>本课程实现：二维加窗检测、连续参数估计、二阶变频扩展、噪声估计及配对实验。CNN 使用作者公开预训练 DRUNet，未自行训练。</p>
    <p><a href="../../COURSE_MAINLINE.md">完整主线、公式与答辩结构</a> · <a href="final_summary.md">实测汇总</a> · <a href="metrics.json">一阶原始数据</a> · <a href="quadratic_metrics.json">二阶原始数据</a> · <a href="holdout_metrics.json">留出原始数据</a></p>
    <section><h2>非整数频率：为什么要做连续估计</h2><img src="offgrid.jpg" alt="同一观测下，单频点方案保留条纹，而连续频率方案恢复图像"><p>参考图只用于评分；干扰频率、幅度、相位均从噪声图估计。</p></section>
    <section><h2>变频干扰：二阶相位的作用</h2><img src="quadratic_chirp.jpg" alt="一阶相位失败，二阶相位去除变频条纹的人像示例"><p>固定展示第一张开发图。更多图像的成功与失败均计入下方平均值。</p></section>
    <section><h2>50 个开发案例</h2><p class="note">五张图、两档标准差、五种条件；长边 256；每档一个种子。PSNR 单位 dB。</p><div class="scroll"><table><tr><th>条件</th><th>CNN</th><th>FFT 单点 + CNN</th><th>一阶 + CNN</th><th>二阶 + CNN</th></tr>'''+body+'''</table></div></section>
    <section><h2>20 个工程留出案例</h2><p class="note">另外十张图，随机一至三组干扰、不同 RGB 幅度/相位、随机噪声水平。参数冻结后运行；没有核验公开 CNN 全部训练样本，不能当成独立训练基准。</p><div class="scroll"><table><tr><th>条件</th><th>输入</th><th>CNN</th><th>一阶 + CNN</th><th>二阶 + CNN</th></tr>'''+hbody+'''</table></div></section>
    <section><h2>频谱泄漏与参数估计</h2><img src="window_leakage.png" alt="矩形窗和 Hann 窗的旁瓣、主瓣对比与非整数 DFT 频率泄漏"><img src="spectral_process.png" alt="CNN 前的频域抑制结果及使用相同色阶的幅度频谱"></section>
    <section><h2>失败与适用边界</h2><p>二阶模型在摩托车变频案例中仍漏检一组干扰。留出图 0048 也没有达到其纯高斯恢复水平。正常周期纹理可能被误删：无噪声正弦纹理负对照输出仅 16.99 dB。截断观测违反加性模型，不能保证恢复。默认保留一阶版本，变频模式显式选择 quadratic。</p>'''
    for key,label in names.items():html+=f'<details><summary>{label}：一阶与二阶完整对比</summary><img src="quadratic_{key}.jpg" alt="{label}对比"></details>'
    html+='</section></main></html>'
    (directory/'course_showcase.html').write_text(html,encoding='utf-8')
    print(directory/'course_showcase.html')


if __name__=='__main__':main()
