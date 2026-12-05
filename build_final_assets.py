"""Generate scientific figures and an offline, complete-case presentation gallery."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from benchmark_final import DIRECTORY
from restoration import ROOT
from demo_restoration import read

LABELS={'Reference':'Clean reference','Input':'Observed','DSP':'DSP only','CNN_only':'DRUNet only',
        'CourseCNN_only':'CourseCNN only','V1_DRUNet':'V1 + DRUNet','Joint_DRUNet':'Joint DSP + DRUNet',
        'Joint_CourseCNN':'Joint DSP + CourseCNN'}
MODES={'gaussian':'纯高斯噪声','separated':'分离条纹与高斯噪声','close':'近邻变频条纹与高斯噪声','clipped_close':'饱和量化后的近邻条纹'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})


def load(name):return json.loads((DIRECTORY/name).read_text(encoding='utf-8'))
def finish(fig,name):fig.tight_layout();fig.savefig(DIRECTORY/name,dpi=180);plt.close(fig)


def comparison(row,name,methods=None):
    methods=methods or ['Reference','Input','CNN_only','V1_DRUNet','Joint_CourseCNN','Joint_DRUNet']
    folder=DIRECTORY/row['artifacts']; image=read(folder/'reference.png'); h,w=image.shape[:2]
    side=min(h,w)//3; sy,sx=h//2-side//2,w//2-side//2
    fig,axes=plt.subplots(2,len(methods),figsize=(3.0*len(methods),6.4),facecolor='#101827')
    for col,method in enumerate(methods):
        array=read(folder/(method.lower()+'.png')); value=row['metrics'].get(method)
        axes[0,col].imshow(array); axes[0,col].add_patch(Rectangle((sx,sy),side,side,fill=False,edgecolor='#39d9c0',linewidth=1.3))
        axes[0,col].set_title(LABELS[method]+(f'\n{value["psnr"]:.2f} dB' if value else ''),color='white',fontsize=12)
        axes[1,col].imshow(array[sy:sy+side,sx:sx+side],interpolation='nearest')
        axes[1,col].set_title('Identical center crop',color='#b7c7da',fontsize=10)
        for ax in axes[:,col]:ax.axis('off')
    fig.suptitle(f'{row["image"]} | seed {row["seed"]} | same input for every method',color='white',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(DIRECTORY/name,dpi=160,facecolor=fig.get_facecolor());plt.close(fig)


def triptych(row,name):
    folder=DIRECTORY/row['artifacts'];fig,axes=plt.subplots(1,3,figsize=(9,3.2),facecolor='#101827')
    for ax,method in zip(axes,['Input','V1_DRUNet','Joint_DRUNet']):
        ax.imshow(read(folder/(method.lower()+'.png')))
        label={'Input':'Observed','V1_DRUNet':'V1 + DRUNet','Joint_DRUNet':'Joint + DRUNet'}[method]
        ax.set_title(f'{label}\n{row["metrics"][method]["psnr"]:.2f} dB',fontsize=14,color='white');ax.axis('off')
    fig.tight_layout();fig.savefig(DIRECTORY/name,dpi=180,facecolor=fig.get_facecolor());plt.close(fig)


def main():
    rows=load('confirmation_metrics.json'); summary=load('confirmation_summary.json')
    groups={g['mode']:g for g in summary['groups']}
    order=['gaussian','separated','close','clipped_close']; methods=['Input','CNN_only','V1_DRUNet','Joint_CourseCNN','Joint_DRUNet']
    colors=['#9da9b9','#e19787','#7f83bc','#e1b653','#008b85']
    fig,ax=plt.subplots(figsize=(13,5.2)); x=np.arange(4); width=.15
    for j,(method,color) in enumerate(zip(methods,colors)):
        bars=ax.bar(x+(j-2)*width,[groups[mode]['metrics'][method]['psnr'] for mode in order],width,label=LABELS[method],color=color)
        ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    ax.set_xticks(x,['Gaussian','Separated components','Close components','Clipped close components'])
    ax.set(ylabel='Mean RGB PSNR (dB)',ylim=(0,40),title='Frozen confirmation: 19 new project images, 38 observations per condition')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(ncol=3,fontsize=9);finish(fig,'summary.png')
    mixed=[r for r in rows if r['mode']=='close']
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    a=np.array([r['metrics']['V1_DRUNet']['psnr'] for r in mixed]); b=np.array([r['metrics']['Joint_DRUNet']['psnr'] for r in mixed])
    axes[0].plot([15,38],[15,38],'--',color='#9da9b9');axes[0].scatter(a,b,c=b-a,cmap='viridis',s=45)
    axes[0].set(xlabel='V1 + DRUNet PSNR',ylabel='Joint + DRUNet PSNR',title='All 38 close-component observations',xlim=(15,38),ylim=(15,38))
    freq=[];curv=[]
    for r in mixed:
        freq.extend([v['frequency_cycles'] for v in r['matching']['Joint']['errors']]);curv.extend([v['curvature_mae'] for v in r['matching']['Joint']['errors']])
    axes[1].scatter(freq,curv,s=25,color='#008b85',alpha=.7)
    axes[1].set(xlabel='Center frequency error (cycles/image)',ylabel='Curvature coefficient MAE',title=f'Matched components: {len(freq)}')
    for ax in axes:ax.grid(alpha=.15)
    finish(fig,'paired_and_parameters.png')
    training=json.loads((ROOT/'results/course_training/training_history.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4.3)); steps=[r['step'] for r in training]
    axes[0].plot(steps,[r['validation_psnr'] for r in training],color='#008b85',marker='.',label='Fixed validation images')
    best=max(training,key=lambda r:r['validation_psnr']);axes[0].scatter([best['step']],[best['validation_psnr']],color='#d17b33',s=60,label='Selected checkpoint')
    axes[0].set(xlabel='Training steps',ylabel='Validation PSNR (dB)',title='CourseCNN trained from scratch');axes[0].legend(fontsize=9)
    axes[1].plot(steps[1:],[r['loss'] for r in training[1:]],color='#7f83bc');axes[1].set(xlabel='Training steps',ylabel='Mean training MSE',title='57,539 parameters / 30 training images')
    for ax in axes:ax.grid(alpha=.15)
    finish(fig,'training.png')
    diagnostic=load('spacing_diagnostic.json')['cases'];fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    spacings=sorted(set(r['spacing'] for r in diagnostic))
    for name,color in [('V1','#7f83bc'),('Joint','#008b85')]:
        subsets=[[r for r in diagnostic if r['spacing']==s] for s in spacings]
        recovery=[sum(r[name]['matching']['matched'] for r in sub)/sum(r[name]['matching']['expected'] for r in sub) for sub in subsets]
        error=[np.mean([r[name]['interference_mse'] for r in sub]) for sub in subsets]
        axes[0].plot(spacings,recovery,'o-',color=color,label=name);axes[1].semilogy(spacings,error,'o-',color=color,label=name)
    axes[0].set(ylabel='Component recovery rate',ylim=(-.03,1.07),title='Controlled flat scene / six realizations per spacing')
    axes[1].set(ylabel='Interference estimation MSE',title='Residual interference, not CNN quality')
    for ax in axes:ax.set_xlabel('Center spacing (cycles/image)');ax.grid(alpha=.15);ax.legend()
    finish(fig,'spacing.png')
    speed=groups['close'];fig,axes=plt.subplots(1,2,figsize=(10.5,4.3))
    keys=['V1_DRUNet','Joint_DRUNet','Joint_CourseCNN'];values=[speed['seconds'][k] for k in keys]
    bars=axes[0].bar(['V1 + DRUNet','Joint + DRUNet','Joint + CourseCNN'],values,color=['#7f83bc','#008b85','#e1b653']);axes[0].bar_label(bars,fmt='%.3f s',padding=4)
    axes[0].set(ylabel='End-to-end CPU seconds',title='Four CPU threads / longest image side 256',ylim=(0,max(values)*1.3))
    trad=summary['traditional']['groups']; ix=np.arange(2)
    for j,(key,label,color) in enumerate([('bm3d_psnr','Joint + BM3D','#9da9b9'),('drunet_psnr','Joint + DRUNet','#008b85')]):
        bars=axes[1].bar(ix+(j-.5)*.3,[r[key] for r in trad],.3,label=label,color=color);axes[1].bar_label(bars,fmt='%.2f',padding=3)
    axes[1].set_xticks(ix,['Close / high sigma','Clipped close / high sigma']);axes[1].set(ylabel='Mean PSNR (dB)',title='19 paired cases per condition / identical DSP');axes[1].set_ylim(0,36);axes[1].legend(fontsize=9)
    for ax in axes:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    finish(fig,'speed_and_bm3d.png')
    # Select a median-gain example, not the maximum gain, and disclose selection.
    sorted_cases=sorted([r for r in mixed if r['repeat']==1],key=lambda r:r['metrics']['Joint_DRUNet']['psnr']-r['metrics']['V1_DRUNet']['psnr'])
    hero=sorted_cases[len(sorted_cases)//2];comparison(hero,'hero.png',['Input','V1_DRUNet','Joint_DRUNet'])
    triptych(hero,'cover.png')
    write_selection=dict(hero=dict(image=hero['image'],seed=hero['seed'],mode=hero['mode'],rule='median paired gain among all19 high-sigma close cases'))
    report_examples = []
    for i in (0,2,6,10,14,18):
        row=next(r for r in mixed if r['repeat']==1 and r['image']==sorted(set(v['image'] for v in mixed))[i])
        comparison(row,f'comparison_{Path(row["image"]).stem}.png')
        if row is hero:
            report_examples.append('cover.png')
        else:
            path = f'report_comparison_{Path(row["image"]).stem}.png'
            triptych(row,path)
            report_examples.append(path)
    write_selection['report_examples'] = report_examples
    with (DIRECTORY/'visual_selection.json').open('w',encoding='utf-8') as f:json.dump(write_selection,f,ensure_ascii=False,indent=2)
    from joint_spectral import estimate_interference_joint
    folder=DIRECTORY/hero['artifacts']; observation=np.load(folder/'observation.npy');filtered,peaks=estimate_interference_joint(observation)
    def spectrum(array):
        h,w=array.shape[:2]; window=np.hanning(h)[:,None]*np.hanning(w)[None,:]
        return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(array.mean(axis=2)*window))))
    before,after=spectrum(observation),spectrum(filtered);maximum=max(before.max(),after.max())
    fig,axes=plt.subplots(1,4,figsize=(14,4.0))
    for ax,array,title in zip(axes,[observation.clip(0,1),(.5+observation-filtered).clip(0,1),before,after],
                            ['Observed','Estimated interference + 0.5','Log spectrum before','Log spectrum after']):
        ax.imshow(array,cmap='magma' if array.ndim==2 else None,vmin=0 if array.ndim==2 else None,vmax=maximum if array.ndim==2 else None);ax.set_title(title);ax.axis('off')
    finish(fig,'spectral_evidence.png')
    resolution=load('resolution_diagnostic.json');folder=DIRECTORY/resolution['artifacts']
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),facecolor='#101827')
    for ax,name in zip(axes,['Input','V1','Joint']):
        ax.imshow(read(folder/(name.lower()+'.png')));value=resolution['input_metrics'] if name=='Input' else resolution['outputs'][name]['metrics']
        ax.set_title(f'{name} | {value["psnr"]:.2f} dB',color='white');ax.axis('off')
    fig.tight_layout();fig.savefig(DIRECTORY/'native.png',dpi=180,facecolor=fig.get_facecolor());plt.close(fig)
    regression=load('regression_metrics.json')
    for row in regression:
        comparison(row,f'regression_{Path(row["image"]).stem}.png')
        triptych(row,f'report_regression_{Path(row["image"]).stem}.png')
    negatives=load('negative_diagnostic.json')['cases'];fig,axes=plt.subplots(2,3,figsize=(10,6))
    for j,row in enumerate(negatives[:2]):
        folder=DIRECTORY/row['artifacts']
        for ax,key,label in zip(axes[j],['reference','input','dsp'],['Natural texture reference','Observed','Joint DSP result']):
            ax.imshow(read(folder/(key+'.png')));ax.set_title(label);ax.axis('off')
    finish(fig,'negative.png')
    flow=[('RGB observation','Original observation y'),('FFT proposals','Hann window + detrending'),('Joint phase estimation','Variable projection + analytic gradient'),
          ('Conditional validation','MSE gain + spatial coherence'),('Subtract interference','Keep fitted trend in the image'),('CNN restoration','RGB + global sigma map')]
    fig,axes=plt.subplots(2,3,figsize=(12,4.4))
    for ax,(title,text) in zip(axes.ravel(),flow):
        ax.axis('off');ax.text(.02,.70,title,fontsize=14,weight='bold',color='#112b40');ax.text(.02,.37,text,fontsize=10,color='#47566b');ax.text(.91,.55,'→',fontsize=24,color='#008b85')
    finish(fig,'pipeline.png')
    build_gallery(rows,summary,hero)
    print('Figures and offline gallery generated',flush=True)


def build_gallery(rows,summary,hero):
    short=[]
    for row in rows:
        short.append({k:row[k] for k in ('image','mode','seed','repeat','artifacts','metrics','matching','spacing')})
    data=json.dumps(short,ensure_ascii=False).replace('</','<\\/')
    table=''.join('<tr><td>'+MODES[g['mode']]+'</td>'+''.join(f'<td>{g["metrics"][k]["psnr"]:.2f}</td>' for k in ['Input','CNN_only','V1_DRUNet','Joint_CourseCNN','Joint_DRUNet'])+'</tr>' for g in sorted(summary['groups'],key=lambda g:['gaussian','separated','close','clipped_close'].index(g['mode'])))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>联合 DSP 与 CNN 图像恢复展示</title>
<style>*{box-sizing:border-box}body{margin:0;background:#0c1421;color:#edf4ff;font:16px/1.65 "Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:40px 28px}h1{font-size:38px;line-height:1.25;max-width:850px;margin:12px 0 20px}h2{font-size:25px;margin-top:46px}p{color:#b8c7db;max-width:970px}.eyebrow{color:#61d8c6;letter-spacing:2px}a{color:#61d8c6}img.chart{width:100%;border-radius:8px;margin:12px 0;background:white}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}.card{border:1px solid #294055;border-radius:12px;overflow:hidden;background:#142131}.info{padding:13px 16px}.info p{font-size:13px;margin:4px 0}.frame{position:relative;aspect-ratio:3/2;background:#09101b;overflow:hidden}.frame img{position:absolute;width:100%;height:100%;object-fit:contain;left:0;top:0}.frame .after{clip-path:inset(0 50% 0 0)}.frame .line{position:absolute;left:50%;height:100%;border-left:2px solid white;pointer-events:none}.frame input{position:absolute;bottom:8px;left:5%;width:90%;cursor:ew-resize;accent-color:#43dcc1}.controls{display:flex;gap:12px;flex-wrap:wrap;position:sticky;top:0;background:#0c1421ed;z-index:5;padding:14px 0;margin:22px 0}select,button{background:#1c3046;color:white;padding:9px 12px;border:1px solid #38526e;border-radius:6px;font:inherit}.badge{color:#5ce2bd;font-size:13px}.fail{color:#ffc978}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #294055;padding:12px;text-align:right}th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}details{margin:20px 0}summary{cursor:pointer;font-size:19px}footer{margin-top:50px;color:#8da2be;font-size:13px}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}h1{font-size:30px}}@media(max-width:580px){.grid{grid-template-columns:1fr}main{padding:25px 16px}}</style>
<main><div class="eyebrow">数字信号处理课程 · 完整可复现实验</div><h1>近邻变频条纹的联合估计<br>与学习型图像恢复</h1>
<p>从观测中估计连续频率、二阶相位及 RGB 幅相，验证分量后重建并减去条纹，再由 CNN 恢复随机噪声。下方保留全部 152 个冻结案例，可切换基线、自训练 CNN 和预训练 DRUNet。</p>
GALLERY_LINKS
<img class="chart" src="hero.png" alt="近邻条纹的同图前后对比"><p>首图规则：19 个高噪声近邻案例中，按新版相对旧版的 PSNR 增益排序，取中位数案例。不是最高分案例。</p>
<h2>冻结验证的总体结果</h2><div class="scroll"><table><thead><tr><th>条件 每组38次</th><th>输入</th><th>仅 DRUNet</th><th>旧版与 DRUNet</th><th>联合与自训练 CNN</th><th>联合与 DRUNet</th></tr></thead><tbody>TABLE</tbody></table></div>
<p>单位 dB，RGB PSNR 越高越好。19 张 Kodak 图未参与本项目调参或自训练 CNN 训练；每张图有 25/255 与 50/255 两个高斯噪声水平。长边缩至 256。公开 DRUNet 的原始训练交集未独立核验。这是受控合成实验，不能等同于真实相机噪声评测。</p>
<img class="chart" src="summary.png" alt="四类噪声平均PSNR"><h2>多图滑块展示</h2><p>滑块左侧显示恢复结果，右侧显示比较输入。默认展示全部 19 张高噪声近邻条纹图。检测未完全匹配或性能下降的案例会明确标记。</p>
<div class="controls"><label>噪声 <select id="mode"><option value="close">近邻条纹</option><option value="separated">分离条纹</option><option value="clipped_close">饱和近邻条纹</option><option value="gaussian">纯高斯</option><option value="all">所有条件</option></select></label><label>强度 <select id="level"><option value="1">50/255</option><option value="0">25/255</option><option value="all">两个水平</option></select></label><label>比较 <select id="before"><option value="Input">含噪输入</option><option value="V1_DRUNet">旧版与 DRUNet</option><option value="CNN_only">仅 DRUNet</option><option value="CourseCNN_only">仅自训练 CNN</option></select></label><label>结果 <select id="after"><option value="Joint_DRUNet">联合与 DRUNet</option><option value="Joint_CourseCNN">联合与自训练 CNN</option><option value="DSP">仅联合 DSP</option></select></label><button id="reset">恢复默认</button></div><p id="count"></p><div class="grid" id="grid"></div>
<h2>自主实现与机制证据</h2><img class="chart" src="pipeline.png" alt="实现流程"><img class="chart" src="spectral_evidence.png" alt="估计干扰和处理前后频谱"><img class="chart" src="spacing.png" alt="频率间距诊断"><img class="chart" src="training.png" alt="自主训练曲线"><img class="chart" src="paired_and_parameters.png" alt="所有案例配对结果及参数误差"><img class="chart" src="speed_and_bm3d.png" alt="运行时间与传统BM3D对照">
<h2>原始分辨率展示</h2><img class="chart" src="native.png" alt="768分辨率恢复"><p>768×512 的既有摩托车图，用已暴露失败案例的条纹参数做补充回归。该图不属于新增冻结确认集。分块推理采用上下文重叠和核心区裁剪，提供低内存选项。</p>
<details><summary>已知失败的修复</summary><p>以下 3 个原版漏检案例用于回归；调参过程已经看过它们。</p><img class="chart" src="regression_0050.png" alt="0050回归"><img class="chart" src="regression_0054.png" alt="0054回归"><img class="chart" src="regression_0067.png" alt="0067回归"></details>
<details><summary>适用边界与天然纹理负例</summary><img class="chart" src="negative.png" alt="天然周期纹理负例"><p>全局规则天然纹理可能与条纹干扰不可区分。上排展示会误删的全局周期纹理，下排展示被保护的局部纹理。真实图包含栅栏、织物、建筑重复纹理时，可以关闭条纹去除或降低 strength。不能宣称普遍无误删、适配任意噪声或所有近邻频率都可分辨。</p></details>
<footer>工程实现、训练协议、逐案指标与冻结哈希均保存在同目录及 results/course_training。图片来自 Kodak 数据集；仅 CNN 输出为模型推理，展示图片没有生成式重绘。<br><a href="confirmation_summary.json">汇总 JSON</a> · <a href="confirmation_metrics.json">152 案例记录</a> · <a href="frozen_protocol.json">冻结协议</a> · <a href="../../FINAL_REPORT.md">完整实现与汇报文档</a> · <a href="../extreme/index.html">V3 截断感知优化与114次验证</a></footer></main>
<script>const rows=DATA;const names={Input:'含噪输入',V1_DRUNet:'旧版与 DRUNet',CNN_only:'仅 DRUNet',CourseCNN_only:'仅自训练 CNN',Joint_DRUNet:'联合与 DRUNet',Joint_CourseCNN:'联合与自训练 CNN',DSP:'仅联合 DSP'};const modes=MODES;const byId=id=>document.getElementById(id);function render(){const mode=byId('mode').value,level=byId('level').value,before=byId('before').value,after=byId('after').value;const selected=rows.filter(r=>(mode==='all'||r.mode===mode)&&(level==='all'||String(r.repeat)===level));byId('count').textContent=`显示 ${selected.length} / 152 个完整冻结案例`;const grid=byId('grid');grid.replaceChildren();for(const r of selected){const card=document.createElement('article');card.className='card';const frame=document.createElement('div');frame.className='frame';for(const [key,cls]of [[before,'before'],[after,'after']]){const img=document.createElement('img');img.src=r.artifacts+'/'+key.toLowerCase()+'.png';img.alt=r.image+' '+names[key];img.className=cls;img.loading='lazy';frame.append(img)}const line=document.createElement('div');line.className='line';frame.append(line);const slider=document.createElement('input');slider.type='range';slider.min='0';slider.max='100';slider.value='50';slider.setAttribute('aria-label',r.image+' 前后对比位置');slider.addEventListener('input',()=>{frame.querySelector('.after').style.clipPath=`inset(0 ${100-slider.value}% 0 0)`;line.style.left=slider.value+'%'});frame.append(slider);const info=document.createElement('div');info.className='info';const heading=document.createElement('strong');heading.textContent=r.image+' · '+modes[r.mode];info.append(heading);const metric=document.createElement('p');metric.textContent=`${names[before]} ${r.metrics[before].psnr.toFixed(2)} → ${names[after]} ${r.metrics[after].psnr.toFixed(2)} dB`;info.append(metric);const badge=document.createElement('span');const m=r.matching.Joint;badge.className='badge'+(m.matched<m.expected||m.detected>m.expected?' fail':'');badge.textContent=`分量匹配 ${m.matched}/${m.expected} · 检出 ${m.detected} · σ ${(r.repeat===0?25:50)}/255`;info.append(badge);const seed=document.createElement('p');seed.textContent=`seed ${r.seed}`+(r.spacing===null?'':` · 近邻间距 ${r.spacing.toFixed(2)} cycles/image`);info.append(seed);card.append(frame,info);grid.append(card)}}for(const id of ['mode','level','before','after'])byId(id).addEventListener('change',render);byId('reset').addEventListener('click',()=>{byId('mode').value='close';byId('level').value='1';byId('before').value='Input';byId('after').value='Joint_DRUNet';render()});render();</script></html>'''
    links = [("../cubic/index.html", "三阶变频条纹的盲恢复与纹理对照"),
             ("../photo_cases/screen/index.html", "实拍屏幕文档的原图与恢复图盲评"),
             ("../photo_cases/ui_moire/index.html", "两张拍屏界面的彩色莫尔纹原尺寸对照"),
             ("../paired_moire/index.html", "公开拍屏数据的配对实验与文字保真对照"),
             ("../moire_training_ablation/index.html", "训练数据消融 · 合成、实拍和混合微调")]
    navigation = '\n'.join(f'<p><a href="{path}">{label}</a></p>' for path, label in links
                           if (DIRECTORY/path).is_file())
    page=page.replace('GALLERY_LINKS',navigation).replace('TABLE',table).replace('DATA',data).replace('MODES',json.dumps(MODES,ensure_ascii=False))
    (DIRECTORY/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
