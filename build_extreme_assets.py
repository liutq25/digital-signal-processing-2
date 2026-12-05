"""Scientific figures and a complete offline gallery for the frozen v3 run."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from restoration import ROOT

OUT=ROOT/'results/extreme'
COLORS=['#738096','#4d9fc9','#9b86c8','#18aa91']
plt.rcParams.update({'font.size':12,'axes.titlesize':14,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11})


def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))


def image(row,key):return np.asarray(Image.open(OUT/row['artifacts']/(key.lower()+'.png')))


def comparison(row,name,crop=True):
    keys=['Input','V2_DRUNet','Optimized_DRUNet']; titles=['Noisy input','V2 joint DSP + DRUNet','Clipping-aware refinement']
    fig,axes=plt.subplots(2 if crop else 1,3,figsize=(12,7.4 if crop else 3.5),squeeze=False)
    for j,(key,title) in enumerate(zip(keys,titles)):
        a=image(row,key); h,w=a.shape[:2]; size=min(h,w)//2
        axes[0,j].imshow(a);axes[0,j].set_title(f'{title}\nPSNR {row["metrics"][key]["psnr"]:.2f} dB',fontsize=16)
        if crop:axes[1,j].imshow(a[(h-size)//2:(h+size)//2,(w-size)//2:(w+size)//2]);axes[1,j].set_title('Same center crop',fontsize=12)
    for ax in axes.ravel():ax.axis('off')
    if crop:
        fig.suptitle(f'{row["image"]} | sigma {25 if row["repeat"]==0 else 50}/255 | seed {row["seed"]}',fontsize=16)
        fig.tight_layout(rect=(0,0,1,.94))
    else:
        fig.tight_layout()
    fig.savefig(OUT/name,dpi=160,bbox_inches='tight');plt.close(fig)


def main():
    regression=load('regression_metrics.json');verification=load('verification_metrics.json');tiling=load('tiling.json')
    if len(regression)!=38 or len(verification)!=76:raise ValueError('Incomplete benchmark')
    summaries=[load('regression_summary.json')['groups'][0],*load('verification_summary.json')['groups']]
    fig,axes=plt.subplots(1,2,figsize=(9,4.6))
    labels=['38 exposed\nstripes','38 new-noise\nstripes','38 new-noise\nGaussian']
    summaries=[summaries[0],next(g for g in summaries[1:] if g['mode']=='clipped_close'),next(g for g in summaries[1:] if g['mode']=='clipped_gaussian')]
    x=np.arange(3); width=.2
    for i,key in enumerate(['V2_DRUNet','Optimized_DRUNet','V2_CourseCNN','Optimized_CourseCNN']):
        vals=[g['metrics'][key]['psnr'] for g in summaries]
        axes[0].bar(x+(i-1.5)*width,vals,width,label=key.replace('_',' '),color=['#718499','#17aa90','#9b8fae','#ddb26b'][i])
    axes[0].set_xticks(x,labels,fontsize=11);axes[0].set_ylabel('RGB PSNR (dB)');axes[0].set_ylim(0,40);axes[0].legend(fontsize=10,loc='lower right');axes[0].set_title('All cases; four updates')
    gains=np.array([r['metrics']['Optimized_DRUNet']['psnr']-r['metrics']['V2_DRUNet']['psnr'] for r in regression])
    axes[1].axhline(0,color='#9fa8b4',lw=1);axes[1].bar(np.arange(38),gains,color=['#17aa90' if g>=0 else '#da9268' for g in gains])
    axes[1].set_xlabel('All 38 exposed regression observations');axes[1].set_ylabel('Paired PSNR gain (dB)');axes[1].set_title('No per-case best-iteration selection')
    fig.tight_layout();fig.savefig(OUT/'summary.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4.4)); methods=['V2_DRUNet','Sigma_only','Censored_old_sigma','Optimized_DRUNet']
    means=[np.mean([r['metrics'][m]['psnr'] for r in regression]) for m in methods]
    axes[0].bar(np.arange(4),means,color=COLORS);axes[0].set_xticks(np.arange(4),['V2\nbaseline','Middle MAD\nonly','Latent\nold sigma','Both\nchanges'],fontsize=11)
    axes[0].set_ylim(0,38);axes[0].set_ylabel('Mean PSNR (dB)');axes[0].set_title('38-case regression ablation')
    for i,m in enumerate(means):axes[0].text(i,m+.35,f'{m:.2f}',ha='center',fontsize=11)
    true=np.array([r['sigma_true']*255 for r in regression]); old=np.array([r['sigma_estimate']*255 for r in regression]);new=np.array([r['middle_sigma']*255 for r in regression])
    axes[1].plot([0,60],[0,60],color='#b6bec8',label='Ideal');axes[1].scatter(true-.6,old,c='#718499',s=25,label='Global Haar MAD');axes[1].scatter(true+.6,new,c='#17aa90',s=25,label='Predicted-middle MAD')
    axes[1].set_xlabel('True sigma (0..255; evaluation only)');axes[1].set_ylabel('Estimated sigma (0..255)');axes[1].set_title('Noise estimation bias');axes[1].legend(fontsize=10)
    fig.tight_layout();fig.savefig(OUT/'ablation.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4.3)); labels=[f'{r["shape"][0]} x {r["shape"][1]}' for r in tiling['cases']]; x=np.arange(len(labels))
    for i,(key,label) in enumerate([('full_seconds','Whole image'),('v2_tiled_seconds','V2 tiles'),('optimized_tiled_seconds','Merged boundary cores')]):
        vals=[r[key] for r in tiling['cases']];axes[0].bar(x+(i-1)*.24,vals,.24,label=label,color=COLORS[i])
    axes[0].set_xticks(x,labels);axes[0].set_ylabel('Seconds (CPU, four threads)');axes[0].set_title('Same context limit');axes[0].legend(fontsize=10)
    old=[r['v2_cnn_calls'] for r in tiling['cases']];new=[r['optimized_info']['cnn_calls'] for r in tiling['cases']]
    axes[1].bar(x-.15,old,.3,label='V2',color=COLORS[0]);axes[1].bar(x+.15,new,.3,label='Optimized',color=COLORS[3]);axes[1].set_xticks(x,labels);axes[1].set_ylabel('CNN calls');axes[1].set_title('Context bound: 512 x 512');axes[1].legend()
    fig.tight_layout();fig.savefig(OUT/'tiling.png',dpi=170);plt.close(fig)
    high=[r for r in regression if r['repeat']==1]
    ordered=sorted(high,key=lambda r:r['metrics']['Optimized_DRUNet']['psnr']-r['metrics']['V2_DRUNet']['psnr']);hero=ordered[len(ordered)//2]
    selection=dict(rule='Median paired PSNR gain among all19 high-noise exposed clipping regressions; fixed scene indices0,2,6,10,14,18 for more examples',
                   hero=dict(image=hero['image'],seed=hero['seed'],gain=hero['metrics']['Optimized_DRUNet']['psnr']-hero['metrics']['V2_DRUNet']['psnr']))
    failure=min(regression,key=lambda row:row['metrics']['V2_DRUNet']['psnr'])
    selection['failure_example']=dict(rule='Lowest V2 PSNR among all38 exposed clipped regressions, not selected by V3 gain',image=failure['image'],seed=failure['seed'])
    (OUT/'visual_selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    comparison(hero,'hero.png');comparison(hero,'cover.png',False)
    comparison(failure,'failure_repair.png');comparison(failure,'report_failure_repair.png',False)
    for i in (0,2,6,10,14,18):comparison(high[i],f'comparison_{i:02d}.png')
    (OUT/'index.html').write_text(gallery(regression,verification,summaries),encoding='utf-8')
    print('Figures and114-case gallery built',flush=True)


def gallery(regression,verification,groups):
    for row in regression+verification:
        with Image.open(OUT/row['artifacts']/'reference.png') as picture:
            row['display_ratio']=picture.width/picture.height
    data=json.dumps(regression+verification,ensure_ascii=False).replace('</','<\\/')
    table=''.join(f'<tr><td>{label}</td><td>{g["n"]}</td><td>{g["metrics"]["V2_DRUNet"]["psnr"]:.2f}</td><td>{g["metrics"]["Optimized_DRUNet"]["psnr"]:.2f}</td><td>{g["metrics"]["V2_CourseCNN"]["psnr"]:.2f}</td><td>{g["metrics"]["Optimized_CourseCNN"]["psnr"]:.2f}</td></tr>' for label,g in zip(['已暴露饱和条纹回归','新噪声饱和条纹验证','新噪声饱和高斯验证'],groups))
    return r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>截断感知图像恢复与推理优化</title><style>
    *{box-sizing:border-box}body{margin:0;background:#0c1420;color:#e8eef6;font-family:"Microsoft YaHei",system-ui,sans-serif}main{max-width:1320px;margin:auto;padding:44px 28px}h1{font-size:40px;line-height:1.3}h2{margin-top:42px}p{line-height:1.75;color:#b5c5d8}a{color:#54d8b9}.eyebrow{color:#54d8b9}.chart{display:block;width:100%;border-radius:10px;background:white;margin:20px 0}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:12px;border-bottom:1px solid #304159;text-align:right}td:first-child,th:first-child{text-align:left}.scroll{overflow-x:auto}.controls{display:flex;gap:12px;flex-wrap:wrap;position:sticky;top:0;padding:12px 0;background:#0c1420ee;z-index:3}select,button{background:#20354c;color:white;border:1px solid #49647e;border-radius:5px;padding:9px;font:inherit}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px}.card{background:#172438;border:1px solid #304159;border-radius:10px;overflow:hidden}.frame{position:relative;aspect-ratio:1.5;background:#070d15}.frame img{position:absolute;width:100%;height:100%;object-fit:contain}.frame .after{clip-path:inset(0 50% 0 0)}.line{position:absolute;left:50%;height:100%;border-left:2px solid white;pointer-events:none}.frame input{position:absolute;bottom:8px;left:5%;width:90%;accent-color:#42d9b7;cursor:ew-resize}.info{padding:15px}.info p{font-size:13px;margin:8px 0}.gain{color:#62dfbe}.loss{color:#ffc083}details{margin:28px 0}summary{cursor:pointer;font-size:19px}footer{margin-top:42px;font-size:13px;color:#8ba0b8}@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}h1{font-size:30px}}@media(max-width:580px){main{padding:25px 16px}.grid{grid-template-columns:1fr}}
    </style><main><div class="eyebrow">数字信号处理课程 · V3 截断模型与工程优化</div><h1>让饱和截断进入恢复模型<br>减少重复的 CNN 推理</h1><p>沿用已验证的联合谱估计，增加截断高斯条件均值、较少受饱和影响的 Haar MAD 和固定四次 DSP–CNN 更新。所有恢复只接收含噪观测；图片来自实际算法输出，没有生成式重绘。</p><p><a href="../final/index.html">V2 未截断主线与152次冻结结果</a> · <a href="../../FINAL_REPORT.md#18-饱和截断感知恢复与推理优化">完整优化解释与运行方法</a></p><img src="hero.png" class="chart" alt="按中位数增益选择的同图恢复对比"><p>首图取全部19个高噪声回归观测的中位数增益，完整统计包含下降案例。滑块左侧是结果，右侧是比较基线。</p><h2>全部观测的平均 PSNR</h2><div class="scroll"><table><thead><tr><th>实验条件</th><th>观测数</th><th>V2 DRUNet</th><th>截断感知 DRUNet</th><th>V2 自训练 CNN</th><th>截断感知自训练 CNN</th></tr></thead><tbody>TABLE</tbody></table></div><p>单位 dB。这里的19张图在 V2 阶段已经被查看。38次旧输入是回归，另外76次使用冻结后的新噪声种子；后者只验证新噪声实例，不能当成未见图像验证。公开 DRUNet 的训练交集未独立核验。</p><img src="summary.png" class="chart" alt="全部案例统计及逐案增益"><h2>完整多图对比</h2><div class="controls"><label>阶段 <select id="stage"><option value="regression">旧输入回归</option><option value="verification">新噪声验证</option><option value="all">全部114次</option></select></label><label>条件 <select id="mode"><option value="clipped_close">饱和近邻条纹</option><option value="clipped_gaussian">饱和高斯</option><option value="all">全部条件</option></select></label><label>强度 <select id="level"><option value="1">50/255</option><option value="0">25/255</option><option value="all">两个水平</option></select></label><label>比较 <select id="before"><option value="V2_DRUNet">V2 DRUNet</option><option value="Input">含噪输入</option><option value="V2_CourseCNN">V2 自训练 CNN</option></select></label><label>结果 <select id="after"><option value="Optimized_DRUNet">截断感知 DRUNet</option><option value="Optimized_CourseCNN">截断感知自训练 CNN</option></select></label><button id="reset">恢复默认</button></div><p id="count"></p><div id="grid" class="grid"></div><h2>从噪声估计到截断像素恢复</h2><img src="ablation.png" class="chart" alt="两项修改的消融与噪声估计偏差"><p>固定全局参数与四次更新，未按每张图片的真值挑选最佳次数。截断条件均值是统计估计，不会恢复所有已经丢失的细节。纹理密集或完全饱和的场景仍可能让噪声估计偏差。</p><h2>边缘核心区合并</h2><img src="tiling.png" class="chart" alt="上下文限制一致的分块调用与运行时间"><p>将边缘未使用的上下文预算用于核心输出，单次 CNN 输入仍不超过512×512。两个 CPU 诊断的输出与整图一致；计时是本机单次测量，不保证其他硬件同样加速。DSP 仍使用全图内存。</p><details><summary>旧版最差饱和案例的修复</summary><img class="chart" src="failure_repair.png" alt="按V2最低PSNR选取的失败修复"><p>该场景按旧V2在38次回归中的最低PSNR选取，用于解释饱和失配；它是已暴露回归，不能代替总体均值。</p></details><details><summary>固定六场景的完整图与同位置裁剪</summary>PRESETS</details><details><summary>需要主动说明的边界</summary><p>必须明确输入满足加性高斯噪声加条纹后截断的假设，才开启 --clipped。JPEG、真实手机泊松噪声、复杂摩尔纹没有验证。全局天然周期纹理仍可能被误删，可以 --no-periodic。迭代增加运行代价，标准未截断主线仍使用 V2。没有宣称新的学术最优结果。</p></details><footer><a href="regression_metrics.json">38次回归明细</a> · <a href="verification_metrics.json">76次新噪声明细</a> · <a href="frozen_protocol.json">参数与源码冻结协议</a> · <a href="tiling.json">分块测量</a></footer></main><script>
    const rows=DATA,names={Input:'含噪输入',V2_DRUNet:'V2 DRUNet',V2_CourseCNN:'V2 自训练 CNN',Optimized_DRUNet:'截断感知 DRUNet',Optimized_CourseCNN:'截断感知自训练 CNN'},byId=id=>document.getElementById(id);function render(){let selected=rows.filter(r=>(byId('stage').value==='all'||r.stage===byId('stage').value)&&(byId('mode').value==='all'||r.mode===byId('mode').value)&&(byId('level').value==='all'||String(r.repeat)===byId('level').value));byId('count').textContent=`显示 ${selected.length} / 114 个观测`;let before=byId('before').value,after=byId('after').value;byId('grid').replaceChildren();for(const r of selected){let card=document.createElement('article');card.className='card';let frame=document.createElement('div');frame.className='frame';frame.style.aspectRatio=String(r.display_ratio);for(let [key,cls]of [[before,'before'],[after,'after']]){let img=document.createElement('img');img.src=r.artifacts+'/'+key.toLowerCase()+'.png';img.alt=r.image+' '+names[key];img.className=cls;img.loading='lazy';frame.append(img)}let line=document.createElement('div');line.className='line';frame.append(line);let slider=document.createElement('input');slider.type='range';slider.min='0';slider.max='100';slider.value='50';slider.setAttribute('aria-label',r.image+' '+r.seed+' 前后对比位置');slider.addEventListener('input',()=>{frame.querySelector('.after').style.clipPath=`inset(0 ${100-slider.value}% 0 0)`;line.style.left=slider.value+'%'});frame.append(slider);let info=document.createElement('div');info.className='info';let title=document.createElement('strong');title.textContent=r.image+' · '+(r.stage==='regression'?'回归':'新噪声');info.append(title);let metric=document.createElement('p');metric.textContent=`${names[before]} ${r.metrics[before].psnr.toFixed(2)} → ${names[after]} ${r.metrics[after].psnr.toFixed(2)} dB`;info.append(metric);let gain=r.metrics[after].psnr-r.metrics[before].psnr;let badge=document.createElement('span');badge.className=gain<-.1?'loss':'gain';badge.textContent=`配对增益 ${gain>=0?'+':''}${gain.toFixed(2)} dB`+(gain<-.1?' · 有下降':'');info.append(badge);let seed=document.createElement('p');seed.textContent=`σ ${25+25*r.repeat}/255 · seed ${r.seed} · 分量 ${r.matching.matched}/${r.matching.expected}`;info.append(seed);card.append(frame,info);byId('grid').append(card)}}for(let id of ['stage','mode','level','before'])byId(id).addEventListener('change',render);byId('after').addEventListener('change',()=>{if(byId('before').value.startsWith('V2_'))byId('before').value=byId('after').value==='Optimized_CourseCNN'?'V2_CourseCNN':'V2_DRUNet';render()});byId('reset').addEventListener('click',()=>{for(let [id,value]of [['stage','regression'],['mode','clipped_close'],['level','1'],['before','V2_DRUNet'],['after','Optimized_DRUNet']])byId(id).value=value;render()});render();</script></html>'''.replace('TABLE',table).replace('DATA',data).replace('PRESETS',''.join(f'<img class="chart" src="comparison_{i:02d}.png" alt="固定场景{i}的同图对比">' for i in (0,2,6,10,14,18)))


if __name__=='__main__':main()
