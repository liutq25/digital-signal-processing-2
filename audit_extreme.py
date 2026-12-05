"""Check v3 hashes, every observation/output, summaries and gallery resources."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
import re
import numpy as np
from PIL import Image
from benchmark_extreme import OUT,ROOT,summary
from benchmark_final import synthesize
from benchmark_refined import digest,resize,metrics


def main():
    checks=0;pngs=0
    def require(condition,message):
        nonlocal checks
        checks+=1
        if not condition:raise AssertionError(message)
    manifest=json.loads((OUT/'frozen_protocol.json').read_text(encoding='utf-8'))
    for name,sha in manifest['code_sha256'].items():require(digest(ROOT/name)==sha,'Changed source '+name)
    for name,sha in manifest['weights_sha256'].items():require(digest(ROOT/'results/checkpoints'/name)==sha,'Changed checkpoint '+name)
    for name,sha in manifest['image_hashes'].items():require(digest(ROOT/'data/final_kodak'/name)==sha,'Changed scene '+name)
    paths=sorted((ROOT/'data/final_kodak').glob('*.png'))
    originals=json.loads((ROOT/'results/final/confirmation_metrics.json').read_text(encoding='utf-8'))
    old_lookup={(r['image'],r['seed']):r for r in originals if r['mode']=='clipped_close'}
    regenerated={}
    for i,path in enumerate(paths):
        clean=resize(path)
        for repeat in (0,1):
            seed=20261014+100*i+repeat;cases=list(synthesize(clean,seed,i,repeat))
            for mode,obs,truth in [cases[0],cases[-1]]:
                if mode=='gaussian':obs=np.rint(obs.clip(0,1)*255)/255;mode='clipped_gaussian'
                regenerated[(path.name,seed,mode)]=(obs,truth['truth'])
    for stage,expected in [('regression',38),('verification',76)]:
        rows=json.loads((OUT/(stage+'_metrics.json')).read_text(encoding='utf-8'))
        saved_summary=json.loads((OUT/(stage+'_summary.json')).read_text(encoding='utf-8'))
        require(len(rows)==expected,'Incomplete stage '+stage)
        require(len({(r['image'],r['seed'],r['mode']) for r in rows})==expected,'Duplicate cases')
        require(summary(rows)==saved_summary,'Aggregation or bootstrap differs')
        for row in rows:
            clean=resize(ROOT/'data/final_kodak'/row['image']);folder=OUT/row['artifacts']
            obs=np.load(folder/'observation.npy')
            if stage=='regression':
                old=old_lookup[(row['image'],row['seed'])]
                expected_obs=np.load(ROOT/'results/final'/old['artifacts']/'observation.npy');truth=old['truth']
                require(row['metrics']['V2_DRUNet']==old['metrics']['Joint_DRUNet'],'V2 reproduction changed')
                require(row['metrics']['V2_CourseCNN']==old['metrics']['Joint_CourseCNN'],'Course reproduction changed')
            else:expected_obs,truth=regenerated[(row['image'],row['seed'],row['mode'])]
            require(np.array_equal(obs,expected_obs),'Input not reproducible')
            require(row['truth']==truth,'Truth differs')
            require(abs(metrics(obs,clean)['psnr']-row['metrics']['Input']['psnr'])<1e-6,'Input metric differs')
            if row['mode']=='clipped_gaussian':require(not row['peaks'],'False periodic detection in Gaussian control')
            for label in ['Optimized_DRUNet','Optimized_CourseCNN']:
                output=np.load(folder/(label.lower()+'.npy'))
                require(output.shape==clean.shape and np.isfinite(output).all(),'Bad restored array')
                require(metrics(output,clean)==row['metrics'][label],'Restored float metrics differ')
                info=row['refinement'][label]
                require(info['iterations_run']==4 and len(info['history'])==4,'Wrong fixed update count')
                require(all(np.isfinite(v) for v in [info['initial_sigma'],info['sigma']]),'Nonfinite noise estimate')
            for label in ['reference','input',*[m.lower() for m in row['metrics'] if m!='Input']]:
                with Image.open(folder/(label+'.png')) as image:
                    require(image.size==(clean.shape[1],clean.shape[0]),'Bad PNG dimensions');image.verify();pngs+=1
    tiles=json.loads((OUT/'tiling.json').read_text(encoding='utf-8'));require(tiles['complete'],'Incomplete tiling')
    for row in tiles['cases']:
        require(row['max_error']<=2e-6,'Tiling output error')
        require(max(row['optimized_info']['max_input_shape'])<=512,'Tiling input limit exceeded')
        require(row['optimized_info']['cnn_calls']<row['v2_cnn_calls'],'No tile call reduction')
    page=(OUT/'index.html').read_text(encoding='utf-8');refs=re.findall(r'(?:href|src)="([^"]+)"',page)
    for ref in refs:
        path = ref.partition('#')[0]
        if path:
            require((OUT/path).is_file(),'Missing gallery resource '+ref)
    report = (ROOT/'FINAL_REPORT.md').read_text(encoding='utf-8')
    require('## 18 饱和截断感知恢复与推理优化' in report,'Missing explanation')
    result=dict(passed=True,checks=checks,regression=38,new_noise_verification=76,verified_case_pngs=pngs,
                scope='New noise only, exposed scene identities',frozen_code_and_weights_verified=True)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
