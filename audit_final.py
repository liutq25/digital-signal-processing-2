"""Validate frozen source/data/model hashes, case completeness and gallery assets."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
import re
from pathlib import Path
import numpy as np
from PIL import Image
from benchmark_final import DIRECTORY, ROOT, MODES, digest, synthesize, summarize
from benchmark_refined import resize, metrics


def main():
    checks=0
    def require(test,message):
        nonlocal checks
        checks+=1
        if not test:raise AssertionError(message)
    manifest=json.loads((DIRECTORY/'frozen_protocol.json').read_text())
    for name,sha in manifest['code_sha256'].items():require(digest(ROOT/name)==sha,'Frozen code changed '+name)
    for name,sha in manifest['weights_sha256'].items():require(digest(ROOT/'results/checkpoints'/name)==sha,'Frozen model changed '+name)
    for image in manifest['images']:require(digest(ROOT/'data/final_kodak'/image['image'])==image['sha256'],'Changed image '+image['image'])
    rows=json.loads((DIRECTORY/'confirmation_metrics.json').read_text());summary=json.loads((DIRECTORY/'confirmation_summary.json').read_text())
    require(len(rows)==152 and summary['complete'] and summary['observations']==152,'Incomplete confirmation')
    require(len({(r['image'],r['seed'],r['mode']) for r in rows})==152,'Duplicate observations')
    lookup={(r['image'],r['seed'],r['mode']):r for r in rows};pngs=0
    for i,path in enumerate(sorted((ROOT/'data/final_kodak').glob('*.png'))):
        clean=resize(path)
        for repeat in range(2):
            seed=20261006+100*i+repeat
            for mode,observation,truth in synthesize(clean,seed,i,repeat):
                row=lookup[(path.name,seed,mode)];folder=DIRECTORY/row['artifacts']
                stored=np.load(folder/'observation.npy')
                require(np.array_equal(stored,observation),'Observation not reproducible '+str(folder))
                require(abs(metrics(stored,clean)['psnr']-row['metrics']['Input']['psnr'])<1e-6,'Input PSNR mismatch')
                require(row['truth']==truth['truth'],'Truth mismatch')
                for name in ['reference','input','v1_drunet','joint_drunet','dsp','joint_coursecnn','cnn_only','coursecnn_only']:
                    with Image.open(folder/(name+'.png')) as image:
                        require(image.size==(clean.shape[1],clean.shape[0]),'PNG shape mismatch');image.verify();pngs+=1
                require(len(row['peaks']['Joint'])<=manifest['config']['max_pairs'],'Exceeded component budget')
                require(all(np.isfinite(v) for item in row['metrics'].values() for v in item.values()),'Nonfinite metric')
    computed=summarize(rows,'confirmation')
    require(computed['groups']==summary['groups'],'Incorrect aggregation or bootstrap')
    protocol=json.loads((ROOT/'results/course_training/training_protocol.json').read_text())
    training=json.loads((ROOT/'results/course_training/training_summary.json').read_text())
    require(training['complete'] and training['steps']==2000,'Training incomplete')
    require(digest(ROOT/'results/checkpoints/course_cnn.pth')==training['checkpoint_sha256'],'Wrong selected checkpoint')
    for name,sha in protocol['source_sha256'].items():require(digest(ROOT/name)==sha,'Training source changed')
    train_hashes={p['sha256'] for p in protocol['training']};val_hashes={p['sha256'] for p in protocol['validation']}
    test_hashes={p['sha256'] for p in manifest['images']}
    require(not (train_hashes&val_hashes or train_hashes&test_hashes or val_hashes&test_hashes),'Data split overlaps')
    for p in protocol['training']+protocol['validation']:require(digest(ROOT/'data/test_clean'/p['image'])==p['sha256'],'Training image changed')
    for name in ['development.json','regression_summary.json','spacing_diagnostic.json','negative_diagnostic.json','resolution_diagnostic.json','tiling_diagnostic.json']:
        require(json.loads((DIRECTORY/name).read_text())['complete'],'Incomplete extension '+name)
    require(json.loads((DIRECTORY/'tiling_diagnostic.json').read_text())['max_error']<2e-6,'Tiling error')
    page=(DIRECTORY/'index.html').read_text(encoding='utf-8');refs=re.findall(r'(?:src|href)="([^"#]+)"',page)
    for ref in refs:
        if not re.match('https?://',ref):require((DIRECTORY/ref).is_file(),'Broken gallery link '+ref)
    require((ROOT/'FINAL_REPORT.md').is_file(),'Missing report')
    result=dict(passed=True,checks=checks,confirmation_observations=152,verified_case_pngs=pngs,
                gallery_static_resources=len(refs),selected_checkpoint_sha256=training['checkpoint_sha256'])
    (DIRECTORY/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
