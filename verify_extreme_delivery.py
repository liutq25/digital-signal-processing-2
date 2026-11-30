"""Compare real CLI files with frozen paired evaluation outputs."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent;E=ROOT/'results/extreme'
rows=json.loads((E/'regression_metrics.json').read_text(encoding='utf-8'))
row=next(r for r in rows if r['image']=='kodim01.png' and r['seed']==20261007)
checks={}
for name in ['drunet','course']:
    folder=E/('cli_'+name);info=json.loads((folder/'inference.json').read_text(encoding='utf-8'))
    output=np.asarray(Image.open(folder/'restored.png'))
    label='Optimized_DRUNet' if name=='drunet' else 'Optimized_CourseCNN'
    expected=np.asarray(Image.open(E/row['artifacts']/(label.lower()+'.png')))
    error=int(np.abs(output.astype(int)-expected.astype(int)).max())
    assert output.shape==expected.shape and error<=1
    assert info['method']=='censored_joint' and info['cnn']==name
    assert info['refinement']['iterations_run']==4
    assert abs(info['sigma']-row['refinement'][label]['sigma'])<1e-8
    checks[name]=dict(shape=list(output.shape),max_png_difference_levels=error,iterations=4,sigma=info['sigma'],tile_size=info['tile_size'])
(E/'cli_verification.json').write_text(json.dumps(dict(passed=True,cases=checks),indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2))
