"""Check CLI outputs and document structure after final visual QA."""
import json
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image

def require(condition, message):
    if not condition:
        raise AssertionError(message)


def find_style(styles, ns, target_id, target_name):
    norm = lambda v: (v or '').replace(' ', '').lower()
    want = {norm(target_id), norm(target_name)}
    for s in styles.findall('w:style', ns):
        sid = norm(s.get('{'+ns['w']+'}styleId'))
        name_el = s.find('w:name', ns)
        sname = norm(name_el.get('{'+ns['w']+'}val') if name_el is not None else '')
        if sid in want or sname in want:
            return s
    raise AssertionError(f'Missing Word style: {target_id} ({target_name})')


ROOT=Path(__file__).resolve().parent;D=ROOT/'results/final'
results={}
for name in ('drunet','course'):
    folder=D/('cli_'+name);info=json.loads((folder/'inference.json').read_text(encoding='utf-8'))
    output=np.asarray(Image.open(folder/'restored.png'))
    baseline=np.asarray(Image.open(D/'cases/kodim01_20261007_clipped_close'/('joint_drunet.png' if name=='drunet' else 'joint_coursecnn.png')))
    error=float(np.max(np.abs(output.astype(float)-baseline.astype(float))))/255
    require(error<=1/255 and output.shape==baseline.shape, f'CLI output mismatch for {name}: err={error}')
    require(len(info['peaks'])==3 and info['cnn']==name, f'CLI metadata mismatch for {name}')
    results[name]=dict(output_shape=list(output.shape),sigma=info['sigma'],detected=len(info['peaks']),
                       max_png_difference=error,tile_size=info['tile_size'])
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
with ZipFile(ROOT/'项目最终实现与汇报详解.docx') as archive:
    styles=ET.fromstring(archive.read('word/styles.xml'));doc=ET.fromstring(archive.read('word/document.xml'))
    report_text=''.join(n.text or '' for n in doc.findall('.//w:t',ns))
    is_v3='18 饱和截断感知恢复与推理优化' in report_text
    equations,figures,tables=(10,22,7) if is_v3 else (7,17,6)
    require(len(doc.findall('.//m:oMath',ns))==equations, 'Equation count mismatch')
    title=find_style(styles,ns,'Title','Title')
    require(title.find('.//w:pBdr',ns) is None, 'Title style should not have border')
    require(title.find('.//w:color',ns).get('{'+ns['w']+'}val')=='000000', 'Title color must be 000000')
    for style_id, style_name in (('Heading1','heading 1'),('Heading2','heading 2'),('Subtitle','Subtitle')):
        style=find_style(styles,ns,style_id,style_name)
        require(style.find('.//w:color',ns).get('{'+ns['w']+'}val')=='000000', f'{style_id} color must be 000000')
    require(len(doc.findall('.//w:drawing',ns))==figures, 'Figure count mismatch')
    require(len(doc.findall('.//w:tbl',ns))==tables, 'Table count mismatch')
(D/'cli_verification.json').write_text(json.dumps(dict(passed=True,cases=results),indent=2),encoding='utf-8')
print(json.dumps(dict(cli=results,document_native_equations=equations,document_figures=figures,document_tables=tables),indent=2))
