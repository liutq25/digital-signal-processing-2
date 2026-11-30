"""Fetch the19 Kodak images not previously used in this project for confirmation."""
import concurrent.futures
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import urllib.parse
import urllib.request
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = 'https://r0k.us/graphics/kodak/'
INDICES = [i for i in range(1,25) if i not in (4,5,8,21,23)]


class Images(HTMLParser):
    def __init__(self): super().__init__(); self.sources=[]
    def handle_starttag(self, tag, attrs):
        if tag.lower() == 'img':
            src = dict(attrs).get('src')
            if src: self.sources.append(src)


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent':'DSP-CNN-Course-Evaluation/1.0'})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def main():
    folder = ROOT/'data/final_kodak'; folder.mkdir(parents=True, exist_ok=True)
    def download(index):
        page = f'{BASE}kodim{index:02d}.html'
        parser = Images(); parser.feed(fetch(page).decode('utf-8', errors='replace'))
        sources = [urllib.parse.urljoin(page, s) for s in parser.sources if f'kodim{index:02d}.png' in s]
        sources = [s for s in sources if urllib.parse.urlparse(s).netloc == 'r0k.us']
        if len(sources) != 1:
            raise ValueError(f'Cannot identify exact PNG from source page: {page}')
        path = folder/f'kodim{index:02d}.png'
        if not path.exists(): path.write_bytes(fetch(sources[0]))
        with Image.open(path) as image:
            if image.mode != 'RGB' or sorted(image.size) != [512,768]:
                raise ValueError(f'Unexpected dataset image {path}')
            dimensions = list(image.size)
        record = dict(image=path.name, page=page, source=sources[0], width_height=dimensions,
                      bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print('Downloaded', path.name, record['bytes'], flush=True)
        return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records = sorted(pool.map(download, INDICES), key=lambda r:r['image'])
    manifest = dict(source_index=BASE, protocol='19 previously unused project images, excluding04/05/08/21/23; '
                    'downloaded before final confirmation; not used in CourseCNN training or checkpoint selection',
                    cnn_training_overlap='Excluded from CourseCNN training; public DRUNet training overlap not independently audited',
                    images=records)
    (folder/'PROVENANCE.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Prepared', len(records), 'images', flush=True)


if __name__ == '__main__':
    main()
