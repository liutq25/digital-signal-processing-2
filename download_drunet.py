"""Download the authors' released weights; never load arbitrary pickle objects."""
from pathlib import Path
import urllib.request
import hashlib

URL = 'https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth'
EXPECTED_SHA256 = '479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4'


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


if __name__ == '__main__':
    path = Path(__file__).resolve().parent / 'results/checkpoints/drunet_color.pth'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix('.pth.part')
        try:
            with urllib.request.urlopen(URL, timeout=60) as resp, temporary.open('wb') as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            digest = sha256_file(temporary)
            if digest != EXPECTED_SHA256:
                raise ValueError(f'SHA256 mismatch: expected {EXPECTED_SHA256}, got {digest}')
            temporary.replace(path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    digest = sha256_file(path)
    if digest != EXPECTED_SHA256:
        raise ValueError(f'Existing checkpoint SHA256 mismatch: expected {EXPECTED_SHA256}, got {digest}')
    print(path)
    print('SHA256:', digest)
