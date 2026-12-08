"""Reproduce the full Bricker-Real RGB Test split with the existing flicker estimator."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import sleep

from PIL import Image
import cv2
import numpy as np
import requests

from fetch_paired_moire import digest, pin, write_json
from real_sensor_artifacts import remove_rolling_shutter_banding

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/my_stripe_collection/real"
REPO = "ZZH-qwq/Bricker"
REV = "5f6b963a41a2c1f69bcf75d98e4389bb0e25faee"
PREFIX = "data/real/Test"
HF = "https://huggingface.co"


def request(url):
    for attempt in range(4):
        try:
            resp = requests.get(url, timeout=(10, 25))
            resp.raise_for_status()
            return resp
        except requests.RequestException:
            if attempt == 3:
                raise
            sleep(attempt+1)


def register():
    url = f"{HF}/api/datasets/{REPO}/tree/{REV}/{PREFIX}?recursive=true&limit=1000"
    cases = defaultdict(dict)
    while url:
        response = request(url)
        for item in response.json():
            scene, case, file = item["path"].split("/")[-3:]
            if item["type"] == "file" and file in ("rgb_I2.png", "rgb_gt.png"):
                key = "input" if file == "rgb_I2.png" else "reference"
                cases[(scene,case)][key] = dict(path=item["path"], bytes=item["size"], sha256=item["lfs"]["oid"],
                    url=f"{HF}/datasets/{REPO}/resolve/{REV}/{item['path']}")
        url = response.links.get("next", {}).get("url")
    assert len(cases) == 40 and all(len(v)==2 for v in cases.values())
    records = [dict(scene=scene, case=case, files=files) for (scene,case),files in sorted(cases.items())]
    pin(OUT/"sources.json", dict(repo=REPO, revision=REV, split="real/Test", exposure="rgb_I2.png", rows=records))
    return records


def fetch(file, dest):
    if dest.exists():
        payload = dest.read_bytes()
    else:
        payload = request(file["url"]+"?download=true").content
    if len(payload)!=file["bytes"] or sha256(payload).hexdigest()!=file["sha256"]:
        raise ValueError("Source verification failed: " + file["path"])
    with Image.open(BytesIO(payload)) as img:
        if img.format!="PNG" or img.mode!="RGB":
            raise ValueError(f"Unexpected file format: {dest}")
        rgb = np.asarray(img, dtype=np.uint8)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        pending = dest.with_suffix(".part")
        pending.write_bytes(payload)
        pending.replace(dest)
    return rgb


def psnr(samples, target):
    mse = np.mean((samples.astype(np.float32)-target)**2, dtype=np.float64)
    return float(10*np.log10(255**2/max(mse,1e-9)))


def alignment(before, reference):
    # Compare a center region after prefiltering fine appearance differences.
    def gray(im):
        y,x = ((s - 384)//2 for s in im.shape[:2])
        a = cv2.cvtColor(im[y:y+384,x:x+384], cv2.COLOR_RGB2GRAY)
        return cv2.GaussianBlur(a,(0,0),2)
    base = gray(before)
    target = gray(reference)[6:-6,6:-6]
    _, corr, _, (x,y) = cv2.minMaxLoc(cv2.matchTemplate(base,target,cv2.TM_CCOEFF_NORMED))
    return dict(dx=x-6, dy=y-6, correlation=corr, usable=bool(corr>=0.65 and max(abs(x-6),abs(y-6))<=2))


def process(row, out=OUT):
    folder = out/"cases"/row["case"]
    before, ref = [fetch(row["files"][role], folder/f"{role}.png") for role in ("input","reference")]
    assert before.shape==ref.shape
    after, info = remove_rolling_shutter_banding(before.astype(np.float32)/255, axis="auto")
    output = np.rint(255*np.clip(after,0,1)).astype(np.uint8)
    Image.fromarray(output).save(folder/"output.png")
    if not info["accepted"]:
        assert np.array_equal(before,output)
    scores = dict(input=psnr(before,ref), output=psnr(output,ref))
    return dict(case=row["case"], scene=row["scene"], psnr=scores, gain=scores["output"]-scores["input"],
                size=list(before.shape[:2][::-1]), alignment=alignment(before,ref), diagnostic=info,
                output_sha256=digest(folder/"output.png"))


if __name__=="__main__":
    output = OUT/"results.json"
    if output.exists():
        from paper_v3.experiments.stripe_gallery_render import verify_real
        verify_real("real")
        print("Verified existing 40 Bricker cases.")
        raise SystemExit(0)
    cv2.setNumThreads(1)
    records = register()
    rows = []
    # Download individual RGB pairs in a single process. No external models or services are launched.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(process,records), 1):
            rows.append(row)
            print(f'{i:02}/40 {row["case"]} {row["gain"]:+.2f} dB {row["diagnostic"]["reason"]}',flush=True)
    write_json(output, dict(sources_sha256=digest(OUT/"sources.json"),
               estimator_sha256=digest(ROOT/"real_sensor_artifacts.py"), rows=rows))
