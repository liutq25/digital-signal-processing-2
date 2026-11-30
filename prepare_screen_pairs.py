"""Build a supplementary paired UI experiment from published screenshots and external moire layers."""
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageCms, ImageOps
import requests

from fetch_paired_moire import DATA, PROTOCOL, ROOT, byte_range, digest, fetch_member, pin, select


DOMAIN = "enrico_patterns"
FOLDER = DATA/DOMAIN
DESIGN = FOLDER/"design.json"
SPEC = json.loads(DESIGN.read_bytes())
SCREEN_URL = SPEC["screens_zip"]
SCREEN_BYTES = SPEC["screens_zip_bytes"]
LAYER_DATASET = "99eren99/synthetic-moire-patterns"


def download(url, *, params=None):
    for attempt in range(6):
        try:
            with requests.Session() as session:
                session.trust_env = attempt % 2 == 1
                response = session.get(url, params=params, timeout=(10, 30))
                response.raise_for_status()
                return response.content
        except requests.RequestException:
            if attempt == 5:
                raise RuntimeError(f"Failed to download public asset from {urlsplit(url).hostname}") from None
            time.sleep(.4*(attempt+1))


def choose_pairs():
    target = FOLDER/"selection.json"
    if target.is_file():
        result = json.loads(target.read_bytes())
        if result["protocol_sha256"] != digest(PROTOCOL) or result["design_sha256"] != digest(DESIGN):
            raise ValueError("Prespecified sampling or formation model changed")
        return result
    index_base = f"https://raw.githubusercontent.com/luileito/enrico/{SPEC['clean_revision']}/"
    topics_raw = download(index_base+"design_topics.csv")
    issues_raw = download(index_base+"issues.csv")
    topics = {r["screen_id"]:r["topic"] for r in csv.DictReader(StringIO(topics_raw.decode("utf-8-sig")))}
    excluded = {r["screen_id"] for r in csv.DictReader(StringIO(issues_raw.decode("utf-8-sig")))
                if r["source"] == "screenshot"}
    span = 512 * 1024
    tail = byte_range(SCREEN_BYTES-span, SCREEN_BYTES, SCREEN_URL, SCREEN_BYTES)
    members = {}
    with ZipFile(BytesIO(tail)) as archive:
        for item in archive.infolist():
            match = re.fullmatch(r"screenshots/(\d+)\.jpg", item.filename)
            if match:
                members[match[1]] = dict(member=item.filename, size=item.file_size,
                    offset=item.header_offset+SCREEN_BYTES-span, compressed=item.compress_size,
                    method=item.compress_type, crc32=f"{item.CRC:08x}")
    if len(members) != 1460 or len(topics) != 1460:
        raise ValueError("Enrico file or topic count differs from its published index")
    eligible = (members.keys() & topics.keys()) - excluded
    keys = select(DOMAIN, eligible)
    layers = select("synthetic_layers", map(str, range(1, 1000)))
    result = dict(dataset=DOMAIN, protocol_sha256=digest(PROTOCOL), design_sha256=digest(DESIGN),
        eligible=len(eligible), screenshot_archive=SCREEN_URL, archive_bytes=SCREEN_BYTES,
        topics_sha256=sha256(topics_raw).hexdigest(), issues_sha256=sha256(issues_raw).hexdigest(),
        excluded_screenshot_ids=sorted(excluded), layers_revision=SPEC["layers_revision"], ids=keys,
        members={k:dict(screen=members[k], topic=topics[k], layer_row=int(layer)) for k,layer in zip(keys,layers)})
    pin(target, result)
    return result


def layer_file(row):
    path = FOLDER/"layers"/f"{row:04}.jpg"
    asset_path = f"/cached-assets/{LAYER_DATASET}/--/{SPEC['layers_revision']}/--/default/train/{row}/image/image.jpg"
    if not path.is_file():
        rows = json.loads(download("https://datasets-server.huggingface.co/rows",
            params=dict(dataset=LAYER_DATASET, config="default", split="train", offset=row, length=1)))
        if len(rows["rows"]) != 1 or rows["rows"][0]["row_idx"] != row:
            raise ValueError(f"Unexpected pattern row {row}")
        resource = rows["rows"][0]["row"]["image"]["src"]
        parsed = urlsplit(resource)
        if parsed.hostname != "datasets-server.huggingface.co" or parsed.path != asset_path:
            raise ValueError(f"Dataset revision or asset differs: {row}")
        payload = download(resource)
        with Image.open(BytesIO(payload)) as image:
            if image.format != "JPEG" or image.size != (768, 768):
                raise ValueError(f"Unexpected pattern representation: {row}")
            image.verify()
        temp = path.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(path)
    return path, dict(row=row, url="https://datasets-server.huggingface.co"+asset_path,
                      path=path.relative_to(ROOT).as_posix(), sha256=digest(path))


def clean_screen(path):
    with Image.open(path) as image:
        oriented = ImageOps.exif_transpose(image)
        if "icc_profile" in image.info:
            src = ImageCms.ImageCmsProfile(BytesIO(image.info["icc_profile"]))
            oriented = ImageCms.profileToProfile(oriented, src, ImageCms.createProfile("sRGB"),
                outputMode="RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        return np.array(oriented.convert("RGB"))


def contaminate(rgb, layer):
    h, w = rgb.shape[:2]
    with Image.open(layer) as pattern:
        lw, lh = pattern.size
        zoom = max(w/lw, h/lh)
        size = (max(w,round(zoom*lw)), max(h,round(zoom*lh)))
        large = pattern.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        x, y = (size[0]-w)//2, (size[1]-h)//2
        field = np.array(large.crop((x,y,x+w,y+h)), np.float64)
    field -= field.mean(axis=(0, 1))
    rms = float(np.sqrt(np.mean(field**2)))
    if rms == 0:
        raise ValueError("Constant layer cannot represent screen interference")
    encoded = rgb.astype(np.float64)/255
    linear = np.where(encoded <= .04045, encoded/12.92, ((encoded+.055)/1.055)**2.4)
    raw = linear * (1 + .15*np.clip(field/rms, -3, 3))
    clipped = np.clip(raw, 0, 1)
    srgb = np.where(clipped <= .0031308, 12.92*clipped, 1.055*clipped**(1/2.4)-.055)
    return np.rint(255*srgb).astype(np.uint8), dict(layer_rms_8bit=rms, clipped_channel_fraction=float((raw>1).mean()))


def save_array(path, array):
    if path.exists():
        with Image.open(path) as cached:
            if not np.array_equal(cached, array):
                raise ValueError(f"Previously generated pixels differ: {path.name}")
    else:
        temp = path.with_suffix(".part")
        Image.fromarray(array).save(temp, format="PNG")
        temp.replace(path)
    return dict(path=path.relative_to(ROOT).as_posix(), size=path.stat().st_size, sha256=digest(path),
                dimensions=[array.shape[1], array.shape[0]])


def prepare(key, member):
    screen = FOLDER/"screenshots"/f"{key}.jpg"
    source = fetch_member(screen, member["screen"], SCREEN_URL, SCREEN_BYTES)
    layer, layer_info = layer_file(member["layer_row"])
    gt = clean_screen(screen)
    frame, stats = contaminate(gt, layer)
    pair = dict(moire=save_array(FOLDER/f"{key}_moire.png", frame), gt=save_array(FOLDER/f"{key}_gt.png", gt))
    return key, pair, dict(screen=source, layer=layer_info, topic=member["topic"], **stats)


def main():
    for subfolder in ("layers", "screenshots"):
        (FOLDER/subfolder).mkdir(parents=True, exist_ok=True)
    selection = choose_pairs()
    info, records = {}, {}
    print(f"Selected 30 of {selection['eligible']} eligible screens and 30 different layer rows.", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(prepare, k, selection["members"][k]) for k in selection["ids"]]
        for i, task in enumerate(tasks, 1):
            key, pair, provenance = task.result()
            info[key] = provenance
            records[key] = pair
            print(f"Verified controlled pair {i}/30 ({key})", flush=True)
    for role in ("screen", "layer"):
        if len({p[role]["sha256"] for p in info.values()}) != len(records):
            raise ValueError(f"Repeated {role} across sampled pairs")
    pin(FOLDER/"sources.json", dict(design_sha256=digest(DESIGN), generation_code_sha256=digest(Path(__file__)),
                                     records=info))
    pin(FOLDER/"manifest.json", dict(dataset=DOMAIN, selection_sha256=digest(FOLDER/"selection.json"),
                                     sources_sha256=digest(FOLDER/"sources.json"), pairs=records))


if __name__ == "__main__":
    main()
