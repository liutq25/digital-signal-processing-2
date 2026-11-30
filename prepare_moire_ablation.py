"""Select and verify disjoint native-resolution data for the training-domain experiment."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

from fetch_paired_moire import (ARCHIVE, ARCHIVE_SIZE, DATA as EARLIER, REV, ROOT, byte_range,
                                digest, fetch_member, pin, uhdm_directory)
from prepare_screen_pairs import LAYER_DATASET, SCREEN_BYTES, SCREEN_URL, SPEC, download


DATA = ROOT / "data/moire_training_ablation"
OUT = ROOT / "results/moire_training_ablation"
DESIGN = DATA / "design.json"
PLAN = json.loads(DESIGN.read_bytes())


def ranked(label, keys):
    def order(key):
        return sha256(f"{PLAN['rank_salt']}|{label}|{key}".encode()).digest()
    return sorted(keys, key=order)


def center_box(size):
    w,h = size
    width,height = min(1024,w),min(1024,h)
    x,y = (w-width)//2,(h-height)//2
    return x,y,x+width,y+height


def perceptual_hash(image):
    small = np.asarray(image.resize((32,32),Image.Resampling.LANCZOS),np.float32)
    band = cv2.dct(small)[:8,:8].ravel()[1:]
    bits = (band > np.median(band)).astype(np.uint8)
    return np.packbits(bits).tobytes().hex()


def identity(path):
    with Image.open(path) as im:
        gray = ImageOps.exif_transpose(im).convert("L")
    return dict(sha256=digest(path), full=perceptual_hash(gray), center=perceptual_hash(gray.crop(center_box(gray.size))))


def duplicate(fingerprint, seen):
    def distance(a,b):
        return (int(a,16)^int(b,16)).bit_count()
    for name, other in seen.items():
        if fingerprint["sha256"] == other["sha256"]:
            return name
        if distance(fingerprint["full"],other["full"]) <= 5 and distance(fingerprint["center"],other["center"]) <= 5:
            return name
    return None


def member(info, tail_length, total):
    return dict(member=info.filename,size=info.file_size,crc32=f"{info.CRC:08x}",method=info.compress_type,
                compressed=info.compress_size,offset=info.header_offset+total-tail_length)


def training_directory():
    tail = (EARLIER/"uhdm/zip-directory.bin").read_bytes()
    pairs = {}
    with ZipFile(BytesIO(tail)) as archive:
        for info in archive.infolist():
            match = re.fullmatch(r"train/train/(pair_\w+)/(\d+)_(gt|moire)\.jpg",info.filename)
            if match:
                group,idx,role = match.groups()
                pairs.setdefault(group+"/"+idx,{})[role] = member(info,len(tail),ARCHIVE_SIZE)
    if len(pairs)!=4500 or any(set(x)!={"gt","moire"} for x in pairs.values()):
        raise ValueError("Incomplete official UHDM training directory")
    return pairs


def load_uhdm(key, directory, split):
    folder = DATA/"originals"/("uhdm_test" if split=="test" else "uhdm_train")
    folder.mkdir(exist_ok=True,parents=True)
    return {role:fetch_member(folder/(key.replace("/","-")+"_"+role+".jpg"),entry)
            for role,entry in directory[key].items()}


def choose(groups, target, load, seen, excluded, split):
    chosen = {}
    remaining = {group:target for group in groups}
    while any(remaining.values()):
        batch = []
        for group, n in remaining.items():
            if len(groups[group]) < n:
                raise ValueError(f"Insufficient candidates for {group}")
            batch.extend((group,key) for key in groups[group][:n])
            del groups[group][:n]
        with ThreadPoolExecutor(max_workers=5) as pool:
            jobs = [(group,key,pool.submit(load,key)) for group,key in batch]
            for group,key,job in jobs:
                pair = job.result()
                reference = identity(ROOT/pair["gt"]["path"])
                conflict = duplicate(reference,seen)
                if conflict or pair["gt"]["dimensions"]!=pair["moire"]["dimensions"]:
                    excluded.append(dict(split=split,id=key,reason=conflict or "unequal dimensions"))
                    continue
                seen[split+"/"+key] = reference
                chosen[key] = dict(**pair,reference_identity=reference)
                remaining[group] -= 1
                if len(chosen)%10==0:
                    print(split, "verified", len(chosen), flush=True)
    return chosen


def uhdm():
    dest = DATA/"uhdm.json"
    if dest.exists():
        record=json.loads(dest.read_bytes())
        if record["design_sha256"]!=digest(DESIGN):
            raise ValueError("UHDM selection protocol changed")
        return record
    if REV!=PLAN["revision"]:
        raise ValueError("Unexpected archive revision")
    seen = {}
    former = json.loads((EARLIER/"uhdm/manifest.json").read_bytes())["pairs"]
    for key,pair in former.items():
        seen["previous/"+key]=identity(ROOT/pair["gt"]["path"])
    for k in ("0000","0001","0002"):
        seen["previous/"+k]=identity(ROOT/f"data/uhdm_screen_test/{k}_gt.jpg")
    excluded_ids = {s.split("/")[-1] for s in seen}
    check = json.loads((EARLIER/"uhdm/official_spotcheck.json").read_bytes())
    excluded_ids.update(Path(e["official_entry"]).name.split("_")[0] for e in check["compared"])
    test_files=uhdm_directory()
    train_files=training_directory()
    group_names=sorted({k.split("/")[0] for k in train_files})
    if len(group_names)!=28:
        raise ValueError("Acquisition folder count changed")
    queues={g:ranked("train/"+g,[k for k in train_files if k.startswith(g+"/")]) for g in group_names}
    test_queue={"test":ranked("uhdm_test",test_files.keys()-excluded_ids)}
    pin(DATA/"candidate_order.json",dict(design_sha256=digest(DESIGN),archive=ARCHIVE,
        train=queues,test=test_queue["test"],excluded_prior_test_ids=sorted(excluded_ids)))
    exclusions=[]
    splits={}
    for split,count in (("train",PLAN["uhdm_train_per_folder"]),("val",PLAN["uhdm_validation_per_folder"])):
        splits[split]=choose(queues,count,lambda key:load_uhdm(key,train_files,split),seen,exclusions,split)
    splits["test"]=choose(test_queue,PLAN["uhdm_test_count"],lambda key:load_uhdm(key,test_files,"test"),
                          seen,exclusions,"test")
    result=dict(design_sha256=digest(DESIGN),candidate_order_sha256=digest(DATA/"candidate_order.json"),
                archive=ARCHIVE,excluded=exclusions,splits=splits)
    pin(dest,result)
    print("UHDM complete",{k:len(v) for k,v in splits.items()},"excluded",len(exclusions),flush=True)
    return result


def layer(row):
    folder=DATA/"originals/layers"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{row:04}.jpg"
    asset=f"/cached-assets/{LAYER_DATASET}/--/{SPEC['layers_revision']}/--/default/train/{row}/image/image.jpg"
    if not path.exists():
        meta=json.loads(download("https://datasets-server.huggingface.co/rows",
            params=dict(dataset=LAYER_DATASET,config="default",split="train",offset=row,length=1)))["rows"]
        if len(meta)!=1 or meta[0]["row_idx"]!=row:
            raise ValueError("Layer row mismatch")
        url=meta[0]["row"]["image"]["src"]
        if urlsplit(url).hostname!="datasets-server.huggingface.co" or urlsplit(url).path!=asset:
            raise ValueError("Layer revision changed")
        payload=download(url)
        with Image.open(BytesIO(payload)) as im:
            if im.size!=(768,768) or im.format!="JPEG":
                raise ValueError("Unexpected generated pattern raster")
            im.verify()
        temp=path.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(path)
    return dict(row=row,path=path.relative_to(ROOT).as_posix(),sha256=digest(path),
                url="https://datasets-server.huggingface.co"+asset)


def ui_and_layers(train_keys):
    dest=DATA/"sources.json"
    previous=json.loads((EARLIER/"enrico_patterns/selection.json").read_bytes())
    former=json.loads((EARLIER/"enrico_patterns/sources.json").read_bytes())["records"]
    previous_layers={int(x["layer"]["row"]) for x in former.values()}|{0}
    order=ranked("layers",map(str,sorted(set(range(1000))-previous_layers)))
    count=len(train_keys)+PLAN["ui_test_count"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        layers=list(pool.map(layer,map(int,order[:count])))
    hashes=[r["sha256"] for r in layers]
    if len(set(hashes))!=len(hashes) or set(hashes)&{r["layer"]["sha256"] for r in former.values()}:
        raise ValueError("Reused layer image")
    n=512*1024
    tail=byte_range(SCREEN_BYTES-n,SCREEN_BYTES,SCREEN_URL,SCREEN_BYTES)
    with ZipFile(BytesIO(tail)) as archive:
        screen_files={Path(z.filename).stem:member(z,n,SCREEN_BYTES) for z in archive.infolist()
                      if re.fullmatch(r"screenshots/\d+\.jpg",z.filename)}
    avoid=set(previous["ids"])|set(previous["excluded_screenshot_ids"])
    screens=ranked("ui_test",screen_files.keys()-avoid)
    seen={"previous/"+k:identity(ROOT/r["screen"]["path"]) for k,r in former.items()}
    folder=DATA/"originals/enrico"
    folder.mkdir(exist_ok=True,parents=True)
    def fetch(key):
        rec=fetch_member(folder/f"{key}.jpg",screen_files[key],SCREEN_URL,SCREEN_BYTES)
        return dict(gt=rec,moire=rec)
    skipped=[]
    panel=choose({"ui":screens},PLAN["ui_test_count"],fetch,seen,skipped,"ui_test")
    result=dict(design_sha256=digest(DESIGN),uhdm_sha256=digest(DATA/"uhdm.json"),prior_ui_sha256=digest(EARLIER/"enrico_patterns/selection.json"),
                train_layers=dict(zip(train_keys,layers[:len(train_keys)])),
                ui={k:dict(screen=p["gt"],reference_identity=p["reference_identity"],layer=l)
                    for (k,p),l in zip(panel.items(),layers[len(train_keys):])},ui_excluded=skipped)
    pin(dest,result)
    return result


def sources():
    real=uhdm()
    path=DATA/"sources.json"
    if path.exists():
        other=json.loads(path.read_bytes())
        if (other["uhdm_sha256"]!=digest(DATA/"uhdm.json") or other["design_sha256"]!=digest(DESIGN)):
            raise ValueError("Combined source manifest changed")
    else:
        other=ui_and_layers(list(real["splits"]["train"]))
    return real["splits"],other


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    splits,extra=sources()
    print("Verified data selection:",{k:len(v) for k,v in splits.items()},"UI",len(extra["ui"]),flush=True)
