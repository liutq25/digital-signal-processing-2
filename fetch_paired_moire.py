"""Fetch a fixed public test sample without copying the 48 GB training archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import threading
import time
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import zlib

from PIL import Image
import requests


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/paired_moire"
PROTOCOL = DATA / "protocol.json"
REV = json.loads(PROTOCOL.read_bytes())["uhdm"]["revision"]
ARCHIVE = f"https://huggingface.co/datasets/leegwang/uhdm/resolve/{REV}/uhdm.zip"
ARCHIVE_SIZE = 48081935938
SESSION = threading.local()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def pin(path, data):
    if path.exists() and json.loads(path.read_bytes()) != data:
        raise ValueError(f"Pinned selection differs: {path}")
    if not path.exists():
        write_json(path, data)


def select(domain, ids):
    spec = json.loads(PROTOCOL.read_bytes())
    eligible = set(ids) - set(spec.get(domain, {}).get("excluded", []))
    ordered = sorted(eligible, key=lambda key: sha256(f"course-screen-v1|{domain}|{key}".encode()).digest())
    if len(ordered) < spec["target_per_domain"]:
        raise ValueError(f"Insufficient matched pairs in {domain}: {len(ordered)}")
    return ordered[:spec["target_per_domain"]]


def byte_range(start, stop, url=ARCHIVE, archive_size=ARCHIVE_SIZE):
    if not 0 <= start < stop <= archive_size:
        raise ValueError("Invalid archive range")
    if not hasattr(SESSION, "http"):
        SESSION.http = requests.Session()
    client = SESSION.http
    end = stop - 1
    expected = f"bytes {start}-{end}/{archive_size}"
    for attempt in range(7):
        client.trust_env = attempt % 2 == 1
        try:
            with client.get(url, params={"download": "true", "part": f"{start}-{end}", "try": attempt},
                            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                            timeout=(12, 45), stream=True) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Range rejected: HTTP {response.status_code} {response.headers.get('Content-Range')}")
                payload = response.content
                if len(payload) != stop - start:
                    raise OSError("Incomplete HTTP range")
                return payload
        except (requests.RequestException, OSError) as exc:
            if attempt == 6:
                raise RuntimeError(f"Could not retrieve bytes {start}-{end} ({type(exc).__name__})") from exc
            time.sleep(min(attempt + .3, 2))


def uhdm_directory():
    # ZIP offsets refer to the whole archive; ZipFile adjusts them when reading an isolated suffix.
    length = 2 * 1024 * 1024
    cache = DATA / "uhdm" / "zip-directory.bin"
    if cache.exists() and cache.stat().st_size == length:
        tail = cache.read_bytes()
    else:
        tail = byte_range(ARCHIVE_SIZE - length, ARCHIVE_SIZE)
    pairs = {}
    with ZipFile(BytesIO(tail)) as archive:
        for item in archive.infolist():
            match = re.fullmatch(r"test/test/(\d+)_(moire|gt)\.jpg", item.filename)
            if match:
                key, role = match.groups()
                pairs.setdefault(key, {})[role] = dict(member=item.filename, size=item.file_size,
                    crc32=f"{item.CRC:08x}", compressed=item.compress_size, method=item.compress_type,
                    offset=item.header_offset + ARCHIVE_SIZE - length)
    if len(pairs) != 500 or any(set(pair) != {"moire", "gt"} for pair in pairs.values()):
        raise ValueError("UHDM test archive is incomplete")
    old = json.loads((ROOT / "data/uhdm_screen_test/sources.json").read_bytes())
    for name, entry in old["files"].items():
        key, role = Path(name).stem.split("_")
        if pairs[key][role]["crc32"] != entry["archive_crc32"] or pairs[key][role]["size"] != entry["size"]:
            raise ValueError("UHDM directory differs from earlier verified files")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        cache.write_bytes(tail)
    return pairs


def fetch_member(path, info, url=ARCHIVE, archive_size=ARCHIVE_SIZE):
    if path.exists():
        payload = path.read_bytes()
    else:
        start = info["offset"]
        block = byte_range(start, min(archive_size, start + 4096 + info["compressed"]), url, archive_size)
        name_size, extra = struct.unpack_from("<HH", block, 26)
        header = 30 + name_size + extra
        if block[:4] != b"PK\x03\x04" or block[30:30+name_size].decode() != info["member"]:
            raise ValueError(f"Wrong local ZIP header for {path.name}")
        compressed = block[header:header+info["compressed"]]
        if len(compressed) != info["compressed"]:
            compressed = byte_range(start + header, start + header + info["compressed"], url, archive_size)
        if info["method"] == ZIP_DEFLATED:
            payload = zlib.decompress(compressed, -15)
        elif info["method"] == ZIP_STORED:
            payload = compressed
        else:
            raise ValueError("Unsupported ZIP compression")
    if len(payload) != info["size"] or f"{zlib.crc32(payload):08x}" != info["crc32"]:
        raise ValueError(f"Size/CRC mismatch for {path.name}")
    with Image.open(BytesIO(payload)) as im:
        size = list(im.size)
        im.verify()
    if not path.exists():
        temp = path.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(path)
    return dict(path=path.relative_to(ROOT).as_posix(), size=len(payload), dimensions=size,
                sha256=sha256(payload).hexdigest(), member=info["member"], crc32=info["crc32"])


def download_uhdm():
    pairs = uhdm_directory()
    keys = select("uhdm", pairs)
    folder = DATA / "uhdm"
    pin(folder / "selection.json", dict(dataset="uhdm", source=ARCHIVE, archive_bytes=ARCHIVE_SIZE, eligible=497,
        protocol_sha256=digest(PROTOCOL), ids=keys, members={key:pairs[key] for key in keys}))
    print(f"Pinned 30 of 497 unseen UHDM pairs. Fetching both files.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(fetch_member, folder/f"{key}_{role}.jpg", pairs[key][role]): (key,role)
                for key in keys for role in ("moire", "gt")}
        records = {key:{} for key in keys}
        errors = []
        for future in as_completed(jobs):
            key, role = jobs[future]
            try:
                records[key][role] = future.result()
                if len(records[key]) == 2:
                    print(f"Verified {key} ({sum(len(p)==2 for p in records.values())}/30)", flush=True)
            except Exception as exc:
                errors.append((key,role,str(exc)))
    if errors:
        raise RuntimeError(errors)
    for key, pair in records.items():
        if pair["moire"]["dimensions"] != pair["gt"]["dimensions"]:
            raise ValueError(f"Pair size mismatch: {key}")
    pin(folder/"manifest.json", dict(dataset="uhdm", selection_sha256=digest(folder/"selection.json"), pairs=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["uhdm"])
    parser.parse_args()
    download_uhdm()
