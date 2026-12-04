"""Retrieve one paired frame per chosen test video for both named VDMoiré device setups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import re
from zipfile import ZipFile

from fetch_paired_moire import byte_range, digest, fetch_member, pin
from paper_v3.experiments.exp10_dcid_data import OUT, ROOT


DATA = ROOT / "data/exp10_vdmoire"
SELECTION = OUT / "vdmoire_selection.json"
FILES = OUT / "vdmoire_files.json"
SHARE = "https://www.dropbox.com/scl/fo/lutlvgqz63lsmfpvfxcht/"
ARCHIVES = {
    "iphone": ("ALxX74L52zakDixRipTKwbc", 9084966405, "iPhone XR", "MacBook Pro"),
    "tcl": ("AOXVYUQBUMtjAGQfxKuK8v4", 9312707691, "TCL 20 Pro", "Huipu v270"),
}
FRAME = "00030"


class ArchiveTail(BytesIO):
    """Expose the original absolute ZIP64 offsets while retaining only the directory bytes."""
    def __init__(self, tail, origin):
        super().__init__(tail)
        self.origin = origin

    def tell(self):
        return self.origin + super().tell()

    def seek(self, offset, whence=0):
        return self.origin + super().seek(offset - self.origin if whence == 0 else offset, whence)


def url(group):
    return f"{SHARE}{ARCHIVES[group][0]}/{group}.zip?rlkey=f07euristce2yadjj67l3ixvi&dl=1"


def directory(group):
    size = ARCHIVES[group][1]
    start = size - 6*1024*1024
    cache = DATA / f"{group}_zip_tail.bin"
    if not cache.exists():
        tail = byte_range(start, size, url(group), size)
        cache.parent.mkdir(parents=True, exist_ok=True)
        staging = cache.with_suffix(".part")
        staging.write_bytes(tail)
        staging.replace(cache)
    if cache.stat().st_size != size-start:
        raise ValueError(f"Truncated ZIP directory for {group}")
    pairs = {}
    tests = set()
    with ZipFile(ArchiveTail(cache.read_bytes(), start)) as archive:
        for item in archive.infolist():
            match = re.fullmatch(rf"{group}/test/([^/]+)/(v\d+)_(\d{{5}})\.jpg", item.filename)
            if not match:
                continue
            role, sequence, frame = match.groups()
            tests.add(sequence)
            if frame == FRAME:
                pairs.setdefault(sequence, {})[role] = dict(member=item.filename, size=item.file_size,
                    compressed=item.compress_size, crc32=f"{item.CRC:08x}", method=item.compress_type,
                    offset=item.header_offset)
    if set(pairs) != tests or not tests:
        raise ValueError(f"Missing fixed frame for a {group} test sequence")
    roles = {role for p in pairs.values() for role in p}
    if roles != {"source", "target"} or any(set(pair) != roles for pair in pairs.values()):
        raise ValueError(f"Unexpected {group} paired frame roles: {sorted(roles)}")
    return pairs, digest(cache)


def select():
    tables, archives = {}, {}
    for group, (_, size, camera, display) in ARCHIVES.items():
        tables[group], checksum = directory(group)
        archives[group] = dict(url=url(group), bytes=size, directory_tail_sha256=checksum, camera=camera, display=display)
    if tables["iphone"].keys() != tables["tcl"].keys() or len(tables["iphone"]) < 25:
        raise ValueError("The named setups must share the same test sequence IDs and permit a reserve")
    sequences = sorted(tables["iphone"], key=lambda k: sha256(f"exp10/vdmoire/v2/{k}".encode()).digest())
    selected = sequences[:24]
    pin(SELECTION, dict(source="https://daipengwa.github.io/VDmoire_ProjectPage/", edition="Data_v2", frame=FRAME,
                        archives=archives, eligible=len(sequences), sequences=selected, reserved=sorted(sequences[24:]),
                        members={g: {s: table[s] for s in selected} for g, table in tables.items()}))
    print(f"Pinned {len(selected)} shared sequences out of {len(sequences)}, one paired frame on both devices", flush=True)


def fetch():
    spec = json.loads(SELECTION.read_bytes())
    for group in ARCHIVES:
        (DATA / group).mkdir(parents=True, exist_ok=True)

    def one(job):
        group, sequence, members = job
        info = {}
        for role, member in members.items():
            path = DATA / group / f"{sequence}_{FRAME}_{role}.jpg"
            info[role] = fetch_member(path, member, url(group), ARCHIVES[group][1])
        if info["target"]["dimensions"] != info["source"]["dimensions"]:
            raise ValueError(f"Geometry differs in {group}/{sequence}")
        return dict(group=group, sequence=sequence, files=info)

    jobs = [(group, s, spec["members"][group][s]) for s in spec["sequences"] for group in ARCHIVES]
    records = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(one, jobs):
            records.append(row)
            if len(records) % 12 == 0:
                print(f"Verified {len(records)}/{len(jobs)} paired frames", flush=True)
    pin(FILES, dict(selection_sha256=digest(SELECTION), records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "fetch"))
    args = parser.parse_args()
    if args.action == "select":
        select()
    else:
        fetch()
