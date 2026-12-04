"""Documented ZIP64 directory compatibility amendment, before new image scoring."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from zipfile import ZipFile

from paper_v3.experiments import exp15_new_scenes as study
from paper_v3.experiments.exp10_vdmoire_data import ArchiveTail
from fetch_paired_moire import digest, pin


AMENDMENT = study.OUT / "archive_compatibility.json"
TAIL = study.uhdm.DATA / "uhdm/zip-directory.bin"


def directory():
    # Python 3.11.15 validates ZIP64 absolute offsets; an isolated BytesIO tail
    # cannot satisfy that invariant. Reuse the established VDMoire absolute-tail reader.
    tail = TAIL.read_bytes()
    if len(tail) != 2*1024*1024:
        raise ValueError("Unexpected UHDM central-directory tail length")
    pairs = {}
    with ZipFile(ArchiveTail(tail, study.uhdm.ARCHIVE_SIZE-len(tail))) as archive:
        for item in archive.infolist():
            match = re.fullmatch(r"test/test/(\d+)_(moire|gt)\.jpg", item.filename)
            if match:
                key, role = match.groups()
                pairs.setdefault(key, {})[role] = dict(member=item.filename, size=item.file_size,
                    crc32=f"{item.CRC:08x}", compressed=item.compress_size, method=item.compress_type,
                    offset=item.header_offset)
    if len(pairs) != 500 or any(set(p) != {"moire", "gt"} for p in pairs.values()):
        raise ValueError("Unexpected UHDM directory contents")
    previous = json.loads((study.uhdm.DATA / "uhdm/selection.json").read_bytes())
    for key, records in previous["members"].items():
        if pairs[key] != records:
            raise ValueError("Recovered member offsets differ from the 30 earlier downloads")
    original = json.loads((study.ROOT / "data/uhdm_screen_test/sources.json").read_bytes())
    for name, record in original["files"].items():
        key, role = Path(name).stem.split("_")
        if pairs[key][role]["crc32"] != record["archive_crc32"] or pairs[key][role]["size"] != record["size"]:
            raise ValueError("Recovered directory differs from the three original source pairs")
    return pairs


def verify():
    locked = json.loads(AMENDMENT.read_bytes())
    study.check_files(locked)
    return directory()


def freeze():
    if AMENDMENT.exists():
        verify()
        return
    if study.SELECTION.exists() or study.SOURCES.exists() or (study.OUT / "confirmation.json").exists():
        raise ValueError("Directory correction must precede sample acquisition and scoring")
    directory()
    paths = (Path(__file__).resolve(), study.DESIGN, TAIL,
             study.ROOT / "paper_v3/experiments/exp10_vdmoire_data.py",
             study.uhdm.DATA / "uhdm/selection.json", study.ROOT / "data/uhdm_screen_test/sources.json")
    pin(AMENDMENT, dict(created_utc=datetime.now(timezone.utc).isoformat(),
        files={p.relative_to(study.ROOT).as_posix(): digest(p) for p in paths},
        reason="Python 3.11.15 rejects absolute ZIP64 EOCD offsets in a tail-only BytesIO. "
               "The cached directory itself is unchanged. Read it using the existing ArchiveTail wrapper "
               "which exposes original absolute archive offsets.",
        scope="Reader compatibility only. All 500 test entries parsed; complete member metadata for "
              "30 prior pairs and CRC/size for three original pairs verified. Candidate, sample ranking, "
              "geometry, exclusions, metrics and decision thresholds unchanged. No new sample scored.",
        runtime="For selection only, replace the imported UHDM directory function in memory. "
                "The report independently uses this reader and checks this amendment. No frozen source modified."))
    print("Recorded ZIP64 reader amendment; all 33 prior pairs match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "select"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        verify()
        study.uhdm.uhdm_directory = directory
        study.select()
