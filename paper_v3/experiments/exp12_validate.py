"""Independently validate the complete context audit, including resumed caches."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_v3/results/exp12"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_finite(value, location="root"):
    if isinstance(value, dict):
        for key, item in value.items():
            check_finite(item, location + "/" + key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            check_finite(item, location + f"/{index}")
    elif isinstance(value, float):
        require(math.isfinite(value), f"Nonfinite result: {location}")


def main():
    protocol = json.loads((OUT / "protocol.json").read_bytes())
    boundary = json.loads((OUT / "official_padding_protocol.json").read_bytes())
    report = json.loads((OUT / "audit.json").read_bytes())
    official = json.loads((OUT / "official_padding.json").read_bytes())
    phash = digest(OUT / "protocol.json")
    require(report["protocol_sha256"] == phash, "Audit protocol mismatch")
    require(official["protocol_sha256"] == digest(OUT / "official_padding_protocol.json"),
            "Author-padding protocol mismatch")
    require(official["context_result_sha256"] == digest(OUT / "audit.json"),
            "Author replay used different base results")
    checked = set()
    for spec in (protocol, boundary):
        for relative, expected in spec["files"].items():
            require(digest(ROOT / relative) == expected, f"Frozen dependency changed: {relative}")
            checked.add(relative)
    caps = {(r["dataset"], r["identity"]): r for r in protocol["captures"]}
    rows = {(r["dataset"], r["identity"]): r for r in report["rows"]}
    require(len(caps) == len(protocol["captures"]) == 206, "Protocol identities duplicated or missing")
    require(len(rows) == len(report["rows"]) == 206 and rows.keys() == caps.keys(),
            "Result identities differ from protocol")
    common = {"input", "cnn256", "cnn512_fixed", "cnn512", "tone256", "tone512",
              "esd256", "esd512", "esd_tone256", "esd_tone512"}
    maximum = 0.0
    replay_count = boxes = 0
    files = set()
    cache_hashes = {}
    for key, cap in caps.items():
        row = rows[key]
        for field in ("group", "family", "split"):
            require(cap[field] == row[field], f"Capture metadata changed: {key}/{field}")
        for entry in cap["files"].values():
            require(digest(ROOT / entry["path"]) == entry["sha256"],
                    f"Source pixels changed: {entry['path']}")
            files.add(entry["path"])
        cache_path = OUT / "captures" / key[0] / (key[1].replace("/", "_") + ".json")
        cache = json.loads(cache_path.read_bytes())
        require(cache["protocol_sha256"] == phash and cache["record"] == row,
                f"Resumed cache differs from result: {key}")
        cache_hashes[cache_path.relative_to(ROOT).as_posix()] = digest(cache_path)
        views = {v["label"]: v for v in row["views"]}
        require(len(views) == len(row["views"]) == 2 and views.keys() == cap["boxes"].keys(),
                f"Score boxes differ: {key}")
        methods = common | ({"esd_full", "esd_tone_full"} if key[0] == "vdmoire" else set())
        for label, view in views.items():
            boxes += 1
            require(view["scores"].keys() == methods, f"Missing method: {key}/{label}")
            for old, archived in cap["replay_psnr"][label].items():
                method = {"input": "input", "cnn": "cnn256", "esd": "esd256"}[old]
                error = abs(view["scores"][method]["psnr"] - archived)
                require(error <= 0.001, f"Archived score did not reproduce: {key}/{label}/{method}")
                maximum = max(maximum, error)
                replay_count += 1
    official_rows = {(r["dataset"], r["identity"]): r for r in official["rows"]}
    expected = {key for key in caps if key[0] == "vdmoire"}
    require(len(official_rows) == len(official["rows"]) == 86 and official_rows.keys() == expected,
            "Author-padding replay incomplete")
    for key, row in official_rows.items():
        before = rows[key]
        require({k: v for k, v in row.items() if k != "views"}
                == {k: v for k, v in before.items() if k != "views"}, "Replay metadata changed")
        require(len(row["views"]) == len(before["views"]), "Replay views missing")
        for view, old in zip(row["views"], before["views"], strict=True):
            require({k: v for k, v in view.items() if k != "scores"}
                    == {k: v for k, v in old.items() if k != "scores"}, "Replay coordinates changed")
            require(view["scores"].keys() == old["scores"].keys() | {"esd_official", "esd_tone_official"},
                    "Replay methods differ")
            require(all(view["scores"][m] == score for m, score in old["scores"].items()),
                    "Replay changed earlier scores")
    check_finite(report)
    check_finite(official)
    result = dict(status="passed", diagnostic_reuse=True, independent_confirmation=False,
                  dependencies_checked=len(checked), source_files_checked=len(files),
                  captures=len(rows), score_boxes=boxes, official_full_frames=len(official_rows),
                  captures_by_dataset=dict(Counter(key[0] for key in rows)),
                  archived_scores_checked=replay_count, max_archived_psnr_error_db=maximum,
                  tolerance_db=0.001, audit_sha256=digest(OUT / "audit.json"),
                  official_sha256=digest(OUT / "official_padding.json"),
                  cache_sha256=cache_hashes, validator_sha256=digest(Path(__file__)))
    (OUT / "integrity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "cache_sha256"}, indent=2))


if __name__ == "__main__":
    main()
