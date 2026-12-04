"""Supply the Exp12 raw ESDNet comparator absent from the Exp14 chroma archive."""
import json
from pathlib import Path
from unittest.mock import patch

from paper_v3.experiments import exp16_periodic_ablation as pilot
from fetch_paired_moire import digest, pin, write_json


def main():
    raw_archive = pilot.audit.OUT / "audit.json"
    locked_archive = json.loads(pilot.projection.previous.PROTOCOL.read_bytes())["files"]
    raw_rel = raw_archive.relative_to(pilot.audit.ROOT).as_posix()
    pilot.require(digest(raw_archive) == locked_archive[raw_rel], "Exp12 raw comparator hash differs")
    amendment = pilot.OUT / "archive_amendment.json"
    if not amendment.exists():
        pilot.require(not list((pilot.OUT / "captures").rglob("*.json")), "Amendment must precede scored caches")
    pin(amendment, dict(protocol_sha256=digest(pilot.PROTOCOL), raw_archive_sha256=digest(raw_archive),
        adapter_sha256=digest(Path(__file__)), reason="Exp14 archived tone and chroma outputs. "
        "Look up the raw ESDNet score from the pinned Exp12 audit by dataset, identity and center label. "
        "First pilot attempt stopped before saving any scores. All intervention and scoring code is unchanged."))
    raw = {(r["dataset"], r["identity"]): next(v["scores"] for v in r["views"] if v["label"] == "center")
           for r in json.loads(raw_archive.read_bytes())["rows"]}
    score_original = pilot.score_capture

    def score_with_archives(cap, model, device, historical):
        source = raw[cap["dataset"], cap["identity"]]
        pilot.require(source["input"] == historical["input"], "Input comparator differs across archives")
        return score_original(cap, model, device, dict(historical, esd512=source["esd512"]))

    with patch.object(pilot, "score_capture", score_with_archives):
        pilot.run()
    result = pilot.OUT / "ablation.json"
    write_json(pilot.OUT / "provenance.json", dict(result_sha256=digest(result),
        protocol_sha256=digest(pilot.PROTOCOL), amendment_sha256=digest(amendment)))


if __name__ == "__main__":
    main()
