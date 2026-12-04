"""Reproduce and verify the matched pilot using its original frozen scoring function."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from paper_v3.experiments import exp16_periodic_ablation as study
from fetch_paired_moire import digest, pin, write_json


def central_scores(path):
    return {(r["dataset"], r["identity"]): next(v["scores"] for v in r["views"] if v["label"] == "center")
            for r in json.loads(path.read_bytes())["rows"]}


def main():
    study.projection.verify()
    spec = json.loads(study.PROTOCOL.read_bytes())
    for name, expected in spec["files"].items():
        study.require(digest(study.audit.ROOT / name) == expected, "Changed dependency: " + name)
    raw_archive = study.audit.OUT / "audit.json"
    amendment = study.OUT / "archive_amendment.json"
    amendment_data = json.loads(amendment.read_bytes())
    protocol_hash = digest(study.PROTOCOL)
    study.require(amendment_data["protocol_sha256"] == protocol_hash and
                  amendment_data["raw_archive_sha256"] == digest(raw_archive), "Replay source changed")
    report_spec = study.OUT / "report_amendment.json"
    pin(report_spec, dict(archive_amendment_sha256=digest(amendment), protocol_sha256=protocol_hash,
        report_sha256=digest(Path(__file__)), reason="All 40 scores were saved. The earlier aggregate "
        "validator required string keys in the accepted-component histogram. Store those count labels "
        "as strings and recheck all source hashes, controls, per-domain means, and finite values."))
    raw_scores = central_scores(raw_archive)
    chroma_scores = central_scores(study.HISTORICAL)
    study.torch.set_num_threads(2)
    study.audit.cv2.setNumThreads(1)
    study.torch.backends.cudnn.deterministic = True
    study.torch.backends.cudnn.benchmark = False
    device = "cuda" if study.torch.cuda.is_available() else "cpu"
    model = None
    rows = []
    for cap in spec["captures"]:
        key = (cap["dataset"], cap["identity"])
        for file in cap["files"].values():
            study.require(digest(study.audit.ROOT / file["path"]) == file["sha256"], "Changed source image")
        archived = dict(chroma_scores[key], esd512=raw_scores[key]["esd512"])
        study.require(raw_scores[key]["input"] == archived["input"], "Archives disagree on input")
        cache = study.OUT / "captures" / key[0] / (key[1].replace("/", "_") + ".json")
        if not cache.exists():
            if model is None:
                model = study.audit.dcid.load_esdnet(device)
            row = study.score_capture(cap, model, device, archived)
            study.check_finite(row)
            write_json(cache, dict(protocol_sha256=protocol_hash, record=row))
        saved = json.loads(cache.read_bytes())
        row = saved["record"]
        study.require(saved["protocol_sha256"] == protocol_hash and all(row[k] == cap[k] for k in
                      ("dataset", "identity", "family", "group")), "Cache identity or protocol differs")
        study.require(len(row["views"]) == 1 and row["views"][0]["label"] == "center", "Score box differs")
        scores = row["views"][0]["scores"]
        study.require(set(scores) == set(study.METHODS), "Incomplete methods")
        for current, old in (("input", "input"), ("raw", "esd512"), ("candidate", "esd_chroma")):
            for metric in study.audit.METRICS:
                observed, historical = scores[current][metric], archived[old][metric]
                study.require((observed is None and historical is None) or
                              (observed is not None and historical is not None and abs(observed-historical) <= 1e-6),
                              "Saved control disagrees with archive")
        if not row["context_changed"]:
            study.require(all(scores[a] == scores[b] for a, b in study.PAIRS), "Bypass altered score")
        rows.append(row)
    study.require(len({(r["dataset"], r["identity"]) for r in rows}) == len(rows) == 40, "Incomplete sample")
    summary = {}
    for domain in ("dcid", "vdmoire"):
        chosen = [r for r in rows if r["dataset"] == domain]
        stats = {m: study.audit.pooled(chosen, m, study.METHODS, study.PAIRS) for m in study.audit.METRICS}
        deltas = {r["identity"]: r["views"][0]["scores"]["filtered_candidate"]["psnr"]
                  - r["views"][0]["scores"]["candidate"]["psnr"] for r in chosen}
        groups = {r["group"] for r in chosen}
        group_deltas = {}
        for group in sorted(groups):
            records = [r for r in chosen if r["group"] == group]
            study.require(len(records) == len({r["family"] for r in records}), "Repeated within-group family")
            group_deltas[group] = fmean(deltas[r["identity"]] for r in records)
        primary = stats["psnr"]["differences"]["filtered_candidate_vs_candidate"]
        study.require(abs(fmean(group_deltas.values())-primary["mean"]) < 1e-10, "Primary mean differs")
        summary[domain] = dict(statistics=stats, captures=len(chosen), families=len({r["family"] for r in chosen}),
            group_counts=dict(Counter(r["group"] for r in chosen)), changed_contexts=sum(r["context_changed"] for r in chosen),
            component_counts=dict(Counter(str(r["kept_components"]) for r in chosen)), group_deltas=group_deltas,
            deltas=deltas, gains_gt_020=sum(v > 0.20 for v in deltas.values()), losses_gt_020=sum(v < -0.20 for v in deltas.values()))
    result = dict(protocol_sha256=protocol_hash, report_amendment_sha256=digest(report_spec),
                  rows=rows, summary=summary, historical_replay_values=sum(r["replay_values"] for r in rows),
                  max_historical_replay_error=max(r["replay_error"] for r in rows))
    study.check_finite(result)
    write_json(study.OUT / "ablation.json", result)
    write_json(study.OUT / "provenance.json", dict(protocol_sha256=protocol_hash, result_sha256=digest(study.OUT / "ablation.json"),
               report_amendment_sha256=digest(report_spec), archive_amendment_sha256=digest(amendment),
               source_files_checked=2*len(rows), caches_and_controls_checked=len(rows)))
    for domain, s in summary.items():
        print(domain, s["changed_contexts"], s["statistics"]["psnr"]["differences"])


if __name__ == "__main__":
    main()
