"""Check the final estimator against earlier failures, the author baseline, and real captures."""
from pathlib import Path

from paper_v3.experiments import exp9_data as data
from paper_v3.experiments.exp5_real import load_esdnet, real_cases
from paper_v3.experiments.exp9_confirmation import old, estimate_structured_rank2
import numpy as np
import torch


def course(net, frame):
    return old.exp.infer(net, old.exp.tensor_features(old.exp.input_array(frame)))


def failures(net):
    src8 = old.load_json(old.OUT / "protocol.json")["sources"]
    src7 = old.load_json(old.previous.OUT / "protocol.json")["sources"]
    runs = []
    for i,r in enumerate(src8):
        if r["domain"] != "toolbox":
            continue
        path = Path("D:/MATLAB/toolbox") / r["path"]
        if old.digest(path) != r["sha256"]:
            raise ValueError(f"Changed replay file: {path}")
        if path.name == "stapleRemover.jpg":
            runs.append((path, old.SEED+(i^1), ("embedded_texture", "mixed")))
        if path.name in ("hotcoffee.tif", "hallway.jpg", "foggyroad.jpg", "carpet.jpg"):
            runs.append((path, old.SEED+i, ("CF", "CV")))
    for i,r in enumerate(src7):
        if "21399619_" in r["path"]:
            path = Path("D:/hymenoptera_data") / r["path"]
            if old.digest(path) != r["sha256"]:
                raise ValueError(f"Changed replay file: {path}")
            runs.append((path, old.previous.SEED+i, ("embedded_texture", "mixed", "local")))
    rows = []
    for path, draw, groups in runs:
        for g,target,obs,mask in old.rank.cases(old.exp.center_crop_256(path, 256), draw):
            if g not in groups:
                continue
            out, peaks, info = estimate_structured_rank2(obs, compare=True)
            inputs = {"cnn": obs, "previous": info["previous_output"], "structured": out}
            scores = {k: old.score(course(net, v), target, mask) for k,v in inputs.items()}
            rows.append({"scene": path.name, "group": g, "applied": len(peaks), "scores": scores})
    return rows


def arpenos(net):
    original = old.load_json(old.OUT / "arpenos.json")
    rows = {g: [] for g in original["groups"]}
    sources = old.load_json(old.OUT / "arpenos_protocol.json")["sources"]
    roots = {"bees": Path("D:/hymenoptera_data"), "toolbox": Path("D:/MATLAB/toolbox")}
    for i, src in enumerate(sources):
        path = roots[src["domain"]] / src["path"]
        if old.digest(path) != src["sha256"]:
            raise ValueError(f"Changed ARPENOS replay file: {path}")
        for g,target,obs,mask,_ in old.study_cases(old.exp.center_crop_256(path, 256), i):
            if g not in rows:
                continue
            ref = original["groups"][g]["rows"][i]
            if (src["path"], src["domain"]) != (ref["scene"], ref["domain"]):
                raise ValueError("Unpaired ARPENOS reference")
            filtered, _, _ = estimate_structured_rank2(obs)
            scores = {**ref["scores"], "structured": old.score(course(net, filtered), target, mask)}
            rows[g].append({"scene": src["path"], "domain": src["domain"], "scores": scores})
    return {"exp8_source_sha256": old.digest(old.OUT / "arpenos.json"),
            "groups": {g: {"full_vs_arpenos": old.paired(v, "structured", "arpenos"), "rows": v} for g,v in rows.items()}}


@torch.inference_mode()
def real(net):
    base = old.load_json(old.previous.OUT / "real_replay.json")
    refs = {(r["scene"], r["crop"]): r["scores"] for r in base["rows"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_esdnet(device)
    rows = []
    for case in real_cases("confirmation"):
        filtered, kept, _ = estimate_structured_rank2(case.observed, device=device)
        ref = refs[case.scene, case.group]
        scores = {k: ref[k] for k in ("cnn", "esd1", "input")}
        scores.update(structured=ref["cnn"], structured_esd=ref["esd1"])
        if kept:
            prediction = course(net, filtered)
            tensor = torch.from_numpy(filtered).permute(2, 0, 1)[None].to(device)
            esd = model(tensor)[0][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            scores.update(structured=old.score(prediction, case.clean, None)["full"],
                          structured_esd=old.score(esd, case.clean, None)["full"])
        rows.append({"scene": case.scene, "crop": case.group, "applied": len(kept), "scores": scores})
    scenes = sorted({r["scene"] for r in rows})
    if len(scenes) != 21 or not all(sum(r["scene"] == s for r in rows) == 2 for s in scenes):
        raise ValueError("UHDM pairing differs")
    values = {k: [np.mean([r["scores"][k] for r in rows if r["scene"] == s]) for s in scenes]
              for k in rows[0]["scores"]}
    return {"captures": len(scenes), "rows": rows, "summary": {
        k: {"mean": float(np.mean(v)), **{"vs_"+ref: old.exp.paired_bootstrap_ci(v, values[ref])
                                        for ref in ("cnn", "esd1")}} for k,v in values.items()}}


if __name__ == "__main__":
    net = old.load_cnn()
    comparisons = {"protocol_sha256": old.digest(data.OUT / "protocol.json"), "failure_replay": failures(net),
                   "older_real_captures": real(net), "older_arpenos_subset": arpenos(net)}
    old.write_json(data.OUT / "replay.json", comparisons)
    print({k: round(r["mean"], 3) for k,r in comparisons["older_real_captures"]["summary"].items()})
