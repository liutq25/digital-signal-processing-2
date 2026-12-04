"""Revisit the exposed Exp7 failure and audit the revised pipeline on the existing UHDM crops."""
from pathlib import Path

from paper_v3.experiments import exp7_component_confirmation as exp7
from paper_v3.experiments import exp8_cycle_confirmation as study
from paper_v3.experiments.exp5_real import load_esdnet, real_cases
from paper_v3.src.cycle_validation import estimate_validated_components
import numpy as np
import torch


def failure(model):
    name = "train/bees/21399619_3e61e5bb6f.jpg"
    rows = exp7.load_json(exp7.OUT / "protocol.json")["sources"]
    i = next(i for i, r in enumerate(rows) if r["path"] == name)
    path = Path("D:/hymenoptera_data") / name
    if exp7.digest(path) != rows[i]["sha256"]:
        raise ValueError("The exposed source differs")
    clean = exp7.exp.center_crop_256(path, 256)
    result = {}
    for g, target, obs, mask in exp7.rank.cases(clean, exp7.SEED+i):
        if g in ("embedded_texture", "local", "mixed"):
            out, kept, info = estimate_validated_components(obs, compare=True)
            cells = {}
            for label, frame in (("cnn", obs), ("exp7", info["exp7_output"]), ("cycles", out)):
                restored = exp7.exp.infer(model, exp7.exp.tensor_features(exp7.exp.input_array(frame)))
                cells[label] = exp7.score(restored, target, mask)
            result[g] = {"scores": cells, "retained": len(kept), "cross_cycle_scores": info["cross_cycle_scores"]}
    return {"scene": name, "groups": result}


@torch.inference_mode()
def real(model):
    old = exp7.load_json(exp7.OUT / "real_replay.json")
    refs = {(r["scene"], r["crop"]): r["scores"] for r in old["rows"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    esd = load_esdnet(device)
    rows = []
    for case in real_cases("confirmation"):
        out, kept, info = estimate_validated_components(case.observed, compare=True, device=device)
        score = refs[case.scene, case.group].copy()
        previous = info["exp7_output"]
        changed = not np.array_equal(previous, out)
        if changed:
            cnn_out = exp7.exp.infer(model, exp7.exp.tensor_features(exp7.exp.input_array(out)))
            x = torch.from_numpy(out).permute(2, 0, 1)[None].to(device)
            esd_out = esd(x)[0][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            score["cycles"] = exp7.score(cnn_out, case.clean, None)["full"]
            score["cycles_esd"] = exp7.score(esd_out, case.clean, None)["full"]
        else:
            score["cycles"], score["cycles_esd"] = score["components"], score["components_esd"]
        rows.append({"scene": case.scene, "crop": case.group, "scores": score, "retained": len(kept),
                     "changed_from_exp7": changed})
    by_scene = sorted({r["scene"] for r in rows})
    if len(by_scene) != 21 or not all(sum(r["scene"] == sid for r in rows) == 2 for sid in by_scene):
        raise ValueError("Unexpected UHDM crop pairing")
    values = {k: [np.mean([r["scores"][k] for r in rows if r["scene"] == sid]) for sid in by_scene]
              for k in rows[0]["scores"]}
    summary = {k: {"mean_psnr": float(np.mean(v)),
                   **{"vs_"+ref: exp7.exp.paired_bootstrap_ci(v, values[ref]) for ref in ("cnn", "esd1")}}
               for k,v in values.items()}
    return {"captures": len(by_scene), "summary": summary, "rows": rows,
            "exp7_replay_sha256": exp7.digest(exp7.OUT / "real_replay.json")}


if __name__ == "__main__":
    model = exp7.load_cnn()
    audit = {"exp8_protocol_sha256": exp7.digest(study.OUT / "protocol.json"), "failure_replay": failure(model),
             "reused_real_captures": real(model)}
    exp7.write_json(study.OUT / "audit.json", audit)
    print({k: round(r["mean_psnr"], 3) for k,r in audit["reused_real_captures"]["summary"].items()})
