"""Apply the established author baselines to the same eight regimes on all 48 BSDS scenes."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from paper_v3.experiments import exp8_arpenos as classic
from paper_v3.experiments import exp9_data as data
from paper_v3.experiments.exp5_real import load_esdnet
from paper_v3.experiments.exp9_confirmation import old
from scipy.io import loadmat, savemat
import numpy as np
import torch


@torch.inference_mode()
def run(args):
    primary = old.load_json(data.OUT / "confirmation.json")
    spec = old.load_json(data.OUT / "protocol.json")
    prior = old.OUT / "arpenos_protocol.json"
    old_rule = old.load_json(prior)
    if primary["protocol_sha256"] != old.digest(data.OUT / "protocol.json"):
        raise ValueError("Unmatched Exp9 protocol")
    lock = {"primary_sha256": old.digest(data.OUT / "confirmation.json"), "previous_configuration": old.digest(prior),
            "groups": old_rule["groups"], "photos": len(spec["sources"]), "code": old.digest(Path(__file__)),
            "design": "Secondary comparison on every Exp9 photo in exactly the eight Exp8 ARPENOS regimes. "
                      "Original ARPENOS 1.2 per RGB channel, 128 pixel patches, no TV, same frozen CNN. "
                      "ESDNet uses original UHDM weights directly, without rotations or further training."}
    old.pin(data.OUT / "external_protocol.json", lock)
    model = old.load_cnn()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    esdnet = load_esdnet(device)
    groups = {g: [] for g in lock["groups"]}
    with TemporaryDirectory(prefix="dsp-exp9-") as tmp:
        work = Path(tmp)
        adapted = classic.prepare_author_code(args.author, work)
        if adapted != old.load_json(old.OUT / "arpenos.json")["batch_source_sha256"]:
            raise ValueError("Numerical implementation differs from the verified MATLAB run")
        jobs = []
        for i, src in enumerate(spec["sources"]):
            path = data.DATA / src["path"]
            if old.digest(path) != src["sha256"]:
                raise ValueError(f"Input changed: {path}")
            clean = old.exp.center_crop_256(path, 256)
            for group, target, frame, mask, _ in data.cases(clean, spec["draw_index_offset"]+i):
                if group not in groups:
                    continue
                key = len(jobs)
                anchor = primary["groups"][group]["rows"][i]
                if anchor["scene"] != src["path"] or anchor["domain"] != src["domain"]:
                    raise ValueError("Unpaired crop")
                rgb8 = np.rint(frame*255).astype(np.uint8)
                np.testing.assert_array_equal(frame, rgb8.astype(np.float32)/255)
                savemat(work / f"in_{key:04}.mat", {"image": rgb8})
                tensor = torch.from_numpy(frame).permute(2, 0, 1)[None].to(device)
                neural = esdnet(tensor)[0][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                scores = {"structured": anchor["scores"]["structured"], "cnn": anchor["scores"]["cnn"],
                          "esdnet": old.score(neural, target, mask)}
                groups[group].append({"scene": src["path"], "domain": src["domain"], "scores": scores})
                # Targets and masks stay local to the scorer. Only the observation is sent to the restoration code.
                jobs.append((key, target, mask, scores))
        matlab_script = r"""set(groot, 'defaultFigureVisible', 'off');
files = dir('in_*.mat');
for i = 1:numel(files)
    obs = load(files(i).name);
    output = zeros(size(obs.image), 'single');
    for c = 1:3
        filtered = ARPENOS(double(obs.image(:,:,c)), 128, 0);
        if i == 1 && c == 1
            original = author_reference(double(obs.image(:,:,c)), 128, 0);
            assert(max(abs(original(:) - filtered(:))) < 1e-10);
            close all;
        end
        output(:,:,c) = single(min(max(filtered ./ 255, 0), 1));
    end
    assert(all(isfinite(output(:))));
    save(['out_' files(i).name], 'output', '-v6');
    if mod(i,96) == 0, fprintf('Processed %d frames\n', i); end
end
"""
        (work / "external_comparison.m").write_text(matlab_script, encoding="ascii")
        subprocess.run([args.matlab, "-singleCompThread", "-batch", "external_comparison"], cwd=work, check=True)
        for key, target, mask, scores in jobs:
            frame = loadmat(work / f"out_in_{key:04}.mat")["output"]
            restored = old.exp.infer(model, old.exp.tensor_features(old.exp.input_array(frame)))
            scores["arpenos"] = old.score(restored, target, mask)
    report = {g: {"summary": {f"{region}_vs_{ref}": old.paired(rows, "structured", ref, region)
                               for ref in ("arpenos", "esdnet") for region in rows[0]["scores"]["structured"]},
                  "rows": rows} for g,rows in groups.items()}
    old.write_json(data.OUT / "external.json", {"protocol_sha256": old.digest(data.OUT / "external_protocol.json"),
                                               "groups": report})
    print({g: round(rec["summary"]["full_vs_arpenos"]["mean"], 3) for g,rec in report.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, required=True)
    parser.add_argument("--matlab", default="matlab")
    run(parser.parse_args())
