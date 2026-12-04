"""Head-to-head with the authors' ARPENOS 1.2 numerical code on the first 12 registered photos."""
import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from paper_v3.experiments import exp8_cycle_confirmation as study
from scipy.io import loadmat, savemat
import numpy as np


HASHES = {"ARPENOS.m": "0f21fbf3e806439d16799e26f4749c0b6fc25f9328281d69314ab875510f5ada",
          "sym_conv2.m": "d431399d8bd5fd05d6f0b7833e6e3d0de61a0f375c87b47eec0ec209ef84a4d7"}
GROUPS = ("plain", "full_texture", "embedded_texture", "mixed", "local", "CF", "CV", "rank2_mixed")


def prepare_author_code(source, work):
    for name, expected in HASHES.items():
        if study.digest(source / name) != expected:
            raise ValueError(f"Unexpected author file: {name}")
    text = (source / "ARPENOS.m").read_text(encoding="latin-1")
    graphics = ("figure", "disp(", "drawnow", "xlabel(", "grid on", "title(", "hold on", "loglog(")
    lines = [line for line in text.splitlines() if not line.lstrip().startswith(graphics)]
    adapted = work / "ARPENOS.m"
    adapted.write_text("\n".join(lines) + "\n", encoding="latin-1")
    original = text.replace("= ARPENOS(", "= author_reference(", 1)
    (work / "author_reference.m").write_text(original, encoding="latin-1")
    shutil.copyfile(source / "sym_conv2.m", work / "sym_conv2.m")
    return study.digest(adapted)


def main(args):
    protocol_file = study.OUT / "protocol.json"
    sources = study.load_json(protocol_file)["sources"][:12]
    spec = {"sources": sources, "groups": list(GROUPS), "patch_size": 128, "constrained_TV": False,
            "domain": "Each RGB channel is processed separately on the 0..255 scale, then clipped to 0..1. "
                      "Compare all methods after the same D_511 CourseCNN.",
            "implementation": "Author v1.2 with graphics and console display calls removed for batch execution. "
                              "Verify the first channel against the complete original function within 1e-10.",
            "author_url": "https://members.loria.fr/FSur/software/ARPENOS/", "author_hashes": HASHES,
            "code": study.digest(Path(__file__)), "exp8_protocol_sha256": study.digest(protocol_file)}
    study.pin(study.OUT / "arpenos_protocol.json", spec)
    if args.action == "freeze":
        return
    exp8 = study.load_json(study.OUT / "confirmation.json")
    if exp8["protocol_sha256"] != spec["exp8_protocol_sha256"]:
        raise ValueError("Exp8 protocol differs")
    folders = {"bees": args.insects, "toolbox": args.toolbox}
    rows = {g: [] for g in GROUPS}
    with TemporaryDirectory(prefix="dsp-arpenos-") as tmp:
        work = Path(tmp)
        modified_hash = prepare_author_code(args.author, work)
        batch = []
        for i, src in enumerate(sources):
            path = folders[src["domain"]] / src["path"]
            if study.digest(path) != src["sha256"]:
                raise ValueError(f"Source changed: {path}")
            clean = study.exp.center_crop_256(path, 256)
            for group, target, obs, mask, _ in study.study_cases(clean, i):
                if group not in GROUPS:
                    continue
                stem = f"cell_{len(batch):03}"
                savemat(work / f"{stem}.mat", {"image": np.rint(obs*255).astype(np.uint8)})
                batch.append((i, src, group, target, mask, stem))
        script = """set(groot, 'defaultFigureVisible', 'off');
files = dir('cell_*.mat');
for i = 1:numel(files)
    in = load(files(i).name);
    output = zeros(size(in.image), 'single');
    for c = 1:3
        filtered = ARPENOS(double(in.image(:,:,c)), 128, 0);
        if i == 1 && c == 1
            reference = author_reference(double(in.image(:,:,c)), 128, 0);
            assert(max(abs(reference(:) - filtered(:))) < 1e-10);
            close all;
        end
        output(:,:,c) = single(min(max(filtered ./ 255, 0), 1));
    end
    assert(all(isfinite(output(:))));
    save(['out_' files(i).name], 'output', '-v6');
end
"""
        (work / "run_comparison.m").write_text(script, encoding="ascii")
        # MATLAB runs once, in batch mode. The originals and temporary image arrays stay outside the project.
        subprocess.run([args.matlab, "-singleCompThread", "-batch", "run_comparison"], cwd=work, check=True)
        model = study.load_cnn()
        for i, src, group, target, mask, stem in batch:
            frame = loadmat(work / f"out_{stem}.mat")["output"]
            restored = study.exp.infer(model, study.exp.tensor_features(study.exp.input_array(frame)))
            old = exp8["groups"][group]["rows"][i]
            if old["scene"] != src["path"] or old["domain"] != src["domain"]:
                raise ValueError("Unpaired Exp8 reference")
            scores = {k: old["scores"][k] for k in ("cnn", "cycles")}
            scores["arpenos"] = study.score(restored, target, mask)
            rows[group].append({"scene": src["path"], "domain": src["domain"], "scores": scores})
    results = {g: {"summary": {metric: study.paired(data, "cycles", "arpenos", metric)
                               for metric in data[0]["scores"]["cycles"]}, "rows": data} for g,data in rows.items()}
    study.write_json(study.OUT / "arpenos.json", {"protocol_sha256": study.digest(study.OUT / "arpenos_protocol.json"),
                                                  "batch_source_sha256": modified_hash, "groups": results})
    print({g: round(r["summary"]["full"]["mean"], 3) for g, r in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--author", type=Path)
    parser.add_argument("--matlab", default="matlab")
    parser.add_argument("--insects", type=Path, default=Path("D:/hymenoptera_data"))
    parser.add_argument("--toolbox", type=Path, default=Path("D:/MATLAB/toolbox"))
    args = parser.parse_args()
    if args.action == "run" and args.author is None:
        parser.error("Supply the directory containing the two original author functions")
    main(args)
