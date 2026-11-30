"""Small paired diagnostics for the frozen course project, using local data only."""
import argparse
import io
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import skimage

from benchmark_final import matching, synthesize
from benchmark_refined import digest, metrics, resize
from censored_restoration import OptimizedRestorer, refine_censored
from joint_spectral import estimate_interference_joint
from restoration import ROOT, estimate_sigma
from robust_spectral import _joint_projection


OUT = ROOT / "results" / "transfer_review"
ARCHIVE = ROOT / "results" / "extreme"
SCENES = ("astronaut.png", "coffee.png", "chelsea.png", "rocket.jpg")
FIELDS = ("ky", "kx", "qyy", "qxx", "qxy")


def record(name, value):
    target = OUT / name
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(target)


def verify_sources():
    protocol = json.loads((ARCHIVE / "frozen_protocol.json").read_text(encoding="utf-8"))
    for name, expected in protocol["code_sha256"].items():
        assert digest(ROOT / name) == expected, name
    for name, expected in protocol["weights_sha256"].items():
        assert digest(ROOT / "results/checkpoints" / name) == expected, name


def jpeg_round_trip(observation, subsampling=2):
    pixels = np.rint(observation * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=75, subsampling=subsampling)
    buffer.seek(0)
    with Image.open(buffer) as encoded:
        return np.asarray(encoded.convert("RGB"), dtype=np.float32) / 255


def evaluate_scene(index):
    scene = SCENES[index]
    path = Path(skimage.__file__).parent / "data" / scene
    clean = resize(path)
    seed = 20261123 + index * 100
    cases = {mode: (obs, meta) for mode, obs, meta in synthesize(clean, seed, index, 0)}
    stripes, meta = cases["clipped_close"]
    gaussian, _ = cases["gaussian"]
    control = np.rint(gaussian.clip(0, 1) * 255) / 255
    backends = {name: OptimizedRestorer(name) for name in ("course", "drunet")}
    rows = []
    for condition, observation, truth in (
        ("lossless_stripes", stripes, meta["truth"]),
        ("jpeg75_stripes", jpeg_round_trip(stripes), meta["truth"]),
        ("lossless_gaussian", control, []),
    ):
        filtered, peaks = estimate_interference_joint(observation)
        row = dict(condition=condition, input=metrics(observation, clean),
                   matching=matching(truth, peaks), backends={})
        for name, backend in backends.items():
            initial = backend.denoise(filtered, estimate_sigma(filtered))
            restored, info = refine_censored(observation, filtered, peaks, backend.denoise)
            row["backends"][name] = dict(v2=metrics(initial, clean), v3=metrics(restored, clean),
                                         sigma=info["sigma"], updates=info["iterations_run"])
        rows.append(row)
    record(path.stem + ".json", dict(image=scene, source_sha256=digest(path), seed=seed,
                                    sigma_before_clipping=25/255, shape=list(clean.shape),
                                    skimage=skimage.__version__, rows=rows))
    print(scene, [(r["condition"], round(r["backends"]["drunet"]["v3"]["psnr"], 2)) for r in rows])


def phase_filtered(observation, peaks):
    # Refit amplitudes from the noisy observation, as in the final V2 DSP step.
    h, w, _ = observation.shape
    y, x = np.mgrid[:h, :w]
    y, x = y.ravel()/h - .5, x.ravel()/w - .5
    features = np.column_stack((y, x, y*y, x*x, y*x))
    plane = np.column_stack((np.ones(h*w), x, y))
    weights = np.outer(np.hanning(h), np.hanning(w)).ravel()
    params = np.array([[p[key] for key in FIELDS] for p in peaks])
    rgb = observation.reshape(-1, 3).astype(np.float64)
    _, coeff, basis = _joint_projection(features, plane, rgb, weights, params)
    return (rgb - basis[:, 3:] @ coeff[3:]).reshape(h, w, 3).astype(np.float32)


def check_jpeg_sampling():
    from demo_restoration import save
    scene = SCENES[0]
    clean = resize(Path(skimage.__file__).parent / "data" / scene)
    seed = 20261123
    _, obs, meta = next(c for c in synthesize(clean, seed, 0, 0) if c[0] == "clipped_close")
    model = OptimizedRestorer("drunet")
    rows = {}
    for sampling, code in (("444", 0), ("420", 2)):
        encoded = jpeg_round_trip(obs, code)
        restored, info = model.restore(encoded, clipped=True)
        rows[sampling] = dict(**metrics(restored, clean), sigma=info["sigma"],
                              matching=matching(meta["truth"], info["peaks"]))
        save(OUT / ("astronaut_q75_" + sampling + "_restored.png"), restored)
    archived = json.loads((OUT / "astronaut.json").read_text())["rows"][1]["backends"]["drunet"]["v3"]
    assert abs(rows["420"]["psnr"] - archived["psnr"]) < 1e-4
    record("jpeg_sampling.json", dict(image=scene, seed=seed, quality=75,
           selection="First listed scene, exploratory follow-up", metrics=rows))
    print({key:row["psnr"] for key, row in rows.items()})


def phase_diagnostic(rank):
    rows = json.loads((ARCHIVE / "verification_metrics.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["mode"] == "clipped_close"]
    assert len(rows) == 38 and all(r["matching"]["expected"] == r["matching"]["matched"] for r in rows)
    def phase_error(row):
        return max(e["curvature_mae"] for e in row["matching"]["errors"])
    ordered = sorted(rows, key=phase_error)
    r = ordered[-1 if rank == "worst" else (len(ordered)-1)//2]
    obs = np.load(ARCHIVE / r["artifacts"] / "observation.npy")
    clean = resize(ROOT / "data/final_kodak" / r["image"])
    backend = OptimizedRestorer("drunet")
    measurements = {}
    for label, peaks in (("estimated", r["peaks"]), ("oracle_frequency_curvature", r["truth"])):
        # Only the five geometric parameters are passed. No reference pixels,
        # true amplitudes, channel phase offsets or noise levels enter restoration.
        geometry = [{key:p[key] for key in FIELDS} for p in peaks]
        filtered = phase_filtered(obs, geometry)
        result, info = refine_censored(obs, filtered, geometry, backend.denoise)
        measurements[label] = dict(**metrics(result, clean), estimated_sigma=info["sigma"])
    archived = r["metrics"]["Optimized_DRUNet"]
    for key in ("psnr", "ssim"):
        assert abs(measurements["estimated"][key] - archived[key]) < 1e-4
    record("phase_" + rank + ".json", dict(image=r["image"], seed=r["seed"], rank=rank,
           max_curvature_mae=phase_error(r), group_median=float(np.median([phase_error(x) for x in rows])),
           metrics=measurements))
    print(rank, r["image"], measurements)


def summarize():
    scenes = [json.loads((OUT / (Path(s).stem + ".json")).read_text()) for s in SCENES]
    phases = [json.loads((OUT / ("phase_" + rank + ".json")).read_text()) for rank in ("middle", "worst")]
    local_paths = [*ROOT.glob("*.png"), *(ROOT / "data").rglob("*.png")]
    def rgb_digest(path):
        import hashlib
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    existing = {rgb_digest(p) for p in local_paths}
    conditions = ("lossless_stripes", "jpeg75_stripes", "lossless_gaussian")
    for scene, name in zip(scenes, SCENES):
        source = Path(skimage.__file__).parent / "data" / name
        assert scene["image"] == name and scene["source_sha256"] == digest(source)
        assert rgb_digest(source) not in existing
        assert [r["condition"] for r in scene["rows"]] == list(conditions)
    groups = {}
    for index, condition in enumerate(conditions):
        rows = [scene["rows"][index] for scene in scenes]
        assert all(backend["updates"] == 4 for r in rows for backend in r["backends"].values())
        group = {}
        for backend in ("course", "drunet"):
            group[backend] = {}
            for version in ("v2", "v3"):
                values = [r["backends"][backend][version] for r in rows]
                group[backend][version] = {
                    key: float(np.mean([v[key] for v in values])) for key in ("psnr", "ssim")
                }
        group["detection"] = {key:sum(r["matching"][key] for r in rows)
                              for key in ("matched", "detected", "expected")}
        groups[condition] = group
    sampling = json.loads((OUT / "jpeg_sampling.json").read_text())
    record("summary.json", dict(scenes=list(SCENES), observations=12, frozen_protocol_sha256=digest(
        ARCHIVE / "frozen_protocol.json"), exact_rgb_duplicates=0, local_files_compared=len(local_paths),
        groups=groups, phase_controls=phases, jpeg_sampling_followup=sampling,
        scope="Four packaged skimage photographs; one seed per photo at 25/255. Synthetic observations. "
              "Lossless means no added compression after noise. Public DRUNet training overlap unknown.",
        review_script_sha256=digest(Path(__file__))))

    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
    def paired_lines(ax, labels, pairs, legends):
        x = np.arange(len(labels))
        for i, (left, right) in enumerate(pairs):
            ax.plot([i, i], [left, right], color="#a9b2bb", lw=2, zorder=1)
        for j, color in enumerate(("#266480", "#c45c2c")):
            vals = [pair[j] for pair in pairs]
            ax.scatter(x, vals, color=color, label=legends[j], s=45, zorder=2)
            for i, val in enumerate(vals):
                ax.annotate(f"{val:.2f}", (i, val), xytext=(6, 3 if j == 0 else -12),
                            textcoords="offset points", fontsize=9, color=color)
        ax.set_xticks(x, labels)
        ax.set_xlim(-.42, len(labels)-.52)
        ax.set_ylabel("PSNR (dB)")
        ax.set_ylim(18, 37)
        ax.grid(axis="y", alpha=.22)
        ax.legend(loc="lower center", fontsize=8, frameon=False, ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
    paired_lines(axes[0], [Path(s).stem for s in SCENES],
                 [[s["rows"][i]["backends"]["drunet"]["v3"]["psnr"] for i in (0, 1)] for s in scenes],
                 ["无损输入", "同一输入再压缩为 JPEG"])
    axes[0].set_title("四张照片的配对压缩实验")
    paired_lines(axes[1], [p["image"].split(".")[0] for p in phases],
                 [[p["metrics"][label]["psnr"] for label in ("estimated", "oracle_frequency_curvature")] for p in phases],
                 ["观测估计", "代入已知频率与曲率"])
    axes[1].set_title("相位误差居中与最大的案例")
    fig.savefig(OUT / "review.png", dpi=155)
    plt.close(fig)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene", choices=SCENES)
    group.add_argument("--phase", choices=("middle", "worst"))
    group.add_argument("--summary", action="store_true")
    group.add_argument("--jpeg-sampling", action="store_true")
    args = parser.parse_args()
    verify_sources()
    OUT.mkdir(exist_ok=True)
    if args.scene:
        evaluate_scene(SCENES.index(args.scene))
    elif args.phase:
        phase_diagnostic(args.phase)
    elif args.jpeg_sampling:
        check_jpeg_sampling()
    else:
        summarize()
