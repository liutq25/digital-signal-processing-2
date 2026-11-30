"""Measure one CPU restoration module in a fresh process for each image size."""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import psutil
import torch

MODULES = ("rank2_cubic_dsp", "rank2_demod_dsp", "rolling_shutter_dsp", "ccd_smear_dsp",
           "course_cnn", "spectral_res_unet", "dual_res_spectral_net")


def peak_working_set_mib():
    """OS lifetime high-water mark for this single-case worker, including setup."""
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024**2 if sys.platform == "darwin" else 1024)


def make_operation(name, obs):
    if name == "rank2_cubic_dsp":
        from chromatic_cubic_spectral import estimate_chromatic_cubic
        return lambda: estimate_chromatic_cubic(obs), 0
    if name == "rank2_demod_dsp":
        from demod_cubic_spectral import estimate_demod_chromatic_cubic
        return lambda: estimate_demod_chromatic_cubic(obs), 0
    if name in ("rolling_shutter_dsp", "ccd_smear_dsp"):
        from real_sensor_artifacts import remove_rolling_shutter_banding, remove_ccd_vertical_smear
        if name == "rolling_shutter_dsp":
            return lambda: remove_rolling_shutter_banding(obs, axis="auto"), 0
        return lambda: remove_ccd_vertical_smear(obs), 0

    from factorial_train import input_array
    from jpeg_restoration import tensor_features
    if name == "dual_res_spectral_net":
        from dual_res_moire import DualResSpectralNet
        from benchmark_refined import digest
        folder = Path(__file__).resolve().parent / "results/paper_extension/dualres_moire"
        weight = folder / "weights/real_fft_511.pt"
        expected = json.loads((folder / "summary.json").read_bytes())["weights"][weight.name]
        if digest(weight) != expected:
            raise ValueError(f"Checkpoint mismatch for {weight.name}")
        model = DualResSpectralNet(coarse_size=192)
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True)["model"])
        tensor = tensor_features(np.dstack((obs, np.full(obs.shape[:2], .05, np.float32))))
        model.eval()
        return lambda: model(tensor), sum(p.numel() for p in model.parameters())
    from restore_rank2 import load_verified_backbone
    from factorial_train import infer
    model, _, _ = load_verified_backbone("course" if name == "course_cnn" else "unet", 511)
    tensor = tensor_features(input_array(obs))
    return lambda: infer(model, tensor), sum(p.numel() for p in model.parameters())


def measure(name, observation, runs):
    torch.set_num_threads(4)
    operation, params = make_operation(name, observation)
    setup_peak = peak_working_set_mib()
    before_rss = psutil.Process().memory_info().rss / 1024**2
    times = []
    with torch.inference_mode():
        operation()
        for _ in range(runs):
            start = time.perf_counter_ns()
            operation()
            times.append((time.perf_counter_ns() - start) / 1e6)
    return dict(params=params, mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times, 95)),
                timings_ms=times, setup_peak_rss_mib=setup_peak, rss_before_warmup_mib=before_rss,
                peak_rss_mb=peak_working_set_mib())


def profile_modules(observations, runs=30):
    if runs < 20:
        raise ValueError("Use at least 20 measurements for the 95th percentile")
    entries = []
    with tempfile.TemporaryDirectory(prefix="dsp-profile-") as temp:
        path = Path(temp) / "observation.npy"
        for size, obs in observations.items():
            np.save(path, obs, allow_pickle=False)
            modules = {}
            for name in MODULES:
                result = subprocess.run([sys.executable, __file__, name, str(path), str(runs)],
                                        check=True, stdout=subprocess.PIPE, text=True)
                modules[name] = json.loads(result.stdout)
                print(f"{size} {name}: P95 {modules[name]['p95_ms']:.1f} ms", flush=True)
            entries.append(dict(resolution=size, modules=modules))
    return dict(threads=4, cpu_count=os.cpu_count(), platform=platform.platform(),
                python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                runs=runs, warmup_runs=1, memory_unit="MiB",
                memory_scope="OS process-lifetime high-water mark per module and resolution, including setup and warmup",
                entries=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", choices=MODULES)
    parser.add_argument("input", type=Path)
    parser.add_argument("runs", type=int)
    args = parser.parse_args()
    print(json.dumps(measure(args.module, np.load(args.input, allow_pickle=False), args.runs), allow_nan=False))
