"""Replay the locked rolling-shutter detector at five synthetic modulation strengths."""
import json
from pathlib import Path
from statistics import mean

from threadpoolctl import threadpool_limits

from benchmark_refined import digest
from real_sensor_artifacts import remove_rolling_shutter_banding
from run_paper_supplements import ROOT, OUT, boot_ci, load_v2_scenes, psnr_f, synthetic_flicker
from train_jpeg_course import write_json


def main():
    manifest = ROOT / "data/external_v2/manifest.json"
    for scene in json.loads(manifest.read_bytes())["scenes"]:
        if digest(ROOT / scene["path"]) != scene["sha256"]:
            raise ValueError(f"Changed source: {scene['name']}")
    scenes = load_v2_scenes()
    strengths = []
    for scale in (0.0, 0.5, 1.0, 1.5, 2.0):
        rows = []
        for index, (scene, clean) in enumerate(scenes):
            for axis in ("horizontal", "vertical"):
                obs, f0 = synthetic_flicker(clean, index, axis, scale)
                output, decision = remove_rolling_shutter_banding(obs, axis="auto")
                active = bool(decision["accepted"])
                axis_ok = bool(scale and active and decision["axis"] == axis)
                found = float(decision["f0_cycles"]) if active else None
                rows.append(dict(scene=scene, injected_axis=axis if scale else None,
                                 injected_cycles=f0 if scale else None, accepted=active,
                                 estimated_axis=decision["axis"] if active else None,
                                 estimated_cycles=found, axis_correct=axis_ok,
                                 axis_and_frequency_correct=axis_ok and abs(found-f0) <= 0.5,
                                 reason=decision["reason"], gain_db=psnr_f(output, clean) - psnr_f(obs, clean)))
        paired_means = [mean([rows[i]["gain_db"], rows[i+1]["gain_db"]]) for i in range(0, len(rows), 2)]
        gain, interval = boot_ci(paired_means)
        result = dict(strength_multiple=scale, n=len(rows), accepted=sum(r["accepted"] for r in rows),
                      axis_correct=sum(r["axis_correct"] for r in rows) if scale else None,
                      axis_and_frequency_correct=sum(r["axis_and_frequency_correct"] for r in rows) if scale else None,
                      losses=sum(r["gain_db"] < 0 for r in rows),
                      mean_gain_db=gain, ci95_db=interval, rows=rows)
        strengths.append(result)
        print({key: value for key, value in result.items() if key != "rows"}, flush=True)
    baseline = json.loads((OUT / "summary.json").read_bytes())["s2a_rolling_shutter"]
    replay = strengths[2]
    if (replay["accepted"] != baseline["accepted"] or replay["axis_correct"] != baseline["axis_correct"]
            or round(replay["mean_gain_db"], 3) != baseline["contrasts"]["ours_minus_input"]["mean"]):
        raise ValueError("The nominal-strength condition did not reproduce the archived S2a result")
    paths = (Path(__file__), ROOT / "run_paper_supplements.py", ROOT / "real_sensor_artifacts.py")
    write_json(OUT / "rolling_shutter_strength.json", dict(
        source_manifest_sha256=digest(manifest), code_sha256={path.name: digest(path) for path in paths},
        frequency_tolerance_cycles=0.5, width=256, height=256, scenes=len(scenes),
        scope="Synthetic log-gain modulation. All strengths reuse the same per-scene phase, frequency "
              "and noise; zero strength has noise only. Bootstrap unit is scene.", strengths=strengths))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
