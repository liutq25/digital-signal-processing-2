"""Analyze the registered phase/envelope factorial using the image as the paired unit."""
from collections import Counter
import json

import numpy as np

from stripe_ablation import CELLS, DRAWS, OUT, SEEDS, checked_protocol, digest, write_json


def load_packets():
    spec = checked_protocol()
    signature = digest(OUT/"protocol.json")
    fingerprint = set()
    packets = []
    for scene in spec["scenes"]:
        for draw in range(DRAWS):
            packet = json.loads((OUT/"cases"/f'{scene["id"]:02}_{draw}.json').read_text())
            if (packet["protocol"],packet["scene"],packet["draw"],packet["reference_sha256"],packet["category"]) != (
                    signature,scene["id"],draw,scene["sha256"],scene["category"]):
                raise ValueError("Mismatched packet identity")
            rows = packet["rows"]
            if [r["cell"] for r in rows] != list(CELLS):
                raise ValueError("Incomplete paired cells")
            if np.ptp([r["stripe_rms"] for r in rows]) > 1e-7:
                raise ValueError("Pre-clipping stripe powers differ within a pair")
            for row in rows:
                if row["jpeg_sha256"] in fingerprint:
                    raise ValueError("Repeated encoded observation")
                fingerprint.add(row["jpeg_sha256"])
                numbers = [v for pair in row["scores"].values() for v in pair.values()]
                if not np.all(np.isfinite(numbers)):
                    raise ValueError("Non-finite score")
                dt = row["detection"]
                if (dt["expected"] != len(packet["truth"]) or dt["detected"] != len(row["peaks"])
                        or bool(row["attempts"].get("accepted",0)) != bool(row["peaks"])):
                    raise ValueError("Inconsistent detection trace")
            packets.append(packet)
    return spec, packets


def analyze(spec, packets):
    categories = np.array([s["category"] for s in spec["scenes"]])
    n = len(categories)
    rng = np.random.default_rng(88217)
    sampled = []
    for category in np.unique(categories):
        group = np.flatnonzero(categories==category)
        sampled.append(rng.choice(group,size=(10000,len(group)),replace=True))
    sampled = np.column_stack(sampled)
    def paired(values):
        # axes: scenes × paired draws × frozen fine-tuning seeds
        by_scene = values.mean(axis=(1,2))
        ci = np.percentile(by_scene[sampled].mean(axis=1),[2.5,97.5])
        return dict(mean=float(by_scene.mean()), ci95=ci.tolist(), by_scene=by_scene.tolist(),
                    by_seed=values.mean(axis=(0,1)).tolist(), positive_scenes=int((by_scene>0).sum()))
    gain = {}
    cells = {}
    for pos,cell in enumerate(CELLS):
        rows = [packet["rows"][pos] for packet in packets]
        def network(label,metric):
            return np.array([[r["scores"][f"{label}_{s}"][metric] for s in SEEDS] for r in rows]).reshape(n,DRAWS,len(SEEDS))
        b,d = network("B","psnr"),network("D","psnr")
        bypass, supplied = network("raw_D","psnr"),network("oracle_D","psnr")
        gain[cell] = d-b
        means = {k:{metric:float(np.mean([r["scores"][k][metric] for r in rows]))
                    for metric in ("psnr","ssim")} for k in ("input","front","known_quadratic","known_phase","known_full")}
        for k in ("B","D","raw_D","oracle_D"):
            means[k] = {m:float(network(k,m).mean()) for m in ("psnr","ssim")}
        dt = {k:sum(row["detection"][k] for row in rows) for k in ("expected","detected","matched")}
        no_peak = [r for r in rows if not r["peaks"]]
        barriers = Counter()
        for r in no_peak:
            barriers.update(r["attempts"])
        cells[cell] = dict(
            observations=len(rows), means=means, gain=paired(gain[cell]),
            same_weights_front_gain=paired(d-bypass), raw_weights_gap=paired(bypass-b),
            supplied_full_gain_over_D=paired(supplied-d), detection=dt, no_peak=len(no_peak),
            no_fft_candidate=sum(not r["attempts"] for r in no_peak), rejected_only=sum(bool(r["attempts"]) for r in no_peak),
            rejections_in_no_peak_cases=dict(barriers), all_components_matched=sum(r["detection"]["matched"]==r["detection"]["expected"] for r in rows),
            mean_energy_reduction=float(np.mean([r["counterfactual_energy_reduction"] for r in rows])),
            mean_preclip_rms_8bit=float(np.mean([r["stripe_rms"]*255 for r in rows])),
            mean_effective_rms_8bit=float(np.mean([r["effective_stripe_rms"]*255 for r in rows])),
            mean_clipped_fraction=float(np.mean([r["clipped_fraction"] for r in rows])))
    quad_flat,quad_var,cub_flat,cub_var = (gain[k] for k in ("QF","QV","CF","CV"))
    phase_flat, phase_var = cub_flat-quad_flat, cub_var-quad_var
    amp_quad, amp_cub = quad_var-quad_flat, cub_var-cub_flat
    effects = {key:paired(x) for key,x in {
        "phase_loss_minus_envelope_loss":quad_var-cub_flat,
        "phase_at_flat":phase_flat,"phase_at_variable":phase_var,
        "envelope_at_quadratic":amp_quad,"envelope_at_cubic":amp_cub,
        "phase_main":.5*(phase_flat+phase_var),"envelope_main":.5*(amp_quad+amp_cub),
        "interaction":phase_var-phase_flat}.items()}
    lo,hi = effects["phase_loss_minus_envelope_loss"]["ci95"]
    return dict(scenes=n, draws=DRAWS, observations=len(packets)*len(CELLS), cells=cells, effects=effects,
                priority="phase" if lo>.30 else ("envelope" if hi<-.30 else "unresolved"),
                protocol=digest(OUT/"protocol.json"))


if __name__ == "__main__":
    summary = analyze(*load_packets())
    write_json(OUT/"summary.json", summary)
    print(summary["observations"], summary["priority"],
          summary["effects"]["phase_loss_minus_envelope_loss"]["ci95"])
