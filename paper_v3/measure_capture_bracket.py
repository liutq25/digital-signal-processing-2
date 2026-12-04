"""Measure an ordered blank / printed / blank acquisition at one fixed camera pose."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from paper_v3 import measure_capture_pair as meter
from fetch_paired_moire import digest, write_json


def time_weight(times):
    t0, t1, t2 = times
    if not np.isfinite(times).all() or not t0 < t1 < t2:
        raise ValueError("The three exposure times must be finite and strictly increasing")
    return (t1-t0)/(t2-t0)


def decode_panel(tile, maps, processor):
    out, n = processor(tile)
    return meter.sample(tile, maps), meter.sample(out, maps), n


def phasors(pair, mask, panel):
    # The fitted sinusoidal coefficient is linear in the samples on a common mask.
    zero = np.zeros_like(pair[0])
    return np.stack([meter.fit_panel(image, zero, mask, panel)[0] for image in pair[:2]])


def combine(frames, weight, panel):
    first, printed, last = frames
    bracket = printed - ((1-weight)*first + weight*last)
    left = printed-first
    right = printed-last
    drift = last-first
    rows = {}
    for index, color in enumerate("RGB"):
        if panel["peak_amplitude_rgb8"][index] == 0:
            continue
        values = {}
        for name, ph in (("first_blank",left), ("last_blank",right), ("interpolated_blank",bracket)):
            a, b = ph[:,index]
            values[name] = dict(raw_peak=float(abs(a)), filtered_peak=float(abs(b)),
                retention=float(abs(b/a)) if abs(a) >= 2 else None,
                phase_deg=float(np.angle(b/a, deg=True)) if min(abs(a),abs(b))>=2 else None)
        denom = abs(bracket[0,index])
        rows[color] = dict(estimates=values, raw_blank_change=float(abs(drift[0,index])),
            output_blank_change=float(abs(drift[1,index])),
            endpoint_change_over_print=float(max(abs(drift[:,index]))/denom) if denom>=2 else None)
    return rows


def common_mask(tiles, panel):
    mask = np.logical_and.reduce([tile[2] for tile in tiles])
    yy, xx = np.indices(mask.shape)
    h, w = mask.shape
    mask &= (xx>=8)&(xx<w-8)&(yy>=8)&(yy<h-8)
    if panel["support"] == "circle":
        mask &= (xx+0.5-w/2)**2+(yy+0.5-h/2)**2 <= (w/3-8)**2
    return mask


def analyse(images, times, config, template, processor, qc_fraction=0.10):
    weight = time_weight(times)
    if len(images)!=3 or any(im.shape!=images[0].shape for im in images):
        raise ValueError("Supply three matching RGB exposure sizes in blank/printed/blank order")
    if np.array_equal(images[0],images[1]) or np.array_equal(images[1],images[2]):
        raise ValueError("The printed exposure duplicates a blank exposure")
    cv = meter.cv2
    gray = cv.GaussianBlur(cv.cvtColor(template,cv.COLOR_RGB2GRAY),(0,0),2)
    registrations = [meter.register(im,config) for im in images]
    rows = []
    pairs = list(combinations(range(3),2))
    for p in config["panels"]:
        checks = [meter.corner_checks(gray,r[1],p["box_xyxy"]) for r in registrations]
        shift = np.array([[[c["dx"],c["dy"]] for c in frame] for frame in checks])
        row = dict(label=p["label"],support=p["support"],local_checks=checks)
        rows.append(row)
        pair_shift = max(np.linalg.norm(shift[i]-shift[j],axis=1).max() for i,j in pairs)
        if (min(c["correlation"] for frame in checks for c in frame)<0.65 or
                np.linalg.norm(shift,axis=2).max()>2 or pair_shift>1):
            row["status"]="local_registration_failed"
            continue
        try:
            tiles=[meter.panel_geometry(im,r[0],p) for im,r in zip(images,registrations)]
        except ValueError as exc:
            row.update(status="insufficient_context",reason=str(exc))
            continue
        mask = common_mask(tiles,p)
        row["common_pixels"]=int(mask.sum())
        if mask.sum()<4096:
            row["status"]="insufficient_common_support"
            continue
        if p["support"]!="control" and min(t[3][mask].min() for t in tiles)<4:
            row["status"]="inadequate_print_sampling"
            continue
        observations=[decode_panel(t[0],t[1],processor) for t in tiles]
        frames=[phasors(o,mask,p) for o in observations]
        channels=combine(frames,weight,p)
        marked=[key for key,c in channels.items() if c["endpoint_change_over_print"] is not None
                and c["endpoint_change_over_print"]>qc_fraction]
        row.update(status="measured",channels=channels,drift_flagged_channels=marked,
                   component_counts=[o[2] for o in observations])
        # Even when there is no nominal print, this patch can reveal order-dependent changes.
        raw, out = [np.sqrt(np.mean((observations[1][k][mask]-
                     ((1-weight)*observations[0][k][mask]+weight*observations[2][k][mask]))**2))
                    for k in (0,1)]
        row.update(raw_bracket_difference_rms=float(raw),output_bracket_difference_rms=float(out))
    return dict(times=list(times), interpolation_weight=weight, endpoint_flag_fraction=qc_fraction,
        blank_endpoints_pixel_identical=np.array_equal(images[0],images[2]),
        marker_max_error_chart_px=[r[2] for r in registrations],panels=rows,
        measured_panels=sum(r["status"]=="measured" for r in rows))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("before","printed","after","out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--times",type=float,nargs=3,required=True,metavar=("B0","P","B1"))
    cli.add_argument("--origin",choices=("physical","synthetic"),required=True)
    cli.add_argument("--setup",required=True)
    args=cli.parse_args()
    time_weight(args.times)
    if args.out.suffix.lower()!=".json" or args.out.exists() or args.out.with_suffix(".tmp").exists():
        cli.error("Choose a new .json result path")
    paths=[args.before,args.printed,args.after]
    if args.origin=="physical" and len({p.resolve() for p in paths})!=3:
        cli.error("Physical measurements need three separately acquired exposures")
    config, template=meter.load_chart()
    images=[meter.read_rgb(p) for p in paths]
    if args.origin=="physical" and any(np.array_equal(im,src) for src in
            (template,meter.read_rgb(meter.TARGET/"with_print.png")) for im in images):
        cli.error("A display-source image was supplied as a physical exposure")
    import torch
    meter.cv2.setNumThreads(1)
    torch.set_num_threads(2)
    result=analyse(images,args.times,config,template,meter.periodic_filter)
    result.update(origin=args.origin,setup=args.setup,method="Exp9 standalone periodic filter",
        order=["blank_before","printed","blank_after"],source_sha256=[digest(p) for p in paths],
        source_paths=[str(p.resolve()) for p in paths], measurement_sha256=digest(Path(__file__)),
        pair_meter_sha256=digest(Path(meter.__file__)),filter_sha256=digest(meter.PERIODIC),
        target_sha256=digest(meter.TARGET/"target.json"),device="cuda" if torch.cuda.is_available() else "cpu")
    write_json(args.out,result)
    print(f"{result['measured_panels']}/{len(result['panels'])} panels: {args.out}",flush=True)
    if result["measured_panels"]!=len(result["panels"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()
