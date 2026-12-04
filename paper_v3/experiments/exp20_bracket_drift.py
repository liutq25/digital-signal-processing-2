"""Calibrate temporal bracket measurements against same-time blank counterfactuals."""
from hashlib import sha256
from pathlib import Path

from PIL import Image
import numpy as np
import torch

from fetch_paired_moire import digest, pin, write_json
from paper_v3 import measure_capture_bracket as bracket
from paper_v3 import measure_capture_pair as meter


OUT = meter.ROOT/"paper_v3/results/exp20"
PHASES = (0,90,180,270)
CASES = {
    "stable": ((0,0,0), 0.5),
    "slow_rotation": ((-22.5,0,22.5), 0.5),
    "fast_rotation": ((-90,0,90), 0.5),
    "middle_excursion": ((0,90,0), 0.5),
    "linear_unequal_times": ((-60,None,60), 1/3),
}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def simulate(chart, coeff, carrier):
    wave=carrier*coeff
    delta=wave.real[...,None]*[13,-8,-5]+wave.imag[...,None]*[-2,10,-8]
    return np.clip(np.rint(chart.astype(float)+delta),0,255).astype(np.uint8)


def processor_cache():
    cache = {}
    def run(tile):
        key = sha256(np.ascontiguousarray(tile).tobytes()).digest()
        if key not in cache:
            cache[key] = meter.periodic_filter(tile)
        return cache[key]
    return run


def calibration(config, blank, printed, carrier):
    # Evaluation-only known operator: return clean blank, or clean blank plus 80% of the print.
    # Images fit the same native geometry; both range and phase can be checked analytically.
    phase=np.exp(1j*np.deg2rad(62))
    other=np.exp(1j*np.deg2rad(-58))
    w=1/3
    mid=(1-w)*phase+w*other
    cfg=config["panels"][0]
    frames=[simulate(blank,phase,carrier),simulate(printed,mid,carrier),simulate(blank,other,carrier)]
    truth=blank.astype(float)+0.8*(printed.astype(float)-blank.astype(float))
    lookup={}
    for im,expected in zip(frames,(blank,truth,blank)):
        h,_,_=meter.register(im,config)
        tile,_,_,_=meter.panel_geometry(im,h,cfg)
        mid_xy=meter.project([[(cfg["box_xyxy"][0]+cfg["box_xyxy"][2]-1)/2,
                               (cfg["box_xyxy"][1]+cfg["box_xyxy"][3]-1)/2]],h)[0]
        left,top=np.rint(mid_xy).astype(int)-256
        lookup[sha256(tile.tobytes()).digest()]=expected[top:top+512,left:left+512].astype(np.float32)
    def oracle(tile):
        return lookup[sha256(tile.tobytes()).digest()],0
    result=bracket.analyse(frames,(0,1,3),config,blank,oracle)
    row=result["panels"][0]
    require(row["status"]=="measured","Calibration geometry failed")
    errors=[abs(c["estimates"]["interpolated_blank"]["retention"]-0.8) for c in row["channels"].values()]
    require(max(errors)<0.01,"Unequally spaced bracket failed known 80% retention")
    return dict(expected_retention=0.8,worst_error=max(errors),measurement=row)


def summary(chosen):
    stats={}
    for method in ("first_blank","last_blank","interpolated_blank"):
        errors=[abs(c["estimates"][method]["retention"] - row["matched"][name]["amplitude_ratio"])
                for row in chosen for name,c in row["measured"]["channels"].items()
                if c["estimates"][method]["retention"] is not None]
        stats[method]=dict(valid=len(errors),mean_absolute_error=float(np.mean(errors)),max_error=max(errors),
                           over_10pp=sum(v>0.10 for v in errors))
    counts=dict(flagged=0,missed_over_10pp=0,flagged_within_10pp=0,available=0)
    for row in chosen:
        for name,c in row["measured"]["channels"].items():
            value=c["estimates"]["interpolated_blank"]["retention"]
            if value is None:
                continue
            counts["available"]+=1
            flagged=name in row["measured"]["drift_flagged_channels"]
            bad=abs(value-row["matched"][name]["amplitude_ratio"])>0.10
            counts["flagged"]+=int(flagged)
            counts["missed_over_10pp"]+=int(bad and not flagged)
            counts["flagged_within_10pp"]+=int(flagged and not bad)
    return dict(estimates=stats,diagnostic=counts)


def main():
    torch.set_num_threads(2)
    meter.cv2.setNumThreads(1)
    protocol=OUT/"protocol.json"
    files=(Path(__file__),Path(bracket.__file__),Path(meter.__file__),meter.PERIODIC,meter.TARGET/"target.json")
    pin(protocol,dict(scope="Synthetic temporal stability of one red-green chart panel, two active channels. No photos.",
        phases_deg=list(PHASES),cases={k:[list(offsets),w] for k,(offsets,w) in CASES.items()},
        channel_flag="Max of pre/post blank endpoint phasor shifts over raw bracket "
                    "print amplitude > 0.10. Diagnostic only; zero endpoint drift cannot rule out middle-frame excursions.",
        metric="Absolute error in print retention relative to an independently rendered blank at the exact middle "
               "nuisance coefficient and a separately inferred frozen filter output. Report all cases, missing metrics and flags.",
        files={p.relative_to(meter.ROOT).as_posix():digest(p) for p in files}))
    config,blank=meter.load_chart()
    printed=meter.read_rgb(meter.TARGET/"with_print.png")
    config={**config,"panels":[config["panels"][1]]}
    yy,xx=np.ogrid[:blank.shape[0],:blank.shape[1]]
    carrier=np.exp(2j*np.pi*(xx+yy)/(24*np.sqrt(2)))
    calibration_result=calibration(config,blank,printed,carrier)
    process=processor_cache()
    rows=[]
    for case,(offsets,w) in CASES.items():
        for phi in PHASES:
            coeff=[np.exp(1j*np.deg2rad(phi+a)) if a is not None else None for a in offsets]
            if coeff[1] is None:
                coeff[1]=(1-w)*coeff[0]+w*coeff[2]
            frames=[simulate(chart,v,carrier) for chart,v in zip((blank,printed,blank),coeff)]
            matched_blank=simulate(blank,coeff[1],carrier)
            times=(0.,float(w),1.)
            triple=bracket.analyse(frames,times,config,blank,process)
            measured=triple["panels"][0]
            matched=meter.measure((frames[1],matched_blank),config,blank,process)["panels"][0]
            require(measured["status"]==matched["status"]=="measured","Invalid simulated registration")
            rows.append(dict(case=case,base_phase=phi,times=times,measured=measured,matched=matched["channels"]))
            if case=="slow_rotation" and phi==0:
                fixture=OUT/"synthetic"
                fixture.mkdir(parents=True,exist_ok=True)
                for im,name in zip(frames,("before","printed","after")):
                    path=fixture/(name+".png")
                    if path.exists():
                        require(np.array_equal(meter.read_rgb(path),im),"Synthetic fixture changed")
                    else:
                        Image.fromarray(im).save(path)
        print("Completed",case,flush=True)
    stats={key:summary([r for r in rows if r["case"]==key]) for key in CASES}
    require(stats["stable"]["estimates"]["interpolated_blank"]["max_error"]<1e-6,"Stable bracket differs from original")
    result=dict(origin="synthetic",physical_target_pairs=0,protocol_sha256=digest(protocol),
                calibration=calibration_result,rows=rows,summary=stats)
    write_json(OUT/"drift.json",result)
    for case,v in stats.items():
        print(case,v["estimates"]["first_blank"],v["estimates"]["interpolated_blank"],v["diagnostic"])


if __name__=="__main__":
    main()
