"""Test same-exposure side-strip diagnostics on new phases and a panel-local negative control."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from fetch_paired_moire import digest, pin, write_json
from paper_v3 import check_capture_drift as spatial
from paper_v3 import measure_capture_bracket as bracket
from paper_v3.experiments import exp20_bracket_drift as previous

meter=previous.meter
OUT=meter.ROOT/"paper_v3/results/exp21"
PHASES=[30,120,210,300]
SCHEDULES={"stable":[0,0,0],"rotation":[-90,0,90],"middle_only":[0,90,0]}


def tally(rows):
    counted={}
    for label in ("endpoint_flag","side_flag","combined_flag"):
        counts=dict(true_positive=0,false_positive=0,true_negative=0,false_negative=0,missing=0)
        for row in rows:
            for c in row["channels"].values():
                if c["error"] is None or label not in c:
                    counts["missing"]+=1
                    continue
                error=c["error"]>0.10
                warning=c[label]
                if warning:
                    counts["true_positive" if error else "false_positive"]+=1
                else:
                    counts["false_negative" if error else "true_negative"]+=1
        counted[label]=counts
    return counted


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    protocol=OUT/"protocol.json"
    files=(Path(__file__),Path(spatial.__file__),Path(bracket.__file__),Path(meter.__file__),
           Path(previous.__file__),previous.OUT/"drift.json",meter.TARGET/"target.json",meter.PERIODIC)
    pin(protocol,dict(scope="Post-Exp20 diagnostic on the same red/green panel and four different base phases.",
        phases_deg=PHASES,schedules=SCHEDULES,extent=["whole_chart","panel_only"],
        definition="Endpoint flag as Exp20. Side flag requires both registered strips to show a raw "
            "middle-minus-interpolated-blank carrier >10% of panel print, with relative complex disagreement <=0.5. "
            "Combine by OR. Report all channels; a negative flag cannot certify stability.",
        target="Absolute error in measured Exp9 retention >0.10 versus generating same-time blank. "
               "Also report exactly preserved print with removed nuisance as privileged 100% target.",
        files={p.relative_to(meter.ROOT).as_posix():digest(p) for p in files}))
    config,blank=meter.load_chart()
    printed=meter.read_rgb(meter.TARGET/"with_print.png")
    panel=config["panels"][1]
    config={**config,"panels":[panel]}
    yy,xx=np.ogrid[:blank.shape[0],:blank.shape[1]]
    carrier=np.exp(2j*np.pi*(xx+yy)/(24*np.sqrt(2)))
    mask=np.zeros(blank.shape[:2],np.float32)
    x,y,x1,y1=panel["box_xyxy"]
    mask[y:y1,x:x1]=1
    # Strictly compact support: the spatial null really has identical side strips across exposures.
    process=previous.processor_cache()
    rows=[]
    for extent,wave in (("whole_chart",carrier),("panel_only",carrier*mask)):
        for mode,deltas in SCHEDULES.items():
            for phi in PHASES:
                coefs=np.exp(1j*np.deg2rad(np.add(phi,deltas)))
                im=[previous.simulate(chart,v,wave) for chart,v in zip((blank,printed,blank),coefs)]
                mid_blank=previous.simulate(blank,coefs[1],wave)
                for exposure in (*im,mid_blank):
                    h,_,_=meter.register(exposure,config)
                    previous.require(np.allclose(h,np.eye(3),rtol=0,atol=1e-5),"Calibrated native geometry changed")
                measure=bracket.analyse(im,[0,1,2],config,blank,process)
                matched=meter.measure((im[1],mid_blank),config,blank,process)["panels"][0]
                signals=spatial.check(im,config,measure)[0]
                previous.require(matched["status"]==signals["status"]=="measured","Missing valid synthetic scores")
                row=measure["panels"][0]
                channels={}
                for color,c in row["channels"].items():
                    estimate=c["estimates"]["interpolated_blank"]
                    value=estimate["retention"]
                    target=matched["channels"][color]["amplitude_ratio"]
                    # A privileged operator maps both blanks exactly to the clean blank and leaves the
                    # designed printed wave intact. Its numerator is the clean source coefficient.
                    channels[color]=dict(**signals["channels"][color],error=abs(value-target) if value is not None else None,
                        measured_retention=value,matched_retention=target,raw_bracket_peak=estimate["raw_peak"],
                        raw_matched_peak=matched["channels"][color]["raw_peak"])
                rows.append(dict(extent=extent,mode=mode,phase_deg=phi,channels=channels))
        print("Completed side controls:",extent,flush=True)
    # The privileged control uses each actual common mask to account for quantization and geometry.
    # In these pixel-aligned fixtures all marker-derived supports match those of the chart.
    base=meter.measure((printed,blank),config,blank,lambda im:(im,0))["panels"][0]["channels"]
    for row in rows:
        for k,c in row["channels"].items():
            c["ideal_operator_error"]=(abs(base[k]["raw_peak"]/c["raw_bracket_peak"]-
                                          base[k]["raw_peak"]/c["raw_matched_peak"])
                                      if min(c["raw_bracket_peak"],c["raw_matched_peak"])>=2 else None)
    summary={}
    for extent in ("whole_chart","panel_only"):
        for mode in SCHEDULES:
            subset=[r for r in rows if r["extent"]==extent and r["mode"]==mode]
            summary[extent+"_"+mode]=tally(subset)
    result=dict(protocol_sha256=digest(protocol),origin="synthetic",physical_target_pairs=0,rows=rows,summary=summary,
                ideal_operator_assumption="Exact clean print and same geometry; intrinsic true retention is 1.")
    write_json(OUT/"side_check.json",result)
    print(json.dumps({k:v["combined_flag"] for k,v in summary.items()}))


if __name__=="__main__":
    main()
