"""Development test of ring-only frequency estimation and the global-print ambiguity."""
import json
from pathlib import Path

from PIL import Image
import cv2
import numpy as np
import torch

from fetch_paired_moire import digest, pin, write_json
from paper_v3 import measure_capture_pair as meter
from paper_v3.experiments import exp16_periodic_ablation as real
from paper_v3.experiments import exp17_capture_calibration as chart
from paper_v3.src import stationary_ring


OUT = meter.ROOT/"paper_v3/results/exp19"


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config, blank = meter.load_chart()
    printed = meter.read_rgb(meter.TARGET/"with_print.png")
    development = meter.ROOT/"paper_v3/results/exp18/pilot.json"
    old = json.loads(development.read_bytes())
    audit18 = json.loads((development.parent/"verification.json").read_bytes())
    real.require(audit18["pilot_sha256"] == digest(development), "Changed real-development controls")
    real.projection.verify()
    cases = [(1, "global", p) for p in range(0,360,45)] + [(1, "local", p) for p in (0,90,180,270)]
    cases += [(2,"global",p) for p in (15,105,195,285)]
    paths = (Path(__file__),Path(stationary_ring.__file__),Path(meter.__file__),real.PROTOCOL,
             meter.TARGET/"target.json",development,meter.ROOT/"paper_v3/src/outer_periodic.py",meter.PERIODIC)
    protocol = OUT/"protocol.json"
    pin(protocol,dict(scope="Post-Exp18 development. No physical chart pairs.",cases=cases,
        design="Estimate a stationary rank-two RGB carrier from the outer ring alone. Require prediction "
               "of each sector by the other three, then use the ring fit; otherwise fall back to original.",
        extra_controls="All clean/distinct panels; one global printed carrier with identical pixels to noise; "
                       "all 40 old Exp16/18 real center crops, original filter and input. No exclusions.",
        files={p.relative_to(meter.ROOT).as_posix():digest(p) for p in paths}))
    routes = []
    def process(tile):
        out,route,n = stationary_ring.predict(tile.astype(np.float32)/255, device)
        routes.append(route)
        return out*255,n
    controls = {}
    for name, images in (("clean",(printed,blank)),("distinct",tuple(meter.read_rgb(chart.DATA/f"distinct_{k}.png")
                                                                     for k in ("printed","blank")))):
        controls[name] = meter.measure(images,config,blank,process)
        real.require(controls[name]["measured_panels"] == 6, "Missing control panel")
    rows = []
    yy,xx = np.ogrid[:blank.shape[0],:blank.shape[1]]
    for panel_idx, support, degrees in cases:
        p = config["panels"][panel_idx]
        theta = np.deg2rad(p["wavevector_degrees"])
        angle = (xx*np.cos(theta)+yy*np.sin(theta))*(2*np.pi/p["period_px"])+np.deg2rad(degrees)
        wave = np.cos(angle)[...,None]*[13,-8,-5]+np.sin(angle)[...,None]*[-2,10,-8]
        if support == "local":
            x,y,x1,y1=p["box_xyxy"]
            mask = np.zeros(blank.shape[:2],np.float32)
            mask[y:y1,x:x1] = 1
            wave *= cv2.GaussianBlur(mask,(0,0),6)[...,None]
        pair = tuple(np.clip(np.rint(im.astype(float)+wave),0,255).astype(np.uint8) for im in (printed,blank))
        row, = meter.measure(pair, {**config,"panels":[p]},blank,process)["panels"]
        real.require(row["status"]=="measured","Missing phase panel")
        rows.append(dict(panel=panel_idx+1,support=support,phase_deg=degrees,route=routes[-2:],measurement=row))
    # Exactly the same observation may be intended print. Here the goal is to keep it.
    identical = meter.read_rgb(chart.DATA/"distinct_blank.png")
    tile = identical[478:990,1158:1670]
    out, route, n = stationary_ring.predict(tile.astype(np.float32)/255,device)
    bg = blank[478:990,1158:1670].astype(float)
    center = np.s_[128:384,128:384]
    source = (tile-bg)[center]
    coefficient = float(np.sum(source*(out*255-bg)[center])/np.sum(source**2))
    ambiguity = dict(route=route, accepted=n, amplitude_remaining_if_intentional=coefficient,
        target_a="Keep the global designed RGB wave",target_b="Remove the same wave as interference",
        input_sha256=digest(chart.DATA/"distinct_blank.png"),native_context_xyxy=[1158,478,1670,990])
    print("Completed chart and identical-observation control",flush=True)
    baseline={(r["dataset"],r["identity"]):r for r in old["rows"]}
    real_rows=[]
    for cap in json.loads(real.PROTOCOL.read_bytes())["captures"]:
        previous=baseline[cap["dataset"],cap["identity"]]
        obs,ref=real.audit.decode(cap)
        box=cap["boxes"]["center"]
        x,y,x1,y1=box
        tile,_=real.audit.context.surrounding_crop(obs,box)
        out,route,n=stationary_ring.predict(tile,device)
        clean=ref[y:y1,x:x1]
        score=real.audit.measure(out[128:384,128:384],clean,real.audit.dcid.reference_masks(clean))
        scores=dict(previous["views"][0]["scores"],stationary=score)
        if route=="original":
            real.require(all((v is None and scores["original"][k] is None) or
                (v is not None and abs(v-scores["original"][k])<1e-6) for k,v in score.items()),"Fallback replay differs")
        real_rows.append(dict(dataset=cap["dataset"],identity=cap["identity"],family=cap["family"],group=cap["group"],
                              route=route,components=n,views=[dict(label="center",scores=scores)]))
    stats={}
    for domain in ("dcid","vdmoire"):
        data=[r for r in real_rows if r["dataset"]==domain]
        stats[domain]={m:real.audit.pooled(data,m,("input","original","outer","stationary"),
                       (("stationary","input"),("stationary","original"))) for m in ("psnr","texture_psnr","ssim")}
        stats[domain]["outer_route_count"]=sum(r["route"]=="ring" for r in data)
        print(domain,stats[domain]["outer_route_count"],stats[domain]["psnr"]["differences"])
    result=dict(protocol_sha256=digest(protocol),device=device,controls=controls,phase=rows,
                ambiguity=ambiguity,real_development=stats,rows=real_rows)
    real.check_finite(result)
    write_json(OUT/"pilot.json",result)


if __name__=="__main__":
    run()
