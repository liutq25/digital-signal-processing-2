"""Use unprinted side strips visible at the printed exposure to check bracket stability."""
import argparse
import json
from pathlib import Path

import numpy as np
from paper_v3 import measure_capture_pair as meter
from fetch_paired_moire import digest, write_json


def side_coefficient(images, transforms, panel, weight, side):
    x,y,x1,y1=panel["box_xyxy"]
    xlo,xhi=(x-80,x-16) if side=="left" else (x1+16,x1+80)
    yy,xx=np.mgrid[y+20:y1-20,xlo:xhi]
    points=np.stack((xx,yy),axis=-1)
    samples=[]
    valid=np.ones(xx.shape,dtype=bool)
    for im,h in zip(images,transforms,strict=True):
        maps=meter.project(points,h)
        valid &= (maps[...,0]>=1)&(maps[...,0]<im.shape[1]-2)&(maps[...,1]>=1)&(maps[...,1]<im.shape[0]-2)
        # Remap RGB8 first to float so a fixed strip is sampled in every exposure.
        # Limit conversion to a local box, particularly for full-resolution phone photos.
        left,top=np.maximum(np.floor(maps.min(axis=(0,1))).astype(int)-1,0)
        right,bottom=np.minimum(np.ceil(maps.max(axis=(0,1))).astype(int)+2,(im.shape[1],im.shape[0]))
        if left>=right or top>=bottom:
            return None
        region=im[top:bottom,left:right]
        crop_maps=np.ascontiguousarray(maps-[left,top],dtype=np.float32)
        values=meter.sample(region,crop_maps)
        valid &= np.all((values>5)&(values<250),axis=2)
        samples.append(values)
    if valid.sum()<1024:
        return None
    delta=samples[1] - ((1-weight)*samples[0]+weight*samples[2])
    theta=np.deg2rad(panel["wavevector_degrees"])
    phase=2*np.pi*((xx[valid]-x+0.5)*np.cos(theta)+(yy[valid]-y+0.5)*np.sin(theta))/panel["period_px"]
    design=np.column_stack((np.ones(valid.sum()),(xx[valid]-xx.mean())/100,(yy[valid]-yy.mean())/100,
                            np.cos(phase),np.sin(phase)))
    coef=np.linalg.lstsq(design,delta[valid],rcond=None)[0]
    return coef[-2]-1j*coef[-1],int(valid.sum())


def check(images,config,measurement):
    transforms=[meter.register(im,config)[0] for im in images]
    rows=[]
    for p,measured in zip(config["panels"],measurement["panels"],strict=True):
        if p["label"]!=measured["label"]:
            raise ValueError("Unexpected panel order")
        row=dict(label=p["label"],status=measured["status"])
        rows.append(row)
        if measured["status"]!="measured" or not measured["channels"]:
            continue
        sides=[side_coefficient(images,transforms,p,measurement["interpolation_weight"],direction)
               for direction in ("left","right")]
        if any(s is None for s in sides):
            row["status"]="insufficient_side_support"
            continue
        row["side_pixels"]=[s[1] for s in sides]
        channels={}
        for j,color in enumerate("RGB"):
            if color not in measured["channels"]:
                continue
            c=measured["channels"][color]
            denom=c["estimates"]["interpolated_blank"]["raw_peak"]
            if denom<2:
                channels[color]=dict(status="weak_print")
                continue
            left,right=sides[0][0][j],sides[1][0][j]
            difference=float(abs(left-right)/max(abs(left),abs(right),1e-9))
            ratios=[float(abs(val)/denom) for val in (left,right)]
            shared_change=min(ratios)>0.10 and difference<=0.5
            endpoint=color in measured["drift_flagged_channels"]
            channels[color]=dict(status="measured",side_relative_change=ratios,relative_disagreement=difference,
                side_flag=shared_change,endpoint_flag=endpoint,combined_flag=endpoint or shared_change)
        row["channels"]=channels
    return rows


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bracket",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    if args.out.suffix.lower()!=".json" or args.out.exists() or args.out.with_suffix(".tmp").exists():
        cli.error("Choose a new .json result path")
    record=json.loads(args.bracket.read_bytes())
    from paper_v3 import measure_capture_bracket as bracket
    if record["order"]!=["blank_before","printed","blank_after"] or record["measurement_sha256"]!=digest(Path(bracket.__file__)):
        raise ValueError("Unsupported bracket record")
    if record["target_sha256"]!=digest(meter.TARGET/"target.json") or record["pair_meter_sha256"]!=digest(Path(meter.__file__)):
        raise ValueError("Chart or registration changed")
    paths=list(map(Path,record["source_paths"]))
    if [digest(p) for p in paths]!=record["source_sha256"]:
        raise ValueError("An exposure changed since scoring")
    config,_=meter.load_chart()
    meter.cv2.setNumThreads(1)
    rows=check([meter.read_rgb(p) for p in paths],config,record)
    write_json(args.out,dict(bracket_sha256=digest(args.bracket),check_sha256=digest(Path(__file__)),
        origin=record["origin"],setup=record["setup"],rows=rows,
        scope="Positive flags indicate potential contamination. A negative flag does not certify stability."))
    print(args.out)


if __name__=="__main__":
    main()
