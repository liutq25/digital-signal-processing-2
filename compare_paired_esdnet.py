"""Post-hoc supervised reference on the already selected UHDM crops, using the authors' ESDNet."""
from pathlib import Path
import json
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from threadpoolctl import threadpool_limits

from evaluate_paired_moire import OUT, lock_evaluation, read_pair
from fetch_paired_moire import DATA, ROOT, digest, pin, write_json
from restore_photo import render_srgb
from review_ui_moire import pixels, reference_scores


PUBLIC = ROOT/"third_party/esdnet"
RESULT = OUT/"esdnet_reference"


def display_case(key, pair, row, external):
    frame, profile, truth, _ = read_pair(pair)
    observed = render_srgb(Image.fromarray(pixels(frame)),profile)
    with Image.open(OUT/"uhdm"/key/"screen_srgb.png") as im:
        course = im.copy()
    with Image.open(RESULT/key/"restored_srgb.png") as im:
        public = im.copy()
    panel = Image.new("RGB",(1164,387),"#fafaf9")
    draw = ImageDraw.Draw(panel)
    title = ImageFont.truetype("msyhbd.ttc",22)
    font = ImageFont.truetype("msyh.ttc",16)
    draw.text((16,10),f"实拍 UHDM {key}　课程分支增益居中的样本",font=title,fill="#192b38")
    draw.text((16,44),"同一中心细节的 272 × 272 原生像素。PSNR 按完整 1024 × 1024 裁块计算。",font=font,fill="#364b57")
    items = [(f"输入  {row['input']['psnr']:.2f} dB", observed),
             (f"课程局部频谱 + CNN  {row['screen']['psnr']:.2f} dB",course),
             (f"外部 ESDNet  {external['psnr']:.2f} dB",public),("配对参考",Image.fromarray(pixels(truth)))]
    x, y = (observed.width-272)//2, (observed.height-272)//2
    for j,(label,im) in enumerate(items):
        left = 16+j*286
        panel.paste(im.crop((x,y,x+272,y+272)),(left,79))
        draw.text((left,357),label,font=font,fill="#192b38")
    panel.save(RESULT/"median_case.png")


def main():
    source = json.loads((PUBLIC/"sources.json").read_bytes())
    for name, info in source["files"].items():
        if digest(PUBLIC/name) != info["sha256"]:
            raise ValueError(f"External model file differs: {name}")
    from third_party.esdnet.nets import my_model
    config = dict(en_feature_num=48, en_inter_num=32, de_feature_num=64, de_inter_num=32, sam_number=1)
    model = my_model(**config).eval()
    state = torch.load(PUBLIC/"uhdm_checkpoint.pth",map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    model.to(memory_format=torch.channels_last)
    folder = DATA/"uhdm"
    manifest = json.loads((folder/"manifest.json").read_bytes())
    ids = json.loads((folder/"selection.json").read_bytes())["ids"]
    rule = dict(design="Exploratory comparator introduced after the frozen course evaluation on UHDM. Same 30 pairs, same native center crops and same RGB scoring. No tuning or retraining.",
        dataset="Authors' official UHDM-supervised ESDNet, standard width, one SAM. Training data and capacity differ from the course CNN.",
        source_sha256=digest(PUBLIC/"sources.json"), course_evaluation_lock_sha256=lock_evaluation(),
        scoring_code_sha256=digest(Path(__file__)), manifest_sha256=digest(folder/"manifest.json"), ids=ids,
        model=config, parameters=sum(v.numel() for v in model.parameters()), torch=torch.__version__,
        inference="One FP32 CPU forward per observed crop, channels_last, no test-time augmentation; use the full-resolution first output. All crops are divisible by 32.")
    pin(RESULT/"protocol.json", rule)
    signature = digest(RESULT/"protocol.json")
    rows = {}
    with torch.inference_mode():
        for i,key in enumerate(ids,1):
            dest = RESULT/key
            dest.mkdir(parents=True, exist_ok=True)
            path, image_path = dest/"scores.json", dest/"restored_srgb.png"
            if path.exists():
                row = json.loads(path.read_bytes())
                if row["protocol_sha256"] != signature or row["png_sha256"] != digest(image_path):
                    raise ValueError("Previously scored reference case differs")
            else:
                frame, profile, truth, box = read_pair(manifest["pairs"][key])
                if frame.shape != (1024,1024,3):
                    raise ValueError("UHDM crop validation failed")
                tensor = torch.from_numpy(frame).permute(2,0,1).unsqueeze(0).contiguous(memory_format=torch.channels_last)
                pred = model(tensor)[0][0].permute(1,2,0).numpy()
                if pred.shape != frame.shape or not np.isfinite(pred).all():
                    raise ValueError("Non-finite or unexpected ESDNet output")
                srgb = render_srgb(Image.fromarray(pixels(pred)),profile)
                srgb.save(image_path)
                row = dict(id=key, protocol_sha256=signature, crop=list(box), png_sha256=digest(image_path),
                           scores=reference_scores(np.asarray(srgb),truth))
                with Image.open(image_path) as saved:
                    error = np.asarray(saved).astype(np.float64)-pixels(truth)
                    actual = 10*np.log10(255**2/np.mean(error**2))
                if abs(actual-row["scores"]["psnr"]) > .0001:
                    raise ValueError("ESDNet saved raster differs from scored raster")
                write_json(path,row)
                print(f"ESDNet {i}/{len(ids)} ({key})",flush=True)
            rows[key] = row["scores"]
    original = {key:json.loads((OUT/"uhdm"/key/"scores.json").read_bytes())["scores"] for key in ids}
    resamples = np.random.default_rng(511).integers(0,len(ids),size=(10000,len(ids)))
    contrasts = {}
    for other in ("input","screen","standalone","previous_global"):
        stats = {}
        for metric in ("psnr","ssim"):
            delta = np.array([rows[key][metric]-original[key][other][metric] for key in ids])
            stats[metric] = dict(mean=float(delta.mean()),ci95=np.quantile(delta[resamples].mean(axis=1),[.025,.975]).tolist(),
                                 better=int((delta>0).sum()), tied=int((delta==0).sum()), worse=int((delta<0).sum()))
        contrasts[other] = stats
    means = {metric:float(np.mean([v[metric] for v in rows.values()])) for metric in ("psnr","ssim")}
    ordered = sorted(ids,key=lambda key:(original[key]["screen"]["psnr"]-original[key]["input"]["psnr"],key))
    median = ordered[(len(ids)-1)//2]
    display_case(median,manifest["pairs"][median],original[median],rows[median])
    write_json(RESULT/"summary.json",dict(protocol_sha256=signature,n=len(rows),means=means,contrasts=contrasts,
        figure_id=median,rows=rows))


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=1,user_api="blas"):
        main()
