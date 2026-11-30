"""Compare the frozen public and course models on the two previously specified UI details."""
from pathlib import Path
import json
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from threadpoolctl import threadpool_limits

from compare_paired_esdnet import PUBLIC, RESULT
from evaluate_paired_moire import OUT, ROOT, lock_evaluation, pixels, render_srgb
from fetch_paired_moire import digest, write_json
from restore_photo import read_photo, restore_screen_moire
from review_ui_moire import detrend_planes, gradients
from screen_moire import OPPONENT
from third_party.esdnet.nets import my_model


def context_interval(start, end, limit):
    length = ((end-start+31)//32)*32
    origin = max(0,min(start-(length-(end-start))//2,limit-length))
    if length > limit:
        raise ValueError("Source detail cannot be expanded to the model stride")
    return origin,origin+length


def intersections(boxes, detail):
    x0,y0,x1,y1 = detail
    out = []
    for a,b,c,d in boxes:
        left,top = max(a,x0),max(b,y0)
        right,bottom = min(c,x1),min(d,y1)
        if min(right-left,bottom-top) >= 16:
            out.append((left-x0,top-y0,right-x0,bottom-y0))
    return out


def measure(observed, image, flats, texts):
    energy = 0.
    count = 0
    for x,y,r,b in flats:
        patch = image[y:b,x:r].astype(np.float32)
        chroma = detrend_planes(cv2.transform(patch,OPPONENT))[:,:,1:]
        energy += np.sum(chroma**2)
        count += chroma.size
    before = after = 0.
    for x,y,r,b in texts:
        orig = gradients(observed[y:b,x:r])
        out = gradients(image[y:b,x:r])
        mask = orig >= 12
        before += float(orig[mask].sum(dtype=np.float64))
        after += float(out[mask].sum(dtype=np.float64))
    if not count or not before:
        raise ValueError("Previously specified detail does not include flat background and text edges")
    shift = np.mean(image.astype(float)-observed,axis=(0,1))
    return dict(flat_opponent_rms=float(np.sqrt(energy/count)), input_edge_gradient_ratio=after/before,
                mean_rgb_shift=shift.tolist())


def main():
    release = json.loads((RESULT/"protocol.json").read_bytes())
    sources = json.loads((PUBLIC/"sources.json").read_bytes())
    if (digest(PUBLIC/"sources.json") != release["source_sha256"]
            or any(digest(PUBLIC/name)!=v["sha256"] for name,v in sources["files"].items())
            or lock_evaluation()!=release["course_evaluation_lock_sha256"]):
        raise ValueError("Model or code changed")
    model = my_model(**release["model"]).eval()
    model.load_state_dict(torch.load(PUBLIC/"uhdm_checkpoint.pth",map_location="cpu",weights_only=True),strict=True)
    model.to(memory_format=torch.channels_last)
    dest = OUT/"user_captures"
    areas = ROOT/"results/photo_cases/ui_moire/protocol.json"
    cases = json.loads(areas.read_bytes())["cases"]
    rows = {}
    panel = Image.new("RGB",(1066,603),"#fafaf9")
    draw = ImageDraw.Draw(panel)
    title, label = ImageFont.truetype("msyhbd.ttc",23), ImageFont.truetype("msyh.ttc",16)
    draw.text((16,10),"两张课堂拍屏的同位置文字细节",font=title,fill="#192b38")
    draw.text((16,47),"原尺寸显示。两张照片都缺少同机位的干净参考。",font=label,fill="#364b57")
    names = {"sql":"SQL 界面","explorer":"文件列表"}
    for i,(key,spec) in enumerate(cases.items()):
        source = ROOT/"results/photo_cases/inputs"/spec["source"]
        if digest(source) != spec["sha256"]:
            raise ValueError("Capture changed")
        photo,profile,_ = read_photo(source,allow_png=True)
        x,y,r,b = detail = spec["detail"]
        a,c = context_interval(x,r,photo.width)
        d,e = context_interval(y,b,photo.height)
        frame = np.asarray(photo.crop((a,d,c,e)),np.float32)/255
        course,_ = restore_screen_moire(frame)
        tensor = torch.from_numpy(frame).permute(2,0,1).unsqueeze(0).contiguous(memory_format=torch.channels_last)
        external = model(tensor)[0][0].permute(1,2,0).numpy()
        flats, texts = (intersections(spec[k],detail) for k in ("flat","text"))
        scene = dest/key
        scene.mkdir(parents=True,exist_ok=True)
        images = {}
        for method,arr in (("input",frame),("screen",course),("esdnet",external)):
            cut = arr[y-d:b-d,x-a:r-a]
            img = render_srgb(Image.fromarray(pixels(cut)),profile)
            img.save(scene/(method+".png"))
            images[method] = np.asarray(img)
        measures = {k:measure(images["input"],v,flats,texts) for k,v in images.items()}
        # Center the native detail on the first prespecified text box visible in this crop.
        x0,y0,x1,y1 = texts[0]
        left = max(0,min((x0+x1)//2-165,r-x-330))
        top = max(0,min((y0+y1)//2-101,b-y-202))
        example = (left,top,left+330,top+202)
        yy = 80+i*260
        for j,(method,t) in enumerate((("input","拍摄原图"),("screen","课程局部频谱 + CNN"),("esdnet","外部 ESDNet"))):
            xx = 16+349*j
            draw.text((xx,yy),names[key]+"  ·  "+t,font=label,fill="#192b38")
            panel.paste(Image.fromarray(images[method]).crop(example),(xx,yy+31))
        rows[key] = dict(input_sha256=spec["sha256"],context=[a,d,c,e],detail=detail,flat_boxes_local=flats,
            text_boxes_local=texts,figure_box_local=list(example),measurements=measures,
            outputs_sha256={k:digest(scene/(k+".png")) for k in images})
    panel.save(dest/"comparison.png")
    write_json(dest/"summary.json",dict(purpose="Exploratory unpaired comparison on earlier visible user captures. "
        "Matched native context expanded to multiples of 32, scored only on the prior UI protocol detail. "
        "Background and text metrics use intersections with the original prespecified boxes in displayed sRGB.",
        original_protocol_sha256=digest(areas),esdnet_protocol_sha256=digest(RESULT/"protocol.json"),
        code_sha256=digest(Path(__file__)),rows=rows))


if __name__ == "__main__":
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with torch.inference_mode(), threadpool_limits(limits=1,user_api="blas"):
        main()
