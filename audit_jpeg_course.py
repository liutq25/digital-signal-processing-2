"""Cross-check the previous investigation, retained images and release weights."""
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
from PIL import Image
from pathlib import Path
import torch

from benchmark_refined import digest, metrics, resize
from evaluate_jpeg_course import EVAL, SITE, SOURCES, freeze
from jpeg_restoration import RUN, ROOT, features, load_model, predict, tensor_features
from joint_spectral import estimate_interference_joint
from review_scene_transfer import SCENES, jpeg_round_trip
from train_jpeg_course import observe, write_json


def main():
    protocol = freeze()
    winner = protocol["cnn"]
    model = load_model(winner)
    data = []
    for index, name in enumerate(SCENES):
        clean = resize(SITE/"skimage/data"/name)
        previous = json.loads((ROOT/"results/transfer_review"/(Path(name).stem+".json")).read_text())
        obs, _ = observe(clean,previous["seed"],index,0,True)
        decoded = jpeg_round_trip(obs)
        filtered, _ = estimate_interference_joint(decoded)
        restored = predict(model, tensor_features(features(decoded,filtered)), winner)
        old = next(r for r in previous["rows"] if r["condition"]=="jpeg75_stripes")
        assert metrics(decoded,clean) == old["input"]
        data.append(dict(image=name,new=metrics(restored,clean), old_course=old["backends"]["course"]["v3"],
                         old_drunet=old["backends"]["drunet"]["v3"]))
    json_result = dict(previous_4=data, previous_means={k:float(np.mean([r[k]["psnr"] for r in data]))
                       for k in ["new","old_course","old_drunet"]})
    # Repeat the direct JPEG file path for all 6 saved panels; compare quantized and float outputs.
    from jpeg_decode import read_observation
    from train_jpeg_course import encode
    maximum_pixel_diff = 0
    color_rows = []
    for index,source in enumerate(SOURCES):
        clean=resize(SITE/source)
        folder = EVAL/Path(source).stem
        row=json.loads((EVAL/f"scene_{index}_0.json").read_text())["jpeg"][0]
        obs,_=observe(clean,row["seed"],index,0,True)
        decoded,bitstream=encode(obs,row["quality"],row["subsampling"])
        assert (folder/"input.jpg").read_bytes()==bitstream
        file_decoded=read_observation(folder/"input.jpg")
        np.testing.assert_array_equal(decoded,file_decoded)
        filtered,_=estimate_interference_joint(file_decoded)
        output=predict(model,tensor_features(features(file_decoded,filtered)),winner)
        assert metrics(output,clean)==row["metrics"][winner]
        with Image.open(folder/"new.png") as stream:
            actual=np.asarray(stream,dtype=int)
        maximum_pixel_diff=max(maximum_pixel_diff,int(np.abs(actual-np.rint(255*output)).max()))
        def display_pixels(name):
            with Image.open(folder/name) as image:
                return np.asarray(image,dtype=np.float64)
        ref=display_pixels("reference.png")
        color=dict(image=Path(source).stem)
        for method,filename in (("original_course","v3_course.png"),("adapted","new.png")):
            error=display_pixels(filename)-ref
            y=error@np.array([.299,.587,.114])
            c=np.stack([.564*(error[:,:,2]-y),.713*(error[:,:,0]-y)],axis=-1)
            color[method]=dict(y_rmse=float(np.sqrt(np.mean(y*y))),cbcr_rmse=float(np.sqrt(np.mean(c*c))))
        color_rows.append(color)
    assert maximum_pixel_diff==0
    for name,expected in protocol["models"].items():
        assert digest(RUN/(name+".pt")) == expected
    json_result.update(passed=True, checked_float_outputs=6, max_png_level_error=maximum_pixel_diff,
                       model_parameters=sum(p.numel() for p in model.parameters()),
                       color_fixed_six_q55_sigma25=dict(quantized_display_255=True,rows=color_rows,means={
                           k:{component:float(np.mean([r[k][component] for r in color_rows]))
                              for component in ("y_rmse","cbcr_rmse")} for k in ("original_course","adapted")}))
    write_json(EVAL/"release_check.json",json_result)
    print(json_result["previous_means"], "PNG error", maximum_pixel_diff)


if __name__=="__main__":
    torch.set_num_threads(4)
    main()
