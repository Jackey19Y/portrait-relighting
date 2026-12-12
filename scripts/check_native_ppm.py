"""Re-render PPM 71 from original pixels using cached geometry at -60/+25."""
from scripts.run_ppm_pilot import OUT, CFG, photo, json, yaml, recognizer, cheek_luminance
from scripts.run_stage1 import generate
from src.curve_light import render_curve, native_result
from PIL import Image
import numpy as np
import cv2


def main():
    folder = OUT/'native71'
    folder.mkdir(exist_ok=True)
    case = json.loads((OUT/'manifest.json').read_text())['cases']['71']
    src = photo(71).crop(case['crop'])
    original = folder/'input.png'
    src.save(original)
    cfg = yaml.safe_load(CFG.read_text())
    generate(src,folder,cfg,geometry_dir=OUT/'71/geo',azimuth=-60,elevation=25)
    render_curve(folder,cfg)
    result = native_result(original,folder)
    rec = recognizer()
    ref = Image.open(OUT/'71/input.png').convert('RGBA')
    for path in [original,folder/'relit_clean.png',result]:
        img = Image.open(path)
        small = img.resize(ref.size,Image.Resampling.LANCZOS)
        print(path,img.size,cheek_luminance(small,case['roi'])[2],rec.compare(ref,small))
    render_curve(folder,cfg,0)
    np.testing.assert_array_equal(src, Image.open(native_result(original,folder)))
    render_curve(folder,cfg)
    native_result(original,folder)


if __name__=='__main__':
    main()
