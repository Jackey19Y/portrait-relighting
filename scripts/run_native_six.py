"""Six fixed PPM portraits, one light per original-resolution crop."""
import csv
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import yaml
from scripts.run_ppm_pilot import OUT, CFG, photo, recognizer, cheek_luminance, save_panel, sha256
from scripts.run_stage1 import generate
from src.curve_light import render_curve, native_result

LIGHTS = {'71':-60,'87':45,'88':55,'45':-40,'51':60,'04':-50}
DEST = Path('高清换光六图')
WORK = OUT/'native_six'


def texture(im):
    gray = np.log1p(np.asarray(im.convert('L'),np.float32))
    return gray-cv2.GaussianBlur(gray,(0,0),1.5)


def main():
    cfg = yaml.safe_load(CFG.read_text())
    cases = json.loads((OUT/'manifest.json').read_text())['cases']
    rec = recognizer()
    DEST.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    plan = dict(azimuth=LIGHTS,elevation=25,amount=1,config=cfg,
                cases={k:cases[k] for k in LIGHTS})
    (DEST/'manifest.json').write_text(json.dumps(plan,indent=2))
    panels,details = [],[]
    with (DEST/'逐图数据.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('编号 方位角 俯仰角 宽 高 输入左颊 输入右颊 输入D 输出左颊 输出右颊 输出D 方向 SFace 眼周高频相关系数 纹理模式 提示'.split())
        for who,az in LIGHTS.items():
            folder = WORK/who
            folder.mkdir(exist_ok=True)
            case = cases[who]
            assert sha256(OUT/who/'input.png')==case['sha']
            src = photo(int(who)).crop(case['crop'])
            original = DEST/f'{who}_原图.png'
            src.save(original)
            generate(src,folder,cfg,geometry_dir=OUT/who/'geo',azimuth=az,elevation=25)
            note = render_curve(folder,cfg,1.)
            path = DEST/f'{who}_换光_{az:+}度.png'
            shutil.copyfile(native_result(original,folder),path)
            result = Image.open(path).convert('RGB')
            size = result.size
            before = ImageOps.fit(src,size,Image.Resampling.LANCZOS) if src.size!=size else src
            ref,small = [p.resize((512,768),Image.Resampling.LANCZOS) for p in (before,result)]
            np.testing.assert_array_equal(ref,Image.open(OUT/who/'input.png'))
            a,b = [cheek_luminance(p,case['roi']) for p in (ref,small)]
            sim = rec.compare(ref.convert('RGBA'),small)
            side = '不明确' if abs(b[2])<.05 else '正确' if b[2]*az<0 else '反向'
            face = max(rec.detect(ref)[1],key=lambda v:v[2]*v[3])
            cx,cy = face[4:8].reshape(2,2).mean(0)*size[0]/512
            w = face[2]*size[0]/512*.43
            box = tuple(round(v) for v in (cx-w,cy-.4*w,cx+w,cy+.4*w))
            eyes = [p.crop(box) for p in (before,result)]
            corr = np.corrcoef(*[texture(p).ravel() for p in eyes])[0,1]
            row = [who,az,25,*size,*a,*b,side,sim,corr,'开启',note]
            print(row,flush=True)
            writer.writerow(row)
            f.flush()
            label = f'{who}   az {az:+}   el +25'
            panels.append((label,[(ref,f'D {a[2]:+.3f}'),(Image.open(folder/'probe_sphere.png').convert('RGB'),'Target'),(small,f'D {b[2]:+.3f}')]))
            details.append((label,[(p,'') for p in eyes]))
    save_panel(DEST/'全图对照.png',['Input','Light','Native result'],panels,size=(280,420))
    save_panel(DEST/'眼周对照.png',['Input','Native result'],details,size=(480,192))


if __name__=='__main__':
    main()
