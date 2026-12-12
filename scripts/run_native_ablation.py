"""Six paired ablations of the native texture renderer."""
import csv
import json
import shutil
from statistics import median
import numpy as np
from PIL import Image, ImageOps
from scripts.run_native_six import (DEST, WORK, LIGHTS, texture, recognizer,
    cheek_luminance, render_curve, native_result, save_panel)

OUT = WORK.parent/'native_ablation'
GROUPS = ['full','no_source','no_curve','neither','no_post','no_native']


def main():
    OUT.mkdir(exist_ok=True)
    plan = json.loads((DEST/'manifest.json').read_text())
    assert plan['azimuth']==LIGHTS
    rec = recognizer()
    rows,panels,eyes = [],[],[]
    for who,az in LIGHTS.items():
        original = DEST/f'{who}_原图.png'
        src = Image.open(original)
        old = Image.open(DEST/f'{who}_换光_{az:+}度.png')
        before = ImageOps.fit(src,old.size,Image.Resampling.LANCZOS) if src.size!=old.size else src
        ref = before.resize((512,768),Image.Resampling.LANCZOS)
        roi = plan['cases'][who]['roi']
        face = max(rec.detect(ref)[1],key=lambda f:f[2]*f[3])
        cx,cy = face[4:8].reshape(2,2).mean(0)*before.width/512
        w = face[2]*before.width/512*.43
        box = tuple(round(v) for v in (cx-w,cy-.4*w,cx+w,cy+.4*w))
        patch = before.crop(box)
        tiles = [(ref,'Input')]
        detail = [(patch,'' )]
        folder = OUT/who
        folder.mkdir(exist_ok=True)
        for name in ['fg_rgba.png','meta.json','normal_cam.npy','depth_norm.npy','prior_lit.png']:
            shutil.copyfile(WORK/who/name,folder/name)
        for group in GROUPS:
            cfg = plan['config'].copy()
            if group=='no_post':
                cfg['lighting_preservation']=0
            if group=='no_native':
                img = Image.open(folder/'full_small.png').resize(old.size,Image.Resampling.LANCZOS)
            else:
                render_curve(folder,cfg,neutralize=group not in ('no_source','neither'),
                             curvature=group not in ('no_curve','neither'))
                if group=='full':
                    shutil.copyfile(folder/'relit_clean.png',folder/'full_small.png')
                img = Image.open(native_result(original,folder)).copy()
            if group=='full':
                np.testing.assert_array_equal(img,old)
            img.save(folder/f'{group}.png',compress_level=1)
            small = img.resize(ref.size,Image.Resampling.LANCZOS)
            l,r,d = cheek_luminance(small,roi)
            sim = rec.compare(ref.convert('RGBA'),small)
            crop = img.crop(box)
            corr = np.corrcoef(texture(patch).ravel(),texture(crop).ravel())[0,1]
            rows.append(dict(id=who,az=az,group=group,left=l,right=r,d=d,
                             success=-np.sign(az)*d>=.05,sface=sim,texture=corr))
            tiles.append((small,f'D {d:+.3f}'))
            detail.append((crop,f'{corr:.4f}'))
        panels.append((who,tiles))
        eyes.append((who,detail))
        print(who,flush=True)
    summary = []
    for group in GROUPS:
        rs = [r for r in rows if r['group']==group]
        scores = [r['sface'] for r in rs if r['sface'] is not None]
        summary.append(dict(group=group,correct=sum(r['success'] for r in rs),
                            n=len(rs),sface=median(scores) if scores else None,
                            failures=len(rs)-len(scores),texture=median(r['texture'] for r in rs)))
    for name,data in [('metrics',rows),('summary',summary)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for name,data,size in [('comparison',panels,(160,240)),('eyes',eyes,(212,86))]:
        save_panel(OUT/f'{name}.png',['Input']+GROUPS,data,size=size)


if __name__=='__main__':
    main()
