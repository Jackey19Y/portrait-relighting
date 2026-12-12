"""Paired geometry/diffusion x lighting preservation on cached course portraits."""
import json
import numpy as np
import yaml
from PIL import Image
from scripts.summarize_course_extension import BASE, CASES, ROIS, IdentitySimilarity
from scripts.run_yale_fixed_target import write_csv
from src.contracts import load_stage1
from src.evaluation.polar_lr import cheek_luminance, read_rgb, save_panel, sha256
from src.stage1_geometry import load_geometry
from src.stage1_physics import irradiance, shadow_visibility
from src.postprocess import composite, preserve_lighting, restore_detail

OUT = BASE/'factorial'


def render(meta, size, steps, prior, fg, geometry_dir=BASE/'geometry_cache'):
    source, n, depth = load_geometry(geometry_dir, size)
    np.testing.assert_array_equal(source, fg)
    a = np.asarray(source.getchannel('A'), dtype=np.float32)/255
    vis = shadow_visibility(depth, a, np.array(meta['light_dir']), steps)
    sh = np.array(meta['sh_coeffs'])
    light = irradiance(n, sh)
    ambient = np.minimum(light, np.maximum(sh[0]*(0.28209479*np.pi), 0))
    gain = 0.3 + (ambient + vis[...,None]*(light-ambient))
    x = (np.asarray(source.convert('RGB'))/255)**2.2
    y = x*gain/(1+np.maximum(gain.max(-1,keepdims=True)-1,0)*x.max(-1,keepdims=True))
    def encode(z):
        return np.rint(np.clip(z,0,1)**(1/2.2)*255).astype('uint8')
    np.testing.assert_array_equal(encode(x+a[...,None]*(y-x)), prior)
    return Image.fromarray(encode(y)), np.rint(vis*255).astype('uint8')


def main():
    OUT.mkdir(exist_ok=True)
    cfg = yaml.safe_load((BASE/'config.yaml').read_text())
    identity = IdentitySimilarity('weights/identity/face_detection_yunet_2023mar.onnx',
                                  'weights/identity/face_recognition_sface_2021dec.onnx')
    rows, panels, local, manifest = [], [], [], {}
    for case,label in CASES.items():
        folder = BASE/case
        stats = json.loads((folder/'runtime_stats.json').read_text())
        assert [stats[k] for k in ('backend','conditioning','seed','steps')] == ['iclight','fc',42,25]
        prior, fg, n, bg, meta = load_stage1(folder)
        raw = read_rgb(folder/'raw_relit.png')
        plate = bg if bg is not None else fg.convert('RGB')
        geom, vis = render(meta,fg.size,0 if case.endswith('no_shadows') else cfg['shadow_steps'],prior,fg)
        np.testing.assert_array_equal(vis,Image.open(folder/'shadow_vis.png').convert('L'))
        manifest[case] = {p.name:sha256(p) for p in folder.iterdir() if p.suffix in ('.png','.json','.npy')}
        tiles = [(fg.convert('RGB'),'Input')]
        for group, base in [('G',geom),('I',raw)]:
            base.save(OUT/f'{case}_{group}_base.png')
            restored = restore_detail(base,fg,n,cfg['detail_alpha'])
            for on in (0,1):
                key = group+str(on)
                im = preserve_lighting(restored,fg,n,vis/255,np.array(meta['sh_coeffs']),
                                       on*cfg['lighting_preservation'])
                if key=='I1':
                    np.testing.assert_array_equal(im,read_rgb(folder/'relit_clean.png'))
                result = composite(im,fg,plate)
                result.save(OUT/f'{case}_{key}.png')
                l,r,d = cheek_luminance(result,ROIS['geometry'])
                sim = identity.compare(fg,result)
                pixels = np.asarray(result)[np.asarray(fg.getchannel('A'))>=250]
                rows.append(dict(case=case,group=key,left=l,right=r,d=d,sface=sim,
                                 failed=sim is None,clip_high=(pixels.max(1)==255).mean(),
                                 clip_black=(pixels.max(1)==0).mean()))
                tiles.append((result,f'D={d:+.3f}'))
                print(case,key,round(d,3),round(sim or 0,3),flush=True)
        panels.append((label,tiles))
        for part,box in [('Nose',(180,186,340,327)),('Jaw',(148,285,375,437)),('Neck',(55,387,457,622))]:
            local.append((label+' '+part,[(im.crop(box),'') for im,_ in tiles]))
    write_csv(OUT/'metrics.csv',rows)
    (OUT/'manifest.json').write_text(json.dumps(dict(config=cfg,files=manifest,roi=ROIS['geometry']),indent=2))
    for name,items,size in [('full',panels,(192,240)),('local',local,(170,130))]:
        save_panel(OUT/f'{name}.png',('Input','G0','G1','I0','I1'),items,size=size)


if __name__=='__main__':
    main()
