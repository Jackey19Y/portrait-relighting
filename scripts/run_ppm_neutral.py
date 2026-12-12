"""Fixed PPM-100 G1 comparison with the POLAR symmetric facial base."""
import json
import sys
import cv2
import numpy as np
import yaml
from PIL import Image
from scripts.run_ppm_pilot import OUT as ROOT, CFG, recognizer
from scripts.run_polar_prior_ablation import attenuate_source_light
from scripts.run_course_factorial import (load_stage1, load_geometry, shadow_visibility,
    irradiance, restore_detail, preserve_lighting, composite, write_csv, sha256,
    read_rgb, save_panel, cheek_luminance)

from src.curve_light import reflect, encode, curved

def run(mode, ROOT=ROOT, variant=None):
    scalar = mode != 'neutral'
    OUT = ROOT/(variant or mode)
    OUT.mkdir(exist_ok=True)
    rec = recognizer()
    cfg = yaml.safe_load(CFG.read_text())
    m = json.loads((ROOT/'manifest.json').read_text())
    assert sha256(CFG)==m['data'][CFG.name]
    rows,panels,crops = [],[],[]
    for who,c in m['cases'].items():
        root = ROOT/who
        assert sha256(root/'input.png')==c['sha']
        src = read_rgb(root/'input.png')
        fg,n,z = load_geometry(root/'geo',src.size)
        np.testing.assert_array_equal(src,fg.convert('RGB'))
        a = np.asarray(fg.getchannel('A'),np.float32)/255
        x = (np.asarray(src)/255)**2.2
        neutral,mask,info = attenuate_source_light(x,a,np.asarray(src),rec.detector)
        if scalar:
            # Use only broad luminance asymmetry. No RGB transfer across the face.
            sigma = .15*info['face_bbox'][2]
            blur = lambda t: cv2.GaussianBlur(t,(0,0),sigma)
            low = blur((x @ [.2126,.7152,.0722])*a)/np.maximum(blur(a),1e-6)
            yy,xx = np.indices(a.shape,dtype=np.float32)
            face = max(rec.detect(src)[1],key=lambda f:f[2]*f[3])
            axis = np.array([1.,0.],dtype=np.float32)
            if mode in ('pose','combined'):
                axis = face[6:8]-face[4:6]
                axis /= np.linalg.norm(axis)
                if axis[0]<0:
                    axis = -axis
            other = reflect(low,xx,yy,face[8:10],axis)
            ev = np.clip(.5*np.log2((other+.01)/(low+.01)),-.75,.75)
            neutral = np.clip(x*np.exp2(mask*ev)[...,None],0,1)
            if mode in ('adaptive','combined'):
                # Only neutralize illumination opposing the requested direction.
                u = (xx-face[8])*axis[0]+(yy-face[9])*axis[1]
                region = (mask>.9)&(a>.95)&(u<-.08*face[2])
                delta = float(np.median(ev[region])) if region.any() else 0.
        if variant in ('mesh','mesh_knee'):
            from scripts.ppm_mesh import mesh_surface
            fitted = mesh_surface(n,face,mask)
            encode((fitted+1)/2).save(OUT/f'{who}_normal.png')
        encode(neutral).save(OUT/f'{who}_base.png')
        Image.fromarray(np.rint(mask*255).astype('uint8')).save(OUT/f'{who}_mask.png')
        def measure(im):
            return cheek_luminance(im,c['roi'])[2]
        tiles = [(src,f'D {measure(src):+.3f}')]
        for key,sign in [('left',1),('right',-1)]:
            strength = 1.
            if mode in ('adaptive','combined'):
                t = np.clip(sign*delta/.12,0,1)
                strength = t*t*(3-2*t)
                neutral = np.clip(x*np.exp2(mask*ev*strength)[...,None],0,1)
            encode(neutral).save(OUT/f'{who}_{key}_base.png')
            tiles.append((encode(neutral),f'w {strength:.2f}'))
            folder = root/key
            prior,f,normal,_,meta = load_stage1(folder)
            np.testing.assert_array_equal(f,fg)
            vis = shadow_visibility(z,a,np.array(meta['light_dir']),cfg['shadow_steps'])
            sh = np.array(meta['sh_coeffs'])
            if variant in ('fill','curve_fill'):
                sh[0] -= .10
            surface = curved(n,face,mask,xx,yy) if variant in ('curve','curve_fill') else n
            if variant in ('mesh','mesh_knee'):
                surface = fitted
            if variant == 'knee':
                surface = curved(n,face,mask,xx,yy)
            if variant in ('knee','mesh_knee'):
                peak = neutral.max(-1)
                factor = 1/(1+1.5*np.maximum(peak-.45,0)**2)
                neutral = neutral*(1+mask*(factor-1))[...,None]
                encode(neutral).save(OUT/f'{who}_{key}_base.png')
                tiles[-1] = (encode(neutral),f'w {strength:.2f}')
            shading_normal = surface.astype(np.float16) if surface is not n else normal
            light = irradiance(surface,sh)
            ambient = np.minimum(light,np.maximum(sh[0]*(.28209479*np.pi),0))
            gain = .3+(ambient+vis[...,None]*(light-ambient))
            for group,b in ([('N',neutral)] if variant else [('G1',x),('N',neutral)]):
                y = b*gain/(1+np.maximum(gain.max(-1,keepdims=True)-1,0)*b.max(-1,keepdims=True))
                detail = restore_detail(encode(y),fg,normal,cfg['detail_alpha'])
                lit = preserve_lighting(detail,fg,shading_normal,np.rint(vis*255).astype(float)/255,
                                        sh,cfg['lighting_preservation'])
                pic = composite(lit,fg,src)
                if group=='G1':
                    np.testing.assert_array_equal(pic,read_rgb(folder/'G1.png'))
                else:
                    pic.save(OUT/f'{who}_{key}.png')
                l,r,d = cheek_luminance(pic,c['roi'])
                sim = rec.compare(fg,pic)
                nx = [float(np.median(surface[y0:y1,x0:x1,0])) for x0,y0,x1,y1 in c['roi']]
                rows.append(dict(nx_left=nx[0],nx_right=nx[1],id=who,light=key,group=group,input_d=measure(src),
                                 base_d=measure(encode(b)),left=l,right=r,d=d,
                                 success=sign*d>=.05,sface=sim,strength=strength if group=="N" else 0))
                if variant:
                    ref = read_rgb(ROOT/'adaptive'/f'{who}_{key}.png')
                    tiles.append((ref,f'D {measure(ref):+.3f}'))
                tiles.append((pic,f'D {d:+.3f}'))
        panels.append((who,tiles))
        u,v,w,h = info['face_bbox']
        box = tuple(map(int,(u,v,u+w,v+h)))
        crops.append((who,[(im.crop(box),label) for im,label in tiles]))
        print(who,[(round(t['d'],3),round(t['sface'] or 0,3)) for t in rows[-4:]],flush=True)
    write_csv(OUT/'metrics.csv',rows)
    for filename,data,size in [('full',panels,(160,240)),('face',crops,(150,166))]:
        ref_name = 'adaptive' if variant else 'G1'
        save_panel(OUT/(filename+'.png'),['Input','Left base',ref_name,'Left N','Right base',ref_name,'Right N'],data,size=size)


if __name__=='__main__':
    if '--mesh' in sys.argv:
        for method in ('mesh','knee','mesh_knee'):
            run('adaptive',ROOT/'heldout',method)
    elif '--mesh-test' in sys.argv:
        for method in (None,'curve','mesh','knee','mesh_knee'):
            run('adaptive',ROOT/'mesh_test',method)
    elif '--surface' in sys.argv:
        for variant in ('curve','fill','curve_fill'):
            run('adaptive',ROOT,variant)
    elif '--heldout' in sys.argv:
        run('adaptive',ROOT/'heldout')
        run('adaptive',ROOT/'heldout','curve')
    elif '--ablation' in sys.argv:
        for name in ('pose','adaptive','combined'):
            run(name)
    else:
        run('scalar' if '--scalar' in sys.argv else 'neutral')
