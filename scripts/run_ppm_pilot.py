"""PPM-100 fixed-input G1 pilot and paired IC-Light FC audit."""
import io, json, sys, subprocess, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import yaml
from scripts.run_course_factorial import BASE, IdentitySimilarity, write_csv, save_panel, cheek_luminance, sha256
from src.stage1_physics.environment import read_environment
from src.contracts import load_stage1
from src.postprocess import composite, restore_detail, preserve_lighting

DATA = Path('cache/ppm')
OUT = Path('cache/experiments/ppm_pilot')
OUT.mkdir(exist_ok=True)
CFG = BASE/'config.yaml'
SIZE = (512,768)
LIGHTS = dict(left=(-45,25),right=(45,25),top=(0,65),warm='warm_restaurant',cool='kloofendal_48d_partly_cloudy_puresky')
Z = zipfile.ZipFile(DATA/'ppm.zip')
FILES = sorted(k for k in Z.namelist() if k.startswith('PPM-100/image/') and k.endswith('.jpg'))


def photo(i):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(Z.read(FILES[i])))).convert('RGB')


def contact():
    sheet = Image.new('RGB',(1000,1200))
    for i in range(len(FILES)):
        im = photo(i)
        im.thumbnail((100,104))
        x,y = i%10*100,i//10*120
        sheet.paste(im,(x,y))
        ImageDraw.Draw(sheet).text((x,y+104),str(i))
    sheet.save(OUT/'contact.jpg',quality=90)


def run_one(who, light, diffusion=False, output=OUT):
    from scripts.run_stage1 import generate
    root = output/who
    geo = root/'geo'
    folder = root/light
    folder.mkdir(exist_ok=True)
    cfg = yaml.safe_load(CFG.read_text())
    if not (geo/'meta.json').exists():
        subprocess.run([sys.executable,'-m','scripts.run_stage1',str(root/'input.png'),str(geo),
                        '--config',str(CFG),'--device','cpu','--local-files-only',
                        '--estimate-geometry','--normal-backend','depth'],check=True)
    v = LIGHTS[light]
    if isinstance(v,str):
        env = read_environment(DATA/(v+'.hdr'))
        env = env * (.18/np.mean(env))
        args = dict(environment=env,hdr_background=True)
    else:
        args = dict(azimuth=v[0],elevation=v[1])
    if not diffusion:
        generate(Image.open(root/'input.png'),folder,cfg,geometry_dir=geo,**args)
    prior,fg,n,bg,meta = load_stage1(folder)
    vis = np.asarray(Image.open(folder/'shadow_vis.png').convert('L'))/255
    sh = np.array(meta['sh_coeffs'])
    if diffusion:
        if not (folder/'runtime_stats.json').exists():
            subprocess.run([sys.executable,'-m','scripts.run_stage2',str(folder),'--config',str(CFG),
                            '--device','cpu','--backend','iclight','--conditioning','fc','--local-files-only'],check=True)
        stats = json.loads((folder/'runtime_stats.json').read_text())
        assert [stats[k] for k in ('backend','conditioning','seed','steps')]==['iclight','fc',42,25]
        base = Image.open(folder/'raw_relit.png').convert('RGB')
    else:
        from scripts.run_course_factorial import render
        base,_ = render(meta,SIZE,cfg['shadow_steps'],prior,fg,geo)
    detail = restore_detail(base,fg,n,cfg['detail_alpha'])
    lit = preserve_lighting(detail,fg,n,vis,sh,cfg['lighting_preservation'])
    composite(lit,fg,bg or fg.convert('RGB')).save(folder/('I1.png' if diffusion else 'G1.png'))
    print(who,light,diffusion,flush=True)


def recognizer():
    return IdentitySimilarity('weights/identity/face_detection_yunet_2023mar.onnx',
                              'weights/identity/face_recognition_sface_2021dec.onnx')


def prepare(ids=(71,87,88,45,51,4), output=OUT):
    rec = recognizer()
    cases = {}
    previews = []
    for i in ids:
        who = f'{i:02}'
        path = output/who
        path.mkdir(exist_ok=True)
        im = photo(i)
        thumb = im.copy()
        thumb.thumbnail((960,960))
        face = max(rec.detect(thumb)[1],key=lambda f:f[2]*f[3])
        x,y,w,h = face[:4]*im.width/thumb.width
        width = int(min(im.width,im.height/1.5,w*3.25))
        x0 = int(np.clip(x+w/2-width/2,0,im.width-width))
        y0 = int(np.clip(y+h/2-width*.55,0,im.height-int(width*1.5)))
        box = (x0,y0,x0+width,y0+int(width*1.5))
        pic = im.crop(box).resize(SIZE,Image.Resampling.LANCZOS)
        pic.save(path/'input.png')
        mask = Image.open(io.BytesIO(Z.read(FILES[i].replace('/image/','/matte/'))))
        assert mask.size==im.size
        mask.convert('L').crop(box).resize(SIZE).save(path/'matte.png')
        f = max(rec.detect(pic)[1],key=lambda f:f[2]*f[3])
        eyes = f[4:8].reshape(2,2)
        mouth = f[10:14].reshape(2,2)
        roi = []
        for eye,lip in zip(eyes,mouth):
            u,v = .45*eye+.55*lip
            u += .13*(eye[0]-eyes[:,0].mean())
            r = int(.045*f[2])
            rect = [int(u-r),int(v-r),int(u+r),int(v+r)]
            roi.append(rect)
            ImageDraw.Draw(pic).rectangle(rect,outline='lime',width=2)
        cases[who]=dict(file=FILES[i],crop=box,roi=roi,sha=sha256(path/'input.png'))
        previews.append(pic.resize((200,300)))
    sheet = Image.new('RGB',(1200,300))
    for j,pic in enumerate(previews):
        sheet.paste(pic,(j*200,0))
    sheet.save(output/'roi.png')
    meta = dict(cases=cases,lights=LIGHTS,hdr_mean=.18,paired=[['71','left'],['87','warm']] if output==OUT else [],
                data={p.name:sha256(p) for p in [CFG,DATA/'ppm.zip',*DATA.glob('*.hdr')]})
    (output/'manifest.json').write_text(json.dumps(meta,indent=2))


def summarize():
    meta = json.loads((OUT/'manifest.json').read_text())
    rec = recognizer()
    rows, panels, pairs, masks = [], [], [], []
    local = []
    for who, case in meta['cases'].items():
        root = OUT/who
        fg = Image.open(root/'geo/fg_rgba.png').convert('RGBA')
        src = Image.open(root/'input.png').convert('RGB')
        ref = Image.open(root/'matte.png')
        alpha = fg.getchannel('A')
        mae = float(np.abs(np.asarray(alpha,float)-np.asarray(ref,float)).mean()/255)
        masks.append((who,[(src,''),(ref.convert('RGB'),'PPM'),(alpha.convert('RGB'),f'MAE {mae:.3f}')]))
        d0 = cheek_luminance(src,case['roi'])[2]
        tiles = [(src,f'D {d0:+.3f}')]
        for light in LIGHTS:
            folder = root/light
            both = [who,light] in meta['paired']
            options = ['G1','I1'] if both and (folder/'I1.png').exists() else ['G1']
            pair = [tiles[0],(Image.open(folder/'probe_sphere.png').convert('RGB'),'Light')]
            for group in options:
                pic = Image.open(folder/(group+'.png')).convert('RGB')
                l,r,d = cheek_luminance(pic,case['roi'])
                prior_d = cheek_luminance(Image.open(folder/'prior_lit.png'),case['roi'])[2]
                raw_d = (cheek_luminance(Image.open(folder/'raw_relit.png'),case['roi'])[2]
                         if group=='I1' else None)
                sim = rec.compare(fg,pic)
                ok = {'left':d>=.05,'right':d<=-.05}.get(light)
                rows.append(dict(id=who,light=light,group=group,input_d=d0,prior_d=prior_d,raw_d=raw_d,left=l,right=r,d=d,
                                 correct=ok,sface=sim,failed=sim is None,alpha_mae=mae))
                tile = (pic,f'D {d:+.3f}')
                pair.append(tile)
                if group=='G1':
                    tiles.append(tile)
                print(who,light,group,round(d,3),round(sim or 0,3),round(mae,3))
            if len(pair)==4:
                pairs.append((who+' '+light,pair))
        panels.append((who,tiles))
        a,b = case['roi']
        x,y = (a[0]+b[2])//2,(a[1]+a[3])//2
        radius = max(65,int(.85*(b[2]-a[0])))
        region = (x-radius,y-radius,x+radius,y+radius)
        local.append((who,[(im.crop(region),label) for im,label in tiles]))
    write_csv(OUT/'metrics.csv',rows)
    save_panel(OUT/'full.png',['Input',*LIGHTS],panels,size=(180,270))
    save_panel(OUT/'face.png',['Input',*LIGHTS],local,size=(160,160))
    save_panel(OUT/'alpha.png',['Input','Reference','RMBG'],masks,size=(140,210))
    if pairs:
        save_panel(OUT/'pairs.png',['Input','Probe','G1','I1'],pairs,size=(225,338))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('contact','prepare','g1','i1','summary'))
    mode = parser.parse_args().mode
    if mode=='contact':
        return contact()
    if mode=='prepare':
        return prepare()
    m = json.loads((OUT/'manifest.json').read_text())
    for key,digest in m['data'].items():
        if sha256(CFG if key==CFG.name else DATA/key)!=digest:
            raise ValueError('Changed file: '+key)
    for who,case in m['cases'].items():
        if sha256(OUT/who/'input.png')!=case['sha']:
            raise ValueError('Changed input: '+who)
    if mode=='g1':
        for who in m['cases']:
            for light in LIGHTS:
                run_one(who,light)
    elif mode=='i1':
        for who,light in m['paired']:
            run_one(who,light,True)
    else:
        summarize()


if __name__=='__main__':
    main()
