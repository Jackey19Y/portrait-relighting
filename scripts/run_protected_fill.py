"""Protect illuminated facial surfaces while reducing the ambient term on shaded ones."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

from scripts.run_dpr_angle_fill import CACHE, OUT as PREVIOUS, summarize
from scripts.run_exposure_validation import score, IdentitySimilarity, DETECTOR
from scripts.run_yale_angle_generalization import read_csv
from scripts.run_yale_fixed_target import NOSE_CROP, write_csv
from scripts.run_yale_intrinsic_pilot import linearize, gray_u8, match_exposure
from src.evaluation.polar_lr import read_rgb, save_panel, sha256, write_json
from src.stage1_physics import directional_light

OUT = PREVIOUS.parent / 'protected'
CONFIG = Path('configs/default_3070.yaml')


def estimate_normals(source, cfg):
    from src.stage1_geometry.models import relative_depth

    depth = relative_depth(source, cfg, torch.device('cpu'), torch.float32, True)
    dy, dx = np.gradient(depth / max(float(np.ptp(depth)), 1e-6))
    height = cfg['depth_normal_height'] * min(source.size)
    normal = np.stack((-height * dx, height * dy, np.ones_like(dx)), axis=-1)
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def broad_weight(shape, angle):
    # Aligned Yale crop. Positive azimuth illuminates image right.
    y, x = np.indices(shape, dtype=np.float32)
    u = x - 83.5
    radius = np.hypot(u / 54, (y - 95.5) / 64)
    def smooth(t):
        t = np.clip(t, 0, 1)
        return t*t*(3-2*t)
    return smooth(-np.sign(angle)*u/36) * smooth((1.25-radius)/.25)


def protected(baseline, reduced, normal, angle, mode='local'):
    # Suppress fill only where incidence is weaker than on a front-facing plane.
    light = directional_light(angle, 0)
    t = np.clip((light[2] - normal @ light) / 0.4, 0, 1)
    weight = cv2.GaussianBlur(t*t*(3-2*t), (0, 0), 3)
    if mode != 'local':
        broad = broad_weight(weight.shape, angle)
        weight = broad if mode == 'broad' else broad + (1-broad)*weight
    base = linearize(baseline)
    pixels = base + weight[..., None] * (linearize(reduced) - base)
    return Image.fromarray(gray_u8(pixels)), weight


def main():
    os.environ.setdefault('HF_HOME', str(Path('weights/huggingface').resolve()))
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['local','broad','combined'], default='local')
    mode = parser.parse_args().mode
    output = OUT if mode == 'local' else OUT.parent / mode
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    inputs = {(r['subject'], int(r['target_azimuth'])): r for r in read_csv(CACHE/'metrics.csv')
              if r['input_degree']=='0'}
    old = {(r['subject'], int(r['angle']), r['group']): r for r in read_csv(PREVIOUS/'metrics.csv')}
    write_json(output/'manifest.json', dict(mode=mode, ellipse=[83.5,95.5,54,64],
               ramp_px=36, outer_radius=1.25, combination='broad+(1-broad)*local',
               depth=cfg['depth_model'], height=cfg['depth_normal_height'],
               transition=0.4, sigma_pixels=3, device='cpu', parent_sha=sha256(PREVIOUS/'metrics.csv'),
               cases=list(inputs.values()), groups={'P':'linear mix of B and C','M':'B matched to P'}))
    identity = IdentitySimilarity(DETECTOR,'weights/identity/face_recognition_sface_2021dec.onnx')
    y,x = np.indices((192,168))
    mask = ((x-83.5)/54)**2 + ((y-95.5)/64)**2 <= 1
    rows, panels, crops = [], [], []
    for who in sorted({who for who,a in inputs}):
        source = read_rgb(CACHE/inputs[who,-25]['result_dir']/'input.png')
        normal = (estimate_normals(source,cfg) if mode == 'local'
                  else np.load(OUT/f'{who}_normal.npy'))
        np.save(output/f'{who}_normal.npy',normal)
        for a in (-25,25,-50,50):
            name = f'{who}_{a:+}'
            meta = inputs[who,a]
            folder = CACHE/meta['result_dir']
            np.testing.assert_array_equal(source,read_rgb(folder/'input.png'))
            if sha256(folder/'measured_target.png') != meta['target_png_sha256']:
                raise ValueError(name)
            target = read_rgb(folder/'measured_target.png')
            images = {}
            for group in 'BC':
                path = PREVIOUS/f'{name}_{group}.png'
                if sha256(path) != old[who,a,group]['sha']:
                    raise ValueError(path)
                images[group] = read_rgb(path)
            images['P'], w = protected(images['B'],images['C'],normal,a,mode)
            if abs(a)==25:
                np.testing.assert_array_equal(images['P'],images['B'])
            weight = Image.fromarray(np.rint(w*255).astype('uint8')).convert('RGB')
            weight.save(output/f'{name}_weight.png')
            desired = float(linearize(images['P'].convert('L'))[mask].mean())
            gain, actual, pixels = match_exposure(linearize(images['B'].convert('L')),desired,mask,0,2)
            images['M'] = Image.fromarray(pixels).convert('RGB')
            tiles = [(source,'Input'),(weight,'White = use C')]
            for group, image in images.items():
                path = output/f'{name}_{group}.png'
                image.save(path)
                row = score(who,a,image,target,-.75)
                row.update(group=group,sha=sha256(path),gain=gain if group=='M' else 1.,
                           residual=actual-desired if group=='M' else 0.,abs_q=abs(row['q']),
                           sface=identity.compare(source.convert('RGBA'),image),gain_error=None)
                if abs(a)==50:
                    small = next(v for v in rows if v['subject']==who and v['angle']==a//2 and v['group']==group)
                    row['gain_error'] = abs(row['q']-small['q'])
                rows.append(row)
                tiles.append((image,f"D={row['d']:+.3f} E={row['e']:.3f}"))
            if abs(a)==50:
                tiles.append((target,'Measured'))
                panels.append((name,tiles))
                crops.append((name,[(im.crop(NOSE_CROP),'') for im,_ in tiles]))
    headers = ('Input','Weight','B Baseline','C Low fill',f'P {mode}','M Matched','Target')
    save_panel(output/'comparison.png',headers,panels,size=(160,175))
    save_panel(output/'nose.png',headers,crops,size=(144,110))
    write_csv(output/'metrics.csv',rows)
    summarize(rows,output,'C','P')


if __name__ == '__main__':
    main()
