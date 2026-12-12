"""Evaluate the predeclared horizontal SH fill change against equal-exposure controls."""
from pathlib import Path
from statistics import median, mean

import numpy as np
from PIL import Image
import torch

from scripts.run_dpr_baseline import convert_sh
from scripts.run_exposure_validation import score, ROOT, REPO, DETECTOR, ExperimentalDPR, IdentitySimilarity
from scripts.run_yale_angle_generalization import read_csv
from scripts.run_yale_fixed_target import write_csv, NOSE_CROP
from scripts.run_yale_intrinsic_pilot import linearize, match_exposure
from src.dpr_direction import adjust, coefficients
from src.stage1_physics import probe_sphere
from src.evaluation.polar_lr import read_rgb, save_panel, sha256, write_json

OUT = Path('cache/experiments/dpr_angle_fill/development')
CACHE = ROOT / 'cross_angle'


def freeze():
    cases = [r for r in read_csv(CACHE/'metrics.csv') if r['input_degree']=='0']
    assert len(cases)==24
    for r in cases:
        folder = CACHE / r['result_dir']
        for file, field in [('input','input_png_sha256'),('measured_target','target_png_sha256'),('dpr','dpr_sha256')]:
            if sha256(folder/f'{file}.png') != r[field]:
                raise ValueError(f'Cache mismatch in {folder}: {file}')
    write_json(OUT/'manifest.json',dict(cases=cases, ev=-0.75, fill25=0.35, fill50=0.25,
               ellipse=[83.5,95.5,54,64], device='cpu', weights=sha256(REPO/'trained_model/trained_model_03.t7')))
    return cases


def summarize(rows, output=OUT, reference='A', candidate_group='C'):
    pairs, people = [], []
    for who in sorted({r['subject'] for r in rows}):
        records = {(r['group'], r['angle']): r for r in rows if r['subject'] == who}
        person = {'subject': who}
        for group in (reference, 'B', candidate_group, 'M'):
            sides = [records[group, angle] for angle in (-50, 50)]
            person[group + '_mean_e'] = mean(r['e'] for r in sides)
            person[group + '_both'] = all(r['correct'] for r in sides)
        person['change_e'] = person[candidate_group + '_mean_e'] - person['B_mean_e']
        people.append(person)
        for angle in (-50, 50):
            candidate = records[candidate_group, angle]
            pair = dict(subject=who, angle=angle)
            for group in 'BM':
                baseline = records[group, angle]
                for field in ('left','right','bright','dark','e','abs_q','gain_error','sface'):
                    key = f'{candidate_group}_minus_{group}_{field}'
                    pair[key] = (candidate[field] - baseline[field]
                                 if None not in (candidate[field], baseline[field]) else None)
            pairs.append(pair)
    write_csv(output/'paired.csv', pairs)
    write_csv(output/'people.csv', people)
    groups = {}
    for group in (reference, 'B', candidate_group, 'M'):
        subset = [r for r in rows if r['group']==group and abs(r['angle'])==50]
        stats = dict(group=group, correct=sum(r['correct'] for r in subset), n=len(subset))
        for k in ('e','bright','dark','abs_q','gain_error','sface'):
            values = [r[k] for r in subset if r[k] is not None]
            stats[k] = median(values) if values else None
        stats['failed_detection'] = sum(r['sface'] is None for r in subset)
        stats['both_correct'] = sum(p[group + '_both'] for p in people)
        groups[group] = stats
    write_csv(output/'summary.csv',list(groups.values()))
    b,c,m = (groups[k] for k in ('B', candidate_group, 'M'))
    checks = dict(direction=c['correct']==12, dark=c['dark']<b['dark'],
                  contrast=c['abs_q']<b['abs_q'], bright=c['bright']<=b['bright']+.01,
                  exposure_match=max(abs(r['residual']) for r in rows)<=.001,
                  spatial=c['abs_q']<m['abs_q'])
    print(groups, checks)
    write_json(output/'decision.json',dict(checks=checks,advance=all(checks.values())))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cases = freeze()
    model = ExperimentalDPR(REPO,torch.device('cpu'))
    identity = IdentitySimilarity(DETECTOR,'weights/identity/face_recognition_sface_2021dec.onnx')
    y,x = np.indices((192,168))
    mask = ((x-83.5)/54)**2 + ((y-95.5)/64)**2 <= 1
    rows, panels, local = [], [], []
    for a in (-50,-25,25,50):
        for mode in ('B','C'):
            sh = coefficients(a,0,angle_fill=mode=='C')
            sphere = probe_sphere(sh)
            pixels = np.asarray(sphere.convert('L'))
            assert (pixels[:,:64].mean()>pixels[:,64:].mean()) == (a<0)
            sphere.save(OUT/f'{a}_{mode}.png')
            write_json(OUT/f'{a}_{mode}.json',dict(sh=sh.tolist(),dpr=convert_sh(sh,model.basis).tolist()))
    for r in sorted(cases,key=lambda item:int(item['target_degree'])):
        who, a = r['subject'],int(r['target_azimuth'])
        folder = CACHE/r['result_dir']
        source, original, target = [read_rgb(folder/f'{k}.png') for k in ('input','dpr','measured_target')]
        baseline = adjust(original,-.75)
        candidate = baseline
        matched = baseline
        gain, residual = 1., 0.
        name = f'{who}_{a:+}'
        if abs(a)==50 or not rows:
            raw,_ = model.relight(source,coefficients(a,0,angle_fill=True),1.)
            candidate = adjust(raw,-.75)
            if abs(a)==25:
                np.testing.assert_array_equal(raw,original)
                np.testing.assert_array_equal(candidate,baseline)
                write_json(OUT/'regression.json',dict(case=name,pixel_exact=True))
            else:
                raw.save(OUT/f'{name}_raw.png')
                desired = float(linearize(candidate.convert('L'))[mask].mean())
                gain, actual, pixels = match_exposure(linearize(baseline.convert('L')),desired,mask,0,2)
                matched = Image.fromarray(pixels).convert('RGB')
                residual = actual-desired
        tiles = [(source,'Input')]
        for group,image in zip('ABCM',(original,baseline,candidate,matched)):
            path = OUT/f'{name}_{group}.png'
            image.save(path)
            row = score(who,a,image,target,0 if group=='A' else -.75)
            row.update(group=group,sha=sha256(path),gain=gain if group=='M' else 1.,
                       residual=residual if group=='M' else 0.,abs_q=abs(row['q']),
                       sface=identity.compare(source.convert('RGBA'),image),gain_error=None)
            if abs(a)==50:
                small = next(v for v in rows if v['subject']==who and v['angle']==a//2 and v['group']==group)
                row['gain_error'] = abs(row['q']-small['q'])
            rows.append(row)
            tiles.append((image,f"D={row['d']:+.3f} E={row['e']:.3f}"))
        if abs(a)==50:
            tiles.append((target,f"D={row['target_d']:+.3f}"))
            panels.append((name,tiles))
            local.append((name,[(im.crop(NOSE_CROP),'') for im,_ in tiles]))
    write_csv(OUT/'metrics.csv',rows)
    headers = ('Input','A Original','B -0.75 EV','C Reduced fill','M Global','Target')
    save_panel(OUT/'comparison.png',headers,panels,size=(165,178))
    save_panel(OUT/'nose.png',headers,local,size=(148,114))
    summarize(rows)


if __name__=='__main__':
    main()
