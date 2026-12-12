"""Select one post-DPR exposure on cached predictions, then score frozen subjects."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.run_yale_angle_generalization import extract_pgm, member_index, read_csv, target_coefficients
from scripts.run_yale_dpr import BOXES, gray_measure
from scripts.run_yale_fixed_target import ROOT, REPO, write_csv
from src.dpr_direction import adjust
from scripts.run_dpr_calibrated import ExperimentalDPR, DETECTOR
from src.evaluation.identity import IdentitySimilarity
from src.evaluation.polar_lr import (bright_side, cheek_luminance, mark_cheeks, read_rgb,
                                     save_panel, sha256, write_json)

OUT = ROOT / "exposure_validation"
COLOR = Path("cache/experiments/polar_lr/dpr_direction/heldout/preflight")
ANGLES = (-50, -25, 25, 50)


def score(who, angle, image, target, ev, boxes=None):
    def measure(frame):
        return cheek_luminance(frame, boxes) if boxes else gray_measure(frame)
    l, r, d = map(float, measure(image))
    tl, tr, td = map(float, measure(target))
    side = bright_side(td)
    valid = side == -np.sign(angle)
    err = [abs(l-tl), abs(r-tr)]
    if side < 0:
        err.reverse()
    return dict(subject=who, angle=angle, ev=ev, left=l, right=r, d=d, target_left=tl,
                target_right=tr, target_d=td, valid=bool(valid), correct=bool(valid and bright_side(d)==side),
                e=sum(err)/2, bright=err[0] if valid else None, dark=err[1] if valid else None,
                q=side*(l-r-tl+tr)/2, saturation=float((np.asarray(image)==255).any(axis=2).mean()))


def summary(rows):
    people = sorted({r['subject'] for r in rows})
    result = dict(ev=rows[0]['ev'], n=len(rows), valid=sum(r['valid'] for r in rows),
                  correct=sum(r['correct'] for r in rows))
    for key in ('e','bright','dark','q','saturation','sface'):
        vals = [r[key] for r in rows if r.get(key) is not None]
        result[key] = float(np.median(vals)) if vals else None
    for a in sorted({abs(r['angle']) for r in rows}):
        result[f'e{a}'] = float(np.median([r['e'] for r in rows if abs(r['angle'])==a]))
    means = [np.mean([r['e'] for r in rows if r['subject']==p]) for p in people]
    result['mean'] = float(np.mean(means))
    result['detection_failures'] = sum(r['sface'] is None for r in rows) if 'sface' in rows[0] else None
    return result


def prepare():
    OUT.mkdir(exist_ok=True)
    cache = ROOT / 'cross_angle'
    rows = []
    for r in read_csv(cache/'metrics.csv'):
        if r['input_degree'] != '0':
            continue
        folder = cache/r['result_dir']
        for name, field in [('dpr','dpr_sha256'),('measured_target','target_png_sha256')]:
            if sha256(folder/f'{name}.png') != r[field]:
                raise ValueError(folder)
        image, target = read_rgb(folder/'dpr.png'), read_rgb(folder/'measured_target.png')
        for ev in (0, -0.25, -0.5, -0.75):
            rows.append(score(r['subject'],int(r['target_azimuth']),adjust(image,ev),target,ev))
    write_csv(OUT/'development.csv',rows)
    stats = [summary(rows[i::4]) for i in range(4)]
    write_csv(OUT/'development_summary.csv',stats)
    base = stats[0]
    candidates = [s for s in stats if s['correct']==24 and s['e25']<base['e25'] and s['e50']<base['e50']]
    ev = min(candidates,key=lambda s:(s['mean'],abs(s['ev'])),default=base)['ev']
    print(stats, 'selected', ev)
    archive = (ROOT/'yalefaces_cropped.zip').read_bytes()
    index = member_index(archive)
    manifest = dict(ev=ev, weights=sha256(REPO/'trained_model/trained_model_03.t7'), boxes=BOXES, frames={})
    panels = []
    for who in ('16','17','18','19','20','25'):
        frames = {}
        for angle in (0,*ANGLES):
            data, crc = extract_pgm(archive,index[who,-angle])
            path = OUT / f'{who}_{angle}.png'
            Image.open(BytesIO(data)).convert('RGB').save(path)
            frames[str(angle)] = dict(member=index[who,-angle][0], crc=crc, source_sha=hashlib.sha256(data).hexdigest(),
                                      path=path.name, sha=sha256(path))
        manifest['frames'][who] = frames
        panels.append((who,[(mark_cheeks(read_rgb(OUT/frames['0']['path']),BOXES),'frontal')]))
    save_panel(OUT/'roi.png',('ROI',),panels,size=(144,155))
    write_json(OUT/'manifest.json',manifest)


def validate():
    cfg = json.loads((OUT/'manifest.json').read_text())
    if cfg['weights'] != sha256(REPO/'trained_model/trained_model_03.t7') or cfg['boxes'] != list(map(list, BOXES)):
        raise ValueError("DPR weights or cheek boxes differ from the frozen configuration")
    ev = cfg['ev']
    model = ExperimentalDPR(REPO,torch.device('cpu'))
    identity = IdentitySimilarity(DETECTOR, 'weights/identity/face_recognition_sface_2021dec.onnx')
    for dataset in ('yale','polar'):
        if dataset=='yale' and not ev:
            continue
        inputs = []
        if dataset=='yale':
            for who, records in cfg['frames'].items():
                frames = {}
                for key, item in records.items():
                    if sha256(OUT/item['path']) != item['sha']:
                        raise ValueError(f"Frozen input changed: {item['path']}")
                    frames[int(key)] = read_rgb(OUT/item['path'])
                for a in ANGLES:
                    inputs.append((who,a,frames[0],frames[a],None))
        else:
            for subject in json.loads((COLOR/'samples.json').read_text())['subjects']:
                who = subject['subject']
                folder = COLOR/'subjects'/who
                boxes = [subject['cheeks'][key] for key in ('left','right')]
                for a,key in ((-54,'L'),(54,'R')):
                    inputs.append((who,a,read_rgb(folder/'F.png'),read_rgb(folder/f'{key}.png'),boxes))
        rows, panels = [], []
        for who,a,source,target,boxes in inputs:
            image,_ = model.relight(source,target_coefficients(a),1.)
            tiles = [(source,'Input')]
            for group,offset in [('A',0),('B',ev)]:
                if group=='B' and not ev:
                    continue
                pred = adjust(image,offset)
                path = OUT/f'{dataset}_{who}_{a}_{group}.png'
                pred.save(path)
                row = score(who,a,pred,target,offset,boxes)
                row.update(group=group,sha=sha256(path),sface=identity.compare(source.convert('RGBA'),pred))
                rows.append(row)
                tiles.append((pred,f"D={row['d']:+.3f} E={row['e']:.3f}"))
            tiles.append((target,f"D={row['target_d']:+.3f}"))
            panels.append((f'{who} {a:+}',tiles))
        write_csv(OUT/f'{dataset}.csv',rows)
        groups = ['A','B'] if ev else ['A']
        stats = [summary([r for r in rows if r['group']==g]) for g in groups]
        print(dataset,stats)
        write_csv(OUT/f'{dataset}_summary.csv',stats)
        for i in range(0,len(panels),8):
            save_panel(OUT/f'{dataset}_{i}.png',('Input',*groups,'Measured'),panels[i:i+8],size=(185,210))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','validate'])
    if parser.parse_args().phase=='prepare':
        prepare()
    else:
        validate()
