"""Summarize paired horizontal-light responses without pooling test and development."""
import csv
from statistics import median
from scripts.summarize_ppm_neutral import ROOT, write


def main():
    summary = []
    for split,root,modes in [('dev',ROOT,['adaptive','curve','fill','curve_fill']),
                             ('heldout',ROOT/'heldout',['adaptive','curve'])]:
        for mode in modes:
            with (root/mode/'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['group']=='N']
            pairs = {(r['id'],r['light']):float(r['d']) for r in rows}
            ids = sorted({k[0] for k in pairs})
            assert len(ids)==(6 if split=='dev' else 3)
            left = {i for i in ids if pairs[i,'left']>=.05}
            right = {i for i in ids if pairs[i,'right']<=-.05}
            sims = [float(r['sface']) for r in rows if r['sface']]
            summary.append(dict(split=split,mode=mode,left=len(left),right=len(right),
                                correct=len(left)+len(right),n=len(rows),both=len(left&right),
                                sface=median(sims) if sims else None,failed=len(rows)-len(sims)))
    write('surface_summary.csv',summary)


if __name__=='__main__':
    main()
