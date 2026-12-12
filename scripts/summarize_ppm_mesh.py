"""Separate diagnostic and new PPM portraits."""
import csv
from statistics import median
from scripts.summarize_ppm_neutral import ROOT, write
from src.evaluation.polar_lr import save_panel,read_rgb


def main():
    summary = []
    for split in ('heldout','mesh_test'):
        root = ROOT/split
        panels = {}
        methods = ['adaptive','curve','mesh','knee','mesh_knee']
        for mode in methods:
            with (root/mode/'metrics.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if r['group']=='N']
            assert len(rows)==6
            ok = {'left':set(),'right':set()}
            for r in rows:
                who,light = r['id'],r['light']
                if r['success']=='True':
                    ok[light].add(who)
                tiles = panels.setdefault(who+' '+light,[(read_rgb(root/who/'input.png'),'Source')])
                tiles.append((read_rgb(root/mode/f'{who}_{light}.png'),f"D={float(r['d']):+.3f}"))
            sims = [float(r['sface']) for r in rows if r['sface']]
            summary.append(dict(split=split,mode=mode,correct=sum(map(len,ok.values())),
                                both=len(ok['left']&ok['right']),sface=median(sims) if sims else None,
                                failed=6-len(sims)))
        save_panel(root/'mesh_compare.png',['Input',*methods],list(panels.items()),size=(164,246))
    write('mesh_summary.csv',summary)


if __name__=='__main__':
    main()
