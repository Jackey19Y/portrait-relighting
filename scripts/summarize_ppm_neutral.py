"""Paired directional response by person, retaining all failures."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path('cache/experiments/ppm_pilot')


def write(name, rows):
    with (ROOT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    people,summary = [],[]
    for mode in ('G1','scalar','pose','adaptive','combined'):
        path = ROOT/('scalar' if mode=='G1' else mode)/'metrics.csv'
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r['group']==('G1' if mode=='G1' else 'N')]
        table = {(r['id'],r['light']):float(r['d']) for r in rows}
        assert len(table)==len(rows)==12
        results = []
        for who in sorted({r['id'] for r in rows}):
            l,r = table[who,'left'],table[who,'right']
            results.append(dict(mode=mode,id=who,left=l,right=r,response=l-r,
                                correct=int(l>=.05)+int(r<=-.05),both=l>=.05 and r<=-.05))
        people.extend(results)
        scores = [float(r['sface']) for r in rows if r['sface']]
        summary.append(dict(mode=mode,correct=sum(p['correct'] for p in results),
                            both=sum(p['both'] for p in results),sface=median(scores) if scores else None,
                            failed=12-len(scores)))
    write('neutral_people.csv',people)
    write('neutral_summary.csv',summary)


if __name__=='__main__':
    main()
