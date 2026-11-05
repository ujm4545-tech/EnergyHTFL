"""Plot observed validation accuracy against energy at the same evaluation."""
import argparse
import csv
import json
from pathlib import Path


def collect(folder):
    points={}
    csv.field_size_limit(100_000_000)
    # Only the active model ledger; archived failed-attempt CSVs must not enter
    # the current trajectory. Checkpoint histories below take precedence.
    for p in folder.glob('models/*/*/roundlog*.csv'):
        with p.open(newline='',encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r.get('evaluation_split')!='validation':continue
                n=int(r['completed_training_cycles_at_evaluation'])
                if n>0:points[n]=(float(r['accuracy_cumulative_system_energy_j'])/1000,100*float(r['validation_acc']))
    for p in sorted(folder.glob('stage*.pt.result.json'),key=lambda x:int(x.name.split('.')[0][5:])):
        r=json.loads(p.read_text(encoding='utf-8-sig'))
        if r.get('status')!='stage_complete':continue
        for e in [*r.get('evaluations',[]),r]:
            n=int(e['completed_training_cycles'])
            if n>0:points[n]=(float(e['accuracy_cumulative_system_energy_j'])/1000,100*float(e['validation_accuracy']))
    return [(n,*points[n]) for n in sorted(points)]


def committed_cycles(folder):
    last=0
    for p in folder.glob('stage*.pt.result.json'):
        r=json.loads(p.read_text(encoding='utf-8-sig'))
        if r.get('status')=='stage_complete' and r.get('evaluation_split')=='validation':
            last=max(last,int(r['completed_training_cycles']))
    return last


def collect_full_pool(folder):
    points={}
    for path in (folder/'full_pool').glob('stage*.json'):
        result=json.loads(path.read_text(encoding='utf-8-sig'))
        if result.get('status')!='complete' or result.get('evaluation')!='original_full_pool':
            continue
        points[int(result['completed_training_cycles'])]=(
            float(result['training_validation_gpu_energy_j'])/1000,float(result['accuracy_pct']))
    return [(n,*points[n]) for n in sorted(points)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path(__file__).parent/'outputs')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--split',choices=('full','validation'),default='full')
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=args.output or args.input/'figures'
    output.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8.6,5.2),layout='constrained')
    methods=[('fedproto','FedProto','#526276'),('pasp','+ PASP','#1579B8'),
             ('eats','+ EATS','#D97706'),('pasp_eats','+ PASP + EATS','#8D4FAD')]
    rows=[]
    for method,label,color in methods:
        folder=args.input/method
        pts=collect_full_pool(folder) if args.split=='full' else collect(folder)
        if not pts:continue
        complete=(folder/'final_test.json').exists()
        committed=max(p[0] for p in pts) if args.split=='full' else committed_cycles(folder)
        saved=[p for p in pts if p[0]<=committed]
        live=[p for p in pts if p[0]>committed]
        if saved:
            ax.plot([p[1] for p in saved],[p[2] for p in saved],color=color,lw=2,
                    marker='o' if args.split=='full' else None,
                    label=label+('' if complete else ' (partial)'))
        if live:
            tail=([saved[-1]] if saved else [])+live
            ax.plot([p[1] for p in tail],[p[2] for p in tail],color=color,lw=1.8,
                    linestyle='--',marker='.' if len(tail)==1 else None,
                    label=label+' (provisional)')
        rows.extend({'method':method,'round':n,'gpu_energy_kj':e,'accuracy_pct':a,'evaluation_split':args.split,
                     'status':'checkpoint' if n<=committed else 'provisional'} for n,e,a in pts)
    if not rows:raise SystemExit('No results for this split. Complete run.py/evaluate.py, or use --split validation for training progress.')
    ax.set(xlabel='Cumulative training + validation GPU energy (kJ)',
           ylabel='Accuracy on original evaluation pool (%)' if args.split=='full' else 'Validation accuracy (%)',
           title='Energy-aware heterogeneous federated learning',ylim=(0,100))
    ax.grid(alpha=.2);ax.legend();ax.spines[['top','right']].set_visible(False)
    note=('Frozen checkpoint evaluations; lines are visual guides. Extra full-pool evaluation energy is excluded.'
          if args.split=='full' else 'Solid: checkpoint history. Dashed: provisional live points. Retry overhead excluded; no smoothing.')
    fig.text(.5,.005,note,ha='center',fontsize=8)
    stem='energy_accuracy' if args.split=='full' else 'energy_accuracy_validation'
    for ext in ['png','pdf','svg']:fig.savefig(output/f'{stem}.{ext}',dpi=220)
    with (output/f'{stem}.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(output.resolve())


if __name__=='__main__':main()
