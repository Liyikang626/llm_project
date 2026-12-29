"""Prespecified follow-up selection on final reloaded NLL. Summarize each weight seed separately."""
from pathlib import Path
import json, math, argparse, csv, statistics, subprocess, sys
from collect import evaluation, require, csv_dump, REF_C, REF_C_JOB
root=Path(__file__).resolve().parent
plan=root/'report'/'selection.json'
def rows(p):
    with p.open() as f: return list(csv.DictReader(f))

def choose(data, paired):
    val={r['mode']:float(r['val_loss']) for r in data if r['val_loss']!='' and int(r['logged_step'])==3815}
    if set(val)!=set('ABCDEFGH'):
        return dict(complete=False,repeat=False,missing=sorted(set('ABCDEFGH')-val.keys()))
    ref=min('ABC',key=val.get)
    new=min('DEFGH',key=val.get)
    ci=next(r for r in paired if r['mode']==new and r['reference']==ref)
    delta=val[new]-val[ref]
    require(math.isclose(float(ci['delta']),delta,abs_tol=1.e-10),'wrong paired diff')
    return dict(complete=True,reference=ref,candidate=new,delta=delta,
                paired_row_lower=float(ci['p025']),paired_row_upper=float(ci['p975']),
                repeat=delta<=0 or float(ci['p025'])<=0,
                model_seeds=[43,44],data_seed=42)

def export_params(seed):
    base=root/'report'/f's{seed}'
    all_rows=[]
    for row in rows(base/'summary.csv'):
        m=row['mode']
        if m not in 'EFGH' or not row['job']: continue
        run=root/'runs'/m/f's{seed}'/row['job']
        recipe=json.loads((run/'recipe.json').read_text())
        f=run/'bias.jsonl'
        if not f.is_file(): continue
        for line in f.open():
            if not line.endswith('\n'): break
            a=json.loads(line)
            for layer,heads in zip((1,2,3,5,6),a['params'],strict=True):
                require(len(heads)==12,'not 12 heads')
                for h,z in enumerate(heads):
                    out=dict(mode=m,seed=seed,step=a['step'],layer=layer,head=h,slope='',u='',v='',delta='',omega='',window_angle='',period='',amplitude='')
                    if m=='E': out['slope']=recipe['initial_slopes'][h]*math.exp(z[0])
                    else:
                        w=recipe['initial_omega']*math.exp(z[2] if m=='H' else 0.)
                        out.update(u=z[0],v=z[1],delta=z[2] if m=='H' else '',omega=w,
                                   window_angle=512*w,period=2*math.pi/w,amplitude=math.hypot(*z[:2]))
                    all_rows.append(out)
    if all_rows:
        csv_dump(base/'parameters.csv',all_rows[0].keys(),all_rows)
        csv_dump(base/'parameters_final.csv',all_rows[0].keys(),[r for r in all_rows if r['step']==3815])

def collect(seed,plot=True):
    out=root/'report'/f's{seed}'
    cmd=[sys.executable,'-B',str(root/'collect.py'),'--seed',str(seed)]
    subprocess.run(cmd+['--no-plot'],check=True)
    export_params(seed)
    if plot: subprocess.run(cmd, check=True,stdout=subprocess.DEVNULL)
    return rows(out/'summary.csv')

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--stage',choices=['screen','followup','refresh'],default='refresh')
    arg.add_argument('--no-plot',action='store_true')
    a=arg.parse_args()
    if a.stage in ('screen','refresh'):
        data=collect(42,not a.no_plot)
        x=choose(data,rows(plan.parent/'s42'/'paired.csv'))
        print(json.dumps(x))
        if a.stage=='screen':
            require(x['complete'],'Incomplete screen. No confirmation runs will start.')
            if plan.exists(): require(json.loads(plan.read_text())==x,'selection already frozen')
            else: plan.write_text(json.dumps(x,indent=2)+'\n')
    if a.stage=='followup' or (a.stage=='refresh' and plan.exists()):
        x=json.loads(plan.read_text())
        if not x['repeat']: return
        results=[]
        for seed in [42,43,44]:
            if seed!=42: collect(seed,not a.no_plot)
            data={r['mode']:r for r in rows(plan.parent/f's{seed}'/'summary.csv')}
            r,c=[data[x[k]] for k in ('reference','candidate')]
            if '' in (r['val_loss'],c['val_loss']):continue
            delta=float(c['val_loss'])-float(r['val_loss'])
            results.append(dict(seed=seed,reference=r['mode'],candidate=c['mode'],ref_loss=r['val_loss'],
                                new_loss=c['val_loss'],delta=delta,selection_seed=(seed==42)))
        if results: csv_dump(plan.parent/'replication.csv',results[0].keys(),results)
        if a.stage=='followup':require(len(results)==3,'missing paired training runs')
        if len(results)==3:
            ds=[v['delta'] for v in results]
            summary=dict(mean_holdout_delta=statistics.mean(ds[1:]),mean_all_delta=statistics.mean(ds),
                         sd_all_delta=statistics.stdev(ds),wins_holdout=sum(x<0 for x in ds[1:]))
            (plan.parent/'replication.json').write_text(json.dumps(summary,indent=2)+'\n')
            print(summary)
if __name__=='__main__':main()
