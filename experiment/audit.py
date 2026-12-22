"""Verify SUMO simulation results and generate summary reports."""

from __future__ import annotations
from pathlib import Path
import csv
import hashlib
import json
import math
import sys
import subprocess
import shutil
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

from flowygrid.report import PRIMARY, make_report, label, ordered
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent


def check(value, detail):
    if not value:
        raise ValueError(detail)


def audit(src, dest):
    subprocess.run([sys.executable, str(ROOT / 'verify.py'), str(src)], check=True)
    metrics=pd.read_csv(src/'evaluation_metrics.csv')
    checkpoints=pd.read_csv(src/'checkpoint_metrics.csv')
    train=pd.read_csv(src/'training_metrics.csv')
    config=json.loads((src/'config.json').read_text())
    capacities=config['capacities']
    policy_names = {f'stream_{cap}' for cap in capacities}
    seeds=config['seeds']
    meta=json.loads((src/'data/metadata.json').read_text())
    conditions=['normal','rush']
    n=meta['n_transitions']
    check(set(zip(train.controller,train.seed))=={
        (m,s) for m in policy_names|{'batch'} for s in seeds},'training matrix')
    check(set(zip(metrics.controller,metrics.training_seed,metrics.scenario))=={
        (m,s,d) for m in policy_names|{'batch','fixed_time'} for s in seeds for d in conditions},'evaluation matrix')
    check(set(zip(checkpoints.controller,checkpoints.training_seed,checkpoints.stage,checkpoints.scenario))=={
        (m,s,t,d) for m in policy_names for s in seeds for t in [1,2,3] for d in conditions},'checkpoint matrix')
    for row in train.itertuples():
        expected=n if row.controller=='batch' else int(row.controller.split('_')[1])
        check(row.capacity==expected,'wrong capacity')
        md=src/'models'/row.controller/str(row.seed)
        check((md/'final.zip').is_file(), f'Missing saved model in {md}')
        info=json.loads((md/'training.json').read_text())
        for key in ('capacity','stored_transitions','transitions_seen','gradient_updates','replay_allocated_bytes'):
            check(info[key]==getattr(row,key),f'Mismatch {key} in {md}')
        if row.controller!='batch':
            for stage in [1,2,3]:
                check((md/f'stage_{stage}.zip').is_file(),f'Missing checkpoint {md}')
    seen={}
    rows=[]
    slices=[]
    work=[('final',metrics), ('stage_1',checkpoints[checkpoints.stage==1]), ('stage_2',checkpoints[checkpoints.stage==2])]
    for tag, frame in work:
        for r in frame.to_dict('records'):
            base=src/'evaluation'/tag/r['controller']/str(r['training_seed'])/r['scenario']
            check(r['test_seed']==9000+r['training_seed'],f'Wrong evaluation seed {base}')
            check(r['horizon_s']==config['eval_horizon'],f'Wrong horizon {base}')
            key=(r['test_seed'],r['scenario'])
            route_hash=hashlib.sha256((base/'routes.xml').read_bytes()).hexdigest()
            check(seen.setdefault(key,route_hash)==route_hash,f'Unpaired demand {base}')
            demand={v.get('id'):(v.get('route'),float(v.get('depart')))
                    for v in ET.parse(base/'routes.xml').iter('vehicle')}
            trips={v.get('id'):v for v in ET.parse(base/'tripinfo.xml').iter('tripinfo')}
            check(set(demand)==set(trips),f'Incomplete trip log {base}')
            total=len(demand)
            inserted=complete=0
            delay=stopped=loss=0
            per_axis={'NS':[], 'EW':[]}
            for vid,(direction,departure) in demand.items():
                trip=trips[vid]
                entered=float(trip.get('depart'))>=0
                arrived=float(trip.get('arrival'))>=0
                wait=float(trip.get('waitingTime')) if entered else 0
                depart=float(trip.get('departDelay')) if entered else max(0,r['horizon_s']-departure)
                if entered:
                    loss+=float(trip.get('timeLoss'))
                inserted+=int(entered)
                complete+=int(arrived)
                stopped+=wait
                delay+=wait+depart
                per_axis['NS' if direction in ('N','S') else 'EW'].append((wait+depart, arrived))
            q=pd.read_csv(base/'queue_trace.csv')
            check(np.array_equal(q.simulation_second, np.arange(5,r['horizon_s']+1,5)), f'Queue times {base}')
            m={'scheduled':total,'completed':complete,'inserted':inserted,PRIMARY:delay/total,
               'mean_wait_inserted_s':stopped/inserted,'mean_time_loss_inserted_s':loss/inserted,
               'completion_rate':complete/total,'mean_queue_veh':q.queued_vehicles.mean(),
               'max_queue_veh':q.queued_vehicles.max(),'throughput_veh_per_h':complete*3600/r['horizon_s'],
               'unfinished_inserted':inserted-complete,'uninserted':total-inserted,
               'reward_sum':-q.queued_vehicles.sum()}
            for k,v in m.items():
                check(math.isclose(float(v),float(r[k]),rel_tol=1e-8,abs_tol=1e-7), f'{base} mismatch in {k}')
            if tag=='final' and r['controller'] in policy_names:
                match=checkpoints[(checkpoints.training_seed==r['training_seed'])&
                    (checkpoints.controller==r['controller'])&(checkpoints.stage==3)&
                    (checkpoints.scenario==r['scenario'])].iloc[0]
                check(all(math.isclose(float(v),float(match[k]),rel_tol=1e-8,abs_tol=1e-7)
                          for k,v in m.items()), 'Final and stage 3 disagree')
            rows.append([tag,r['controller'],r['test_seed'],r['scenario'],total,route_hash])
            for axis,values in per_axis.items():
                if not values:
                    continue
                slices.append(dict(stage=tag,controller=r['controller'],training_seed=r['training_seed'],
                    test_seed=r['test_seed'],scenario=r['scenario'],axis=axis,scheduled=len(values),
                    mean_delay_s=np.mean([a for a,b in values]),completion_rate=np.mean([b for a,b in values])))
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'data').mkdir(exist_ok=True)
    for f in ['config.json','training_metrics.csv','evaluation_metrics.csv','checkpoint_metrics.csv','data/metadata.json','ENVIRONMENT.txt']:
        if (src/f).is_file():
            shutil.copyfile(src/f,dest/f)
    pd.DataFrame(rows,columns=['stage','controller','test_seed','scenario','vehicles','route_sha256']).to_csv(dest/'audit.csv',index=False)
    pairs=pd.DataFrame(slices)
    pairs.to_csv(dest/'directions.csv', index=False)
    make_report(dest)
    plot_points(metrics, dest)
    from flowygrid.signals import describe_signals
    describe_signals(src/"evaluation"/"final",metrics,dest)
    point_summary=metrics.groupby(['scenario','controller'])[PRIMARY].agg(['mean','std','min','max'])
    point_summary.to_csv(dest/'delay_summary.csv')
    by_stage=checkpoints.groupby(['scenario','stage','controller'])[PRIMARY].agg(['mean','std'])
    by_stage.to_csv(dest/'checkpoint_summary.csv')
    # A reduction relative to another buffer is a paired comparison; report the raw differences.
    d=metrics.pivot(index=['scenario','test_seed'], columns='controller',values=PRIMARY)
    for name in ordered(policy_names):
        d[name+'_minus_batch_s']=d[name]-d.batch
    d[f'largest_minus_smallest_s']=d[f'stream_{max(capacities)}']-d[f'stream_{min(capacities)}']
    d.to_csv(dest/'paired_delay_s.csv')
    h=hashlib.sha256((src/'data/transitions.csv').read_bytes()).hexdigest()
    lines=[f'Audited {len(rows)} distinct SUMO episodes including {len(metrics)} final tests and {len(rows)-len(metrics)} checkpoint tests.',
           f'{n} training transitions. Training log SHA-256 = {h}',
           'Per-vehicle trip data and sampled queue traces agree with all episode aggregates.',
           'Verified complete scenario matrices, demand matching and stage 3 reuse.',
           'Training compute is checked from the saved counters. This is a consistency audit, not a rerun.',
           'Source = '+('saved Linux reference' if 'reference_run' in src.parts else 'local execution')]
    (dest/'AUDIT.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))
    print(point_summary.round(2).to_string())


def plot_points(df,dest):
    names=ordered(df.controller.unique())
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    offsets=np.linspace(-.16,.16,len(df.training_seed.unique()))
    for ax,scenario in zip(axes,['normal','rush']):
        frame=df[df.scenario==scenario].sort_values('training_seed')
        for j,seed in enumerate(sorted(frame.training_seed.unique())):
            sub=frame[frame.training_seed==seed].set_index('controller').loc[names]
            ax.scatter(sub[PRIMARY], np.arange(len(names))+offsets[j],s=45,
                       color=['#067c73','#d65325','#5e58af'][j%3],label=f'Seed {seed}',zorder=3)
        m=frame.groupby('controller')[PRIMARY].mean().loc[names]
        ax.scatter(m,np.arange(len(names)),marker='|',s=235,c='#101827',linewidths=2,label='Mean',zorder=4)
        ax.set_yticks(range(len(names)),[label(n) for n in names])
        ax.set_xlabel('Seconds per scheduled vehicle')
        ax.set_title('Balanced traffic' if scenario=='normal' else 'East–west rush',loc='left',fontweight='bold')
        ax.set_xlim(left=0)
        ax.margins(y=.14)
        ax.grid(axis='x',alpha=.22)
        ax.spines[['left','right','top']].set_visible(False)
        ax.tick_params(length=0,pad=7)
    axes[0].invert_yaxis()
    fig.subplots_adjust(top=.80,bottom=.21,left=.14,right=.97,wspace=.14)
    fig.suptitle('Observed stopped time and departure delay by paired run',fontsize=16,x=.14,ha='left',fontweight='bold')
    axes[0].legend(loc='upper left',bbox_to_anchor=(-.02,-.20),ncol=4,frameon=False)
    fig.savefig(dest/'figures/04_seed_variability.png',dpi=165,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    source=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'runs/full'
    destination=ROOT/'results'/('reference' if 'reference_run' in source.parts else source.name)
    check(source!=destination,'Keep raw output separate from results')
    audit(source,destination)
