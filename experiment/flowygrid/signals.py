"""Summarize the requested action and applied phase separately."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from .report import label,ordered


def describe_signals(root, final, dest):
    rows=[]
    traces=[]
    for r in final.itertuples():
        if r.controller=='fixed_time':
            continue
        path=root/r.controller/str(r.training_seed)/r.scenario/'signals.csv'
        if not path.exists():
            return
        d=pd.read_csv(path)
        assert len(d)==r.horizon_s//5
        rows.append(dict(controller=r.controller, training_seed=r.training_seed, scenario=r.scenario,
             decisions=len(d),requests_EW=(d.requested==1).sum(),
             EW_green_at_decision_end=(d.after=='rGrG').sum(),
             changes=(d.before!=d.after).sum(),guard_overrides=(d.requested!=d.after_guard).sum()))
        d['controller']=r.controller
        d['training_seed']=r.training_seed
        d['scenario']=r.scenario
        traces.append(d)
    alltraces=pd.concat(traces,ignore_index=True)
    alltraces.to_csv(dest/'signal_traces.csv', index=False)
    pd.DataFrame(rows).to_csv(dest/'signal_counts.csv',index=False)
    names=ordered(alltraces.controller.unique())
    seeds=sorted(alltraces.training_seed.unique())
    duration=min(180,alltraces.end_s.max())
    fig, axes=plt.subplots(len(seeds),2,figsize=(12,2.05*len(seeds)+1.5),squeeze=False)
    for j,seed in enumerate(seeds):
        for i,stage in enumerate(['normal','rush']):
            ax=axes[j,i]
            subset=alltraces[(alltraces.scenario==stage)&(alltraces.training_seed==seed)]
            for k,name in enumerate(names):
                d=subset[(subset.controller==name)&(subset.end_s<=duration)]
                colors=d.after.map({'GrGr':'#086d82','rGrG':'#e2a33a'})
                ax.scatter(d.end_s,[k]*len(d),c=colors,s=61,marker='s',linewidths=0)
            ax.set_xlim(0,duration+5)
            ax.set_ylim(len(names)-.4,-.6)
            ax.set_yticks(range(len(names)),[label(x) for x in names])
            ax.set_xticks(range(0,duration+1,30))
            ax.tick_params(length=0,pad=6,labelsize=9)
            ax.spines[:].set_visible(False)
            if i==0:
                ax.set_ylabel('Seed '+str(seed),fontweight='bold',labelpad=10)
            if j==0:
                ax.set_title('Balanced traffic' if i==0 else 'East–west rush',loc='left',fontweight='bold')
            if j==len(seeds)-1:
                ax.set_xlabel('Simulated seconds')
    fig.subplots_adjust(left=.115,right=.99,top=.83,bottom=.11,wspace=.24,hspace=.4)
    fig.suptitle('Which direction actually received green?', x=.04,y=.985,ha='left',fontsize=16,weight='bold')
    fig.text(.04,.922,'Samples at five-second boundaries. Yellow intervals between samples are omitted.',fontsize=10)
    fig.legend(handles=[Patch(color='#086d82',label='North–south'),Patch(color='#e2a33a',label='East–west')],
               loc='upper right',bbox_to_anchor=(.99,.99),ncol=2,frameon=False)
    (dest/'figures').mkdir(exist_ok=True)
    fig.savefig(dest/'figures/05_applied_signals.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
