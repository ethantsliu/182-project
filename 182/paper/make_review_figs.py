"""Regenerate review figures from archived runs.csv and sweep.log excerpts.
Sources: ethantsliu/182-project, 182/results/runs.csv,
182/results/raw/jobs/qlabs-13354/sweep.log, and
182/results/raw/bringup-1119/bench.log (overview_bench_input.csv, full-update row).
# CHANGED: THE MLP-MAPS ROW NOW USES THE COMPILED BASELINE, AS IN TRAINING,
# FROM 182/results/raw/flowmatic-compile-1124/compile_bench.log (record_compiled vs gram_eager).
The overview also uses the supplied follow-up run summary (followup_runs.csv).
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
BLUE='#0F4D92'; TEAL='#42949E'; GREY='#CFCECE'; RED='#B64342'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':1.5,'legend.frameon':False,'xtick.major.width':1.5,'ytick.major.width':1.5,'pdf.fonttype':42})
def save(fig,name):
    fig.savefig(P/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.08)
    fig.savefig(P/(name+'.pdf'),bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
def read(name):
    with open(P/name) as f: return list(csv.DictReader(f))
rows=read('paired_input.csv')
sess=np.array([int(r['session']) for r in rows]); seeds=np.array([int(r['seed']) for r in rows]);
def vals(arm,kind):
    suffix='whole_s' if kind=='whole' else 'step_ms'
    return np.array([(float(r['base_'+suffix])-float(r[arm+'_'+suffix]))*(1000 if kind=='whole' else 1193) for r in rows])
def stat(v):
    mu=v.mean(); se=v.std(ddof=1)/np.sqrt(len(v)); return mu,se,t.ppf(.975,len(v)-1)*se
for arm in ['gram','ablate']:
    for kind in ['step','whole']:
        for label,mask in [('all',np.ones(len(rows),bool)),('session3',sess==3)]:
            v=vals(arm,kind)[mask]; mu,se,ci=stat(v); print(arm,kind,label,len(v),mu,se,(mu-ci,mu+ci))
# Overview: isolated replay variability and same-scope follow-up whole-run uncertainty.
bench=read('overview_bench_input.csv')
follow=[r for r in read('followup_runs.csv') if r['status']=='measured']
fseeds=sorted({int(r['seed']) for r in follow})
ft={a:np.array([float(next(r['train_time_s'] for r in follow if int(r['seed'])==seed and r['arm']==a)) for seed in fseeds]) for a in 'ABCD'}
fig,axs=plt.subplots(1,2,figsize=(9.2,2.65),gridspec_kw={'width_ratios':[1,1.15]})
ax=axs[0]; y=np.arange(2); get=lambda k:np.array([float(r[k]) for r in bench]); v=get('base_ms')/get('alt_ms'); lo=get('base_p10')/get('alt_p90'); hi=get('base_p90')/get('alt_p10')
ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',color=BLUE,capsize=4,markersize=6,elinewidth=1.6); ax.axvline(1,color='black',lw=1,ls='--'); ax.set_yticks(y,[r['operation'] for r in bench]); ax.invert_yaxis(); ax.set_xlim(.97,1.41); ax.set_xticks([1,1.1,1.2,1.3,1.4]); ax.set_xlabel('Isolated speedup (×)'); ax.set_title('(a) Isolated MLP speedup',fontsize=13)
for i,x in enumerate(v): ax.annotate(f'{x:.2f}×',(x,i),xytext=(0,10),textcoords='offset points',ha='center',fontsize=11)
ax.set_ylim(1.45,-.55)
ax=axs[1]; labs=['Remove MLP maps','Gram-space + Triton']; y=np.arange(2); data=[1000*(ft['A']-ft['D']),1000*(ft['A']-ft['B'])]; stats=[stat(v) for v in data]
for i,((m,se,ci),col) in enumerate(zip(stats,['#6C6C6C',BLUE])):
    ax.errorbar(m,i,xerr=ci,fmt='D',color=col,capsize=4,markersize=6,elinewidth=1.6); ax.annotate(f'{m:.0f} ms',(m,i),xytext=(0,10),textcoords='offset points',ha='center',fontsize=11)
ax.axvline(0,color='black',ls='--',lw=1); ax.set_yticks(y,labs); ax.set_ylim(1.45,-.55); ax.set_xlim(-10,270); ax.set_xticks([0,100,200]); ax.set_xlabel('Whole-run saving (ms)'); ax.set_title('(b) Training-time impact',fontsize=13)
fig.tight_layout(w_pad=1.5); save(fig,'fig_overview')
# Paired per-seed savings, same units; use mean and nominal t interval, not a bar chart.
fig,axs=plt.subplots(1,2,figsize=(9.4,3.5),sharey=True)
marks={1:'o',2:'s',3:'^'}
for ax,kind,title in zip(axs,['step','whole'],['(a) Step loop (exploratory)','(b) Whole run (planned endpoint)']):
    for i,(arm,color) in enumerate([('gram',BLUE),('ablate','#6C6C6C')]):
        v=vals(arm,kind); mu,se,ci=stat(v)
        x=i+np.linspace(-.22,.12,len(v))
        for xi,vi,ss in zip(x,v,sess): ax.scatter(xi,vi,s=38,marker=marks[ss],facecolor='white',edgecolor=color,linewidth=1.4,zorder=3)
        ax.errorbar(i+.25,mu,yerr=ci,fmt='D',color=color,markersize=5,capsize=4,elinewidth=1.8,zorder=4)
    ax.axhline(0,color='black',lw=1.2,ls='--'); ax.set_xticks([0,1],['Gram-space\n(MLP only)','Remove maps\n(all groups)']); ax.set_xlim(-.42,1.43); ax.set_ylim(-65,450); ax.set_title(title,fontsize=13)
axs[0].set_ylabel('Paired saving (ms/run)')
handles=[Line2D([0],[0],marker=m,color='black',markerfacecolor='white',linestyle='none',label=f'Session {s}') for s,m in marks.items()]+[Line2D([0],[0],marker='D',color='black',linestyle='none',label='Mean (95% CI)')]
fig.legend(handles=handles,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.05),fontsize=11,columnspacing=1.4,handletextpad=.4)
fig.tight_layout(rect=(0,0,1,.9),w_pad=2); save(fig,'fig_paired_review')
# Match original sweep style. Whisker endpoints are marginal percentile-ratio envelopes.
rr=read('sweep_input.csv'); shapes=list(dict.fromkeys(r['shape'] for r in rr)); lookup={(r['shape'],r['kernel']):r for r in rr}
def dims(sh): return tuple(map(int,sh.split('x')))
thin=[s for s in shapes if dims(s)[2]==768]; wide=[s for s in shapes if dims(s)[2]!=768]
fig,axs=plt.subplots(1,2,figsize=(10.4,4.2),sharey=True,gridspec_kw={'width_ratios':[1.45,1]})
for ax,ss in zip(axs,[thin,wide]):
    for k,col,m,ls,label in [('222s',BLUE,'o','-','2 maps/restart (used in training)'),('33s',TEAL,'s','--','3 maps/restart (1/3 runs diverged)')]:
        a=[lookup[(s,k)] for s in ss]; f=lambda r,x:float(r[x]); v=np.array([f(r,'base_ms')/f(r,'alt_ms') for r in a]); lo=np.array([f(r,'base_p10')/f(r,'alt_p90') for r in a]); hi=np.array([f(r,'base_p90')/f(r,'alt_p10') for r in a]);
        x=[dims(s)[1]/dims(s)[2] for s in ss] if ax is axs[0] else np.arange(len(ss))+( -.055 if k=='222s' else .055)
        ax.errorbar(x,v,yerr=[v-lo,hi-v],color=col,marker=m,ls=ls if ax is axs[0] else 'none',lw=2,ms=6,capsize=3,elinewidth=1.2,label=label)
    ax.axhline(1,color='black',ls='--',lw=1); ax.set_ylim(.6,3.25)
axs[0].set_xscale('log',base=2); axs[0].set_xticks([1,2,4,8,16],['1','2','4','8','16']); axs[0].minorticks_off(); axs[0].set_xlabel('Rows / columns (768 columns)'); axs[0].set_ylabel('Speedup over baseline'); axs[0].axvline(2816/768,color=GREY,lw=1); axs[0].text(2816/768*1.06,.72,'MLP group',fontsize=11); axs[0].legend(loc='upper left',fontsize=10)
axs[1].set_xticks(range(len(wide)),[f'{dims(s)[1]}\n×{dims(s)[2]}' for s in wide],fontsize=11); axs[1].set_xlabel('Rows × columns'); axs[1].set_xlim(-.4,len(wide)-.6)
fig.tight_layout(); save(fig,'fig_sweep')
# Training curves, reproduced from the archived tables.md B2c summary (rounded means/SDs).
curve=read('curve_input.csv')
fig,axs=plt.subplots(2,2,figsize=(10.3,6.6),sharex='col',gridspec_kw={'height_ratios':[2.1,1]})
for j,(kind,ylab) in enumerate([('train','Training objective per token'),('val','Validation loss')]):
    a=[r for r in curve if r['kind']==kind]; x=np.array([int(r['step']) for r in a]); get=lambda k:np.array([float(r[k]) for r in a]); top,bot=axs[:,j]
    for arm,col,lab,ls in [('base',RED,'Baseline','-'),('gram',BLUE,'Gram-space','--')]:
        mu,sd=get(arm+'_mean'),get(arm+'_sd'); top.fill_between(x,mu-sd,mu+sd,color=col,alpha=.2); top.plot(x,mu,color=col,label=lab,ls=ls,lw=2,marker='o' if kind=='val' else None,ms=4)
    mu,sd=get('diff_mean'),get('diff_sd'); bot.fill_between(x,mu-sd,mu+sd,color=GREY,alpha=.8); bot.plot(x,mu,color='black',lw=1.6,marker='o' if kind=='val' else None,ms=4); bot.axhline(0,color='black',ls=':',lw=1); lim=1.25*max(abs(mu-sd).max(),abs(mu+sd).max()); bot.set_ylim(-lim,lim); bot.set_ylabel('Gram-space − baseline\n(nats/token)',fontsize=12); bot.set_xlabel('Training step'); top.set_ylabel(ylab); bot.set_xlim(-20,1214); bot.set_xticks([0,300,600,900,1194]);
    if kind=='train':
        top.set_yscale('log'); top.set_yticks([3,4,6,8,12,16],['3','4','6','8','12','16']); top.minorticks_off(); top.set_ylim(2.9,19)
        for ax in [top,bot]:
            for b in [320,681,1107,1174]: ax.axvline(b,color=GREY,lw=1,zorder=0)
    else: top.axhline(3.28,color='black',ls=':',lw=1)
axs[0,0].legend(loc='upper right',fontsize=11); fig.align_ylabels(axs[:,0]); fig.tight_layout(); save(fig,'fig_curve')
