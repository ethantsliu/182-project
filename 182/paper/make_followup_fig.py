from pathlib import Path
import csv
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
rows=[r for r in csv.DictReader((P/'followup_runs.csv').open()) if r['status']=='measured']
seeds=sorted({int(r['seed']) for r in rows}); T={a:np.array([float(next(r['train_time_s'] for r in rows if int(r['seed'])==s and r['arm']==a)) for s in seeds]) for a in 'ABCD'}
assert all(sorted(int(r['position']) for r in rows if r['arm']==a)==[1,2,3,4] for a in T)
contrasts=[('MLP maps removed (A−D)','A','D'),('Gram-space cuBLAS (A−C)','A','C'),('Triton increment (C−B)','C','B'),('Gram-space Triton (A−B)','A','B')]
summary=[]
for a in T:
 v=[float(r['val_loss']) for r in rows if r['arm']==a]; summary.append(f'{a}: mean {T[a].mean():.6f}, population SD {T[a].std():.6f}, loss mean {np.mean(v):.6f}, max loss {max(v):.6f}')
for lab,a,b in contrasts:
 d=1000*(T[a]-T[b]); m=d.mean(); se=d.std(ddof=1)/np.sqrt(len(d)); q=t.ppf(.975,len(d)-1)*se; summary.append(f'{lab}: {d.round(1)}; mean {m:.3f}, SE {se:.3f}, CI [{m-q:.3f}, {m+q:.3f}], p {2*t.sf(abs(m/se),len(d)-1):.5f}')
ratio=(T['A']-T['B'])/(T['A']-T['D']); summary.append(f'Headroom per-seed ratios: {ratio}; mean {ratio.mean():.6f}; ratio of means {(T["A"]-T["B"]).mean()/(T["A"]-T["D"]).mean():.6f}')
(P/'followup_stats.txt').write_text('\n'.join(summary)+'\n'); print('\n'.join(summary))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':1.3,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(8.4,2.65)); colors=['#6C6C6C','#42949E','#3775BA','#0F4D92']; marks=['o','s','^','v']
for i,((lab,a,b),col) in enumerate(zip(contrasts,colors)):
 d=1000*(T[a]-T[b]); m=d.mean(); se=d.std(ddof=1)/2; q=t.ppf(.975,3)*se
 for j,(x,mark) in enumerate(zip(d,marks)): ax.scatter(x,i+(-.22+j*.10),marker=mark,facecolors='white',edgecolors=col,s=32,linewidths=1.2,zorder=3)
 ax.errorbar(m,i+.24,xerr=q,fmt='D',color=col,capsize=3,markersize=4,zorder=4)
ax.axvline(0,color='black',ls='--',lw=1); ax.set_yticks(range(4),[v[0] for v in contrasts]); ax.set_ylim(3.55,-.55); ax.set_xlim(-45,265); ax.set_xlabel('Paired whole-run saving (ms)'); ax.set_xticks([-40,0,50,100,150,200,250]); fig.tight_layout();
for ext in ['png','pdf']: fig.savefig(P/f'fig_followup.{ext}',dpi=300,bbox_inches='tight')
