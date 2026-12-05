import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'font.family':'serif'})
order=['clean']+[f'kspace_snr{s}_r{r}_t{t}' for s in [8,5,3] for r in ['1.0','0.5'] for t in [1,5]]
lab=['clean']+[f'{s}/{r}/{t}' for s in [8,5,3] for r in ['1.0','0.5'] for t in [1,5]]
r=pd.read_csv('conformal_3seed.csv')
fig,ax=plt.subplots(1,2,figsize=(7.16,2.4))
sty={('M0','pooled'):('#c0392b','-','o'),('M0','mild_only'):('#c0392b','--','x'),('M1','pooled'):('#1f5fa8','-','o'),('M1','mild_only'):('#1f5fa8','--','x')}
for (m,k),(c,ls,mk) in sty.items():
    g=r[(r.model==m)&(r.kind==k)].groupby(['condition','seed'])
    cov=r[(r.model==m)&(r.kind==k)].pivot_table(index='condition',columns='seed',values='cov').reindex(order)
    wid=r[(r.model==m)&(r.kind==k)].pivot_table(index='condition',columns='seed',values='width').reindex(order)
    x=np.arange(len(order)); name=f"{m}, {'all conditions' if k=='pooled' else 'calibrated without SNR 3'}"
    ax[0].errorbar(x,cov.mean(1),yerr=cov.std(1),color=c,ls=ls,marker=mk,ms=3,lw=1,capsize=2,label=name)
    ax[1].errorbar(x,wid.mean(1),yerr=wid.std(1),color=c,ls=ls,marker=mk,ms=3,lw=1,capsize=2,label=name)
ax[0].axhline(90,color='k',lw=0.7,ls=':'); ax[0].set_ylabel('WT coverage (%)'); ax[1].set_ylabel('mean WT range width (cm$^3$)')
for a in ax:
    a.set_xticks(np.arange(len(order))); a.set_xticklabels(lab,rotation=70,fontsize=6); a.set_xlabel('SNR / r / slice mm')
    a.axvspan(8.5,12.5,color='0.92',zorder=0)
ax[0].legend(fontsize=6,loc='lower left'); plt.tight_layout(); plt.savefig('fig/conformal_coverage.png',dpi=300)
m=pd.read_csv('/mnt/project-files/argus_guide/t/tables/morpho_main.csv')
fig,ax=plt.subplots(1,3,figsize=(7.16,2.2),sharey=False)
cols={'M0':'#c0392b','M1':'#1f5fa8','M4':'#27ae60','M5':'#8e44ad','M6':'#e67e22'}
for i,reg in enumerate(['wt','tc','et']):
    for mod,c in cols.items():
        p=m[(m.model==mod)&(m.region==reg)].pivot_table(index='condition',columns='seed',values='icc_2_1').reindex(order)
        ax[i].errorbar(np.arange(13)+(list(cols).index(mod)-2)*0.08,p.mean(1),yerr=p.std(1),color=c,marker='o',ms=2.5,lw=0.9,capsize=1.5,label=mod)
    ax[i].set_title(reg.upper()); ax[i].set_xticks(range(13)); ax[i].set_xticklabels(lab,rotation=70,fontsize=5.5)
ax[0].set_ylabel('ICC(A,1), mean $\\pm$ SD over 3 seeds'); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig('fig/icc_3seed.png',dpi=300)
print('ok')
