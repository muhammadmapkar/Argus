import pandas as pd, numpy as np
T='/mnt/project-files/argus_guide/t/tables/'
order=['clean']+[f'kspace_snr{s}_r{r}_t{t}' for s in [8,5,3] for r in ['1.0','0.5'] for t in [1,5]]
lab=['clean']+[f'{s} / {r} / {t}' for s in [8,5,3] for r in ['1.0','0.5'] for t in [1,5]]
s=pd.read_csv(T+'stats_plus_main.csv')
out=[]
for c,l in zip(order,lab):
    a=s[(s.test=='M1')&(s.ref=='M0')&(s.condition==c)].iloc[0]; b=s[(s.test=='M4')&(s.ref=='M1')&(s.condition==c)].iloc[0]
    p=b.p_holm; ps=f'{p:.2f}' if p>=0.01 else f'{p:.3f}'
    out.append(f"{l} & ${a.mean_diff:+.3f}$ ({a.mean_ci_lo:.3f}, {a.mean_ci_hi:.3f}) & {a.cohens_dz:.2f} & {a.pct_patients_better:.0f} & ${b.mean_diff:+.4f}$ (${b.mean_ci_lo:+.4f}$, ${b.mean_ci_hi:+.4f}$) & {ps} \\\\")
open('t_effects.tex','w').write('\n'.join(out))
r=pd.read_csv('conformal_3seed.csv')
W='kspace_snr3_r0.5_t5'
out=[]
for m in ['M0','M1','M4','M5','M6']:
    g=r[r.model==m]
    def f(k,c,v='cov'): x=g[(g.kind==k)&(g.condition==c)][v]; return f"{x.mean():.1f}"
    mn=g[g.kind=='pooled'].groupby('seed')['cov'].min(); mm=g[g.kind=='mild_only'].groupby('seed')['cov'].min()
    out.append(f"{m} & {f('pooled','clean')} & {f('pooled',W)} & {mn.mean():.1f} & {f('per_condition',W)} & {f('mild_only',W)} & {mm.mean():.1f} & {f('pooled',W,'width')} \\\\")
open('t_conf.tex','w').write('\n'.join(out))
ms=pd.read_csv(T+'morpho_main.csv')
out=[]
for m in ['M0','M1','M4','M5','M6']:
    row=[m]
    for c in ['clean',W]:
        g=ms[(ms.model==m)&(ms.condition==c)&(ms.region=='wt')]
        row.append(f"{g.mae_cm3.mean():.1f} $\\pm$ {g.mae_cm3.std():.1f}")
        row.append(f"{g.icc_2_1.mean():.3f} $\\pm$ {g.icc_2_1.std():.3f}")
    for reg in ['tc','et']:
        g=ms[(ms.model==m)&(ms.condition==W)&(ms.region==reg)]
        row.append(f"{g.icc_2_1.mean():.2f} $\\pm$ {g.icc_2_1.std():.2f}")
    out.append(' & '.join(row)+' \\\\')
open('t_morpho.tex','w').write('\n'.join(out))
fe=pd.read_csv(T+'false_et.csv'); fg=pd.read_csv(T+'false_et_gate.csv')
out=[]
for m in ['M0','M1','M4','M5','M6']:
    a=fe[(fe.model==m)&(fe.condition_id=='clean')].iloc[0]; b=fe[(fe.model==m)&(fe.condition_id==W)].iloc[0]
    g=fg[fg.model==m]
    out.append(f"{m} & {a.pct_with_false_et:.0f} / {b.pct_with_false_et:.0f} & {a.mean_false_et_cm3:.1f} / {b.mean_false_et_cm3:.1f} & {fe[fe.model==m].max_false_et_cm3.max():.1f} & {g.T_cm3.iloc[0]:.1f} & ${g.gain.mean():+.4f}$ \\\\")
open('t_fet.tex','w').write('\n'.join(out))
print(open('t_effects.tex').read()); print(open('t_conf.tex').read()); print(open('t_morpho.tex').read()); print(open('t_fet.tex').read())
# ranges of M1-M0 and dz
a=s[(s.test=='M1')&(s.ref=='M0')]; print(a.mean_diff.min(),a.mean_diff.max(),a.cohens_dz.min(),a.cohens_dz.max())
b=s[(s.test=='M4')&(s.ref=='M1')]; print(b.mean_diff.min(),b.mean_diff.max(),(b.p_holm<0.05).sum(), b.pct_patients_better.min(), b.pct_patients_better.max())
c=s[(s.test=='M5')&(s.ref=='M1')]; print(c.mean_diff.min(),c.mean_diff.max(),(c.p_holm<0.05).sum())
e=s[(s.test=='M6')&(s.ref=='M1')]; print(e.mean_diff.min(),e.mean_diff.max(),(e.p_holm<0.05).sum())
