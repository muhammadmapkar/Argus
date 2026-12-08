import pandas as pd, numpy as np
d=pd.read_csv('/mnt/project-files/argus_guide/t/results/raw_metrics_v2.csv')
ids=sorted(d.patient_id.unique()); cal_ids=set(ids[::2])
d['half']=np.where(d.patient_id.isin(cal_ids),'cal','test')
def qhat(s,a=0.1):
    n=len(s);k=min(n,int(np.ceil((n+1)*(1-a))));return np.sort(s)[k-1]
def sc(g,r='wt'):
    v=g[f'vol_pred_{r}_cm3'].values;t=g[f'vol_gt_{r}_cm3'].values;s=np.maximum(v,1);return np.abs(v-t)/s,v,t,s
W='kspace_snr3_r0.5_t5'
rows=[]
for (m,seed),g in d.groupby(['model','seed']):
    ca=g[g.half=='cal'];te=g[g.half=='test']
    qp=qhat(sc(ca)[0])
    # shifted: calibrate on clean+snr8+snr5 only
    mild=ca[~ca.condition_id.str.contains('snr3')]
    qm=qhat(sc(mild)[0])
    for c,h in te.groupby('condition_id'):
        _,v,t,s=sc(h)
        qc=qhat(sc(ca[ca.condition_id==c])[0])
        for kind,q in [('pooled',qp),('per_condition',qc),('mild_only',qm)]:
            cov=((t>=v-q*s)&(t<=v+q*s)).mean()*100
            rows.append(dict(model=m,seed=seed,condition=c,kind=kind,cov=cov,width=(2*q*s).mean()))
r=pd.DataFrame(rows); r.to_csv('conformal_3seed.csv',index=False)
p=r.groupby(['model','kind','condition'])[['cov','width']].mean().reset_index()
print(p[p.condition.isin(['clean','kspace_snr5_r1.0_t1',W])].pivot_table(index=['model','condition'],columns='kind',values=['cov','width']).round(1).to_string())
# min coverage across conditions per model/kind, mean over seeds
print(r.groupby(['model','kind','seed'])['cov'].min().groupby(['model','kind']).agg(['mean','std']).round(1))
print(r[r.condition.str.contains('snr3')].groupby(['model','kind'])['cov'].agg(['mean','min']).round(1))
print(r[r.condition.str.contains('snr3')].groupby(['model','kind'])['width'].mean().round(1))
# label-free flag: n_components_wt; target = WT abs rel err>20%
d['err']=np.abs(d.vol_pred_wt_cm3-d.vol_gt_wt_cm3)/np.maximum(d.vol_gt_wt_cm3,1)
d['big']=d.err>0.2
print('big err rate', d.groupby('model').big.mean().round(3))
fr=[]
for m in d.model.unique():
    g=d[d.model==m]; ca=g[(g.half=='cal')&(g.condition_id=='clean')]
    T=np.quantile(ca.n_components_wt,0.9)  # flag above 90th pct of clean calibration
    for c,h in g[g.half=='test'].groupby('condition_id'):
        f=h.n_components_wt>T
        fr.append(dict(model=m,condition=c,T=T,flag_rate=f.mean()*100,big_rate=h.big.mean()*100,
            sens=(f&h.big).sum()/max(h.big.sum(),1)*100, n_big=h.big.sum()))
fr=pd.DataFrame(fr); fr.to_csv('flag_pilot.csv',index=False)
print(fr[fr.condition.isin(['clean','kspace_snr5_r1.0_t1',W])].round(1).to_string())
# pooled over all conditions, for degraded only
for m in d.model.unique():
    g=d[(d.model==m)&(d.half=='test')]; T=fr[fr.model==m].T.iloc[0]; f=g.n_components_wt>T
    print(m,'T',T,'overall sens',round((f&g.big).sum()/g.big.sum()*100,1),'spec',round((~f&~g.big).sum()/(~g.big).sum()*100,1),'nbig',g.big.sum(),'n',len(g))
