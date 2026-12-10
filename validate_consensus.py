"""Retrospective holdout validation; no prospective outputs or wagering."""
import json
from pathlib import Path
import numpy as np
MODELS=("chronos","timesfm","timesfm3")
data={m:json.loads(next(Path("inputs").rglob("evaluation-"+m+".json")).read_text()) for m in MODELS}
report={}
for game,m,b,cutoff in [("powerball",69,26,"2023-10-02"),("megamillions",70,24,"2025-12-26")]:
    d=[data[k][game] for k in MODELS]
    assert len({x["history_sha256"] for x in d})==1
    rows=[x["records"] for x in d]
    dates=[x["date"] for x in rows[0]]
    assert dates and dates==sorted(set(dates)) and max(dates)<cutoff
    assert all([r["date"] for r in rr]==dates for rr in rows)
    seed=2026
    def random_key():
        global seed
        seed=(1664525*seed+1013904223)&0xffffffff
        return seed
    def vote(values,maximum):
        options=[(-values.count(v),random_key(),v) for v in range(1,maximum+1)]
        return [v for _,_,v in sorted(options)]
    def score(p,y):
        return [len(set(p[:5])&set(y[:5])),int(p[5]==y[5])]
    individual={k:[] for k in MODELS}
    consensus=[]
    for group in zip(*rows):
        y=group[0]["actual"]
        assert all(r["actual"]==y for r in group)
        p=[r["prediction"] for r in group]
        assert all(len(v)==6 and len(set(v[:5]))==5 and all(1<=x<=m for x in v[:5]) and 1<=v[5]<=b for v in p)
        for k,v in zip(MODELS,p): individual[k].append(score(v,y))
        c=vote([x for v in p for x in v[:5]],m)[:5]+vote([v[5] for v in p],b)[:1]
        consensus.append(score(c,y))
    n=len(dates)
    observed=np.sum(consensus,axis=0)
    rng=np.random.default_rng(123456)
    null=np.column_stack([rng.hypergeometric(5,m-5,5,size=(10000,n)).sum(axis=1),rng.binomial(n,1/b,10000)])
    pval=(1+(null>=observed).sum(axis=0))/10001
    report[game]={"dates":[dates[0],dates[-1]],"n":n,"individual":{k:np.sum(v,axis=0).tolist() for k,v in individual.items()},"consensus":observed.tolist(),"expected":[25*n/m,n/b],"null_95":np.quantile(null,[.025,.975],axis=0).T.tolist(),"p_one_sided":pval.tolist(),"p_adjusted_4":np.minimum(1,4*pval).tolist(),"per_draw_scores":[{"date":day,"main_hits":s[0],"bonus_hit":s[1]} for day,s in zip(dates,consensus)]}
Path("validation-summary.json").write_text(json.dumps(report,indent=2))
print(json.dumps({k:{a:b for a,b in v.items() if a!="per_draw_scores"} for k,v in report.items()},indent=2))
