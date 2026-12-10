"""Retrospective comparison on the same frozen dates as run 48619210663.
All methods use only earlier draws. This is an audit, not a live prediction service.
"""
import json, hashlib, urllib.request, urllib.parse
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)
ARCH=json.loads(Path("audit/foundation-history.json").read_text())
BASE=("chronos","timesfm","timesfm3")
ML=("random_forest","xgboost","lightgbm","lstm")
OTHER=("arima_1_0_0","markov","bayesian","historical_frequency","weighted_frequency","intervals")
ALL=BASE+ML+OTHER
def load(ds,start,end,m,b):
    q=urllib.parse.urlencode({"$limit":5000,"$order":"draw_date ASC","$where":f"draw_date >= '{start}' AND draw_date < '{end}'"})
    with urllib.request.urlopen("https://data.ny.gov/resource/"+ds+".json?"+q,timeout=90) as r: raw=json.load(r)
    dates=[]; data=[]
    for row in raw:
        n=list(map(int,row["winning_numbers"].split()))
        if len(n)==5:n.append(int(row["mega_ball"]))
        assert len(n)==6 and len(set(n[:5]))==5 and all(1<=x<=m for x in n[:5]) and 1<=n[5]<=b
        dates.append(row["draw_date"][:10]);data.append(sorted(n[:5])+n[5:])
    assert dates==sorted(set(dates))
    return dates,np.array(data)
def decode(p,m,b):
    assert np.isfinite(p).all()
    used=[]
    for v in p[:5]:used.append(min((i for i in range(1,m+1) if i not in used),key=lambda i:abs(i-v)))
    return sorted(used)+[int(np.clip(round(float(p[5])),1,b))]
def rank(main,bonus,rng):
    def top(s,k):
        order=np.lexsort((rng.random(len(s)),-np.asarray(s)))
        return (order[:k]+1).tolist()
    return sorted(top(main,5))+top(bonus,1)
def indicator(h,m,b):
    return (np.eye(m,dtype=np.float32)[h[:,:5]-1].sum(1),np.eye(b,dtype=np.float32)[h[:,5]-1])
def markov(z):
    prev=z[:-1];next_=z[1:]; last=z[-1]
    return ((next_*(prev==last)).sum(0)+1)/((prev==last).sum(0)+2)
def interval(z):
    scores=[]
    for col in z.T:
        hits=np.flatnonzero(col)
        if not len(hits):scores.append(1/(len(col)+2));continue
        gap=len(col)-1-hits[-1]; spans=np.diff(hits)
        scores.append((1+np.count_nonzero(spans==gap+1))/(2+np.count_nonzero(spans>=gap+1)))
    return np.array(scores)
def ar1(h):
    x=h[:-1].astype(float);y=h[1:].astype(float)
    xm=x.mean(0);ym=y.mean(0)
    phi=np.clip(((x-xm)*(y-ym)).sum(0)/np.maximum(((x-xm)**2).sum(0),1e-9),-.98,.98)
    return ym+phi*(h[-1]-xm)
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__();self.lstm=torch.nn.LSTM(6,16,batch_first=True);self.out=torch.nn.Linear(16,6)
    def forward(self,x):return self.out(self.lstm(x)[0][:,-1])
def fit(h,m,b):
    scale=np.array([m]*5+[b],dtype=np.float32)
    h=h[-512:];x=np.array([h[j-8:j] for j in range(8,len(h))],dtype=np.float32)/scale
    y=h[8:].astype(np.float32)/scale
    xf=x.reshape(len(x),-1); models={}
    models["random_forest"]=RandomForestRegressor(n_estimators=64,max_depth=7,min_samples_leaf=4,n_jobs=2,random_state=42).fit(xf,y)
    for name,cls in [("xgboost",XGBRegressor),("lightgbm",LGBMRegressor)]:
        models[name]=[cls(n_estimators=48,max_depth=3,learning_rate=.07,n_jobs=1,random_state=42,verbosity=0 if name=="xgboost" else -1).fit(xf,y[:,k]) for k in range(6)]
    net=Net();opt=torch.optim.Adam(net.parameters(),lr=.005);xt=torch.tensor(x);yt=torch.tensor(y)
    for epoch in range(12):
        for ix in torch.randperm(len(x)).split(64):
            opt.zero_grad();loss=torch.nn.functional.mse_loss(net(xt[ix]),yt[ix]);loss.backward();opt.step()
    models["lstm"]=net.eval()
    return models,scale
def ml_predict(models,scale,h,m,b):
    x=h[-8:].astype(np.float32)/scale;xf=x.reshape(1,-1)
    result={"random_forest":models["random_forest"].predict(xf)[0]}
    for name in ("xgboost","lightgbm"):result[name]=np.array([f.predict(xf)[0] for f in models[name]])
    with torch.no_grad():result["lstm"]=models["lstm"](torch.tensor(x[None])).numpy()[0]
    return {k:decode(v*scale,m,b) for k,v in result.items()}
def score(p,y):return [len(set(p[:5])&set(y[:5])),int(p[5]==y[5])]
def vote(preds,m,b,rng):
    return rank(np.bincount([v for p in preds for v in p[:5]],minlength=m+1)[1:],np.bincount([p[5] for p in preds],minlength=b+1)[1:],rng)
report={}
for game,ds,start,end,m,b in [("powerball","d6yy-54nr","2015-10-07","2026-12-10",69,26),("megamillions","5xaw-6ayf","2025-04-08","2026-12-09",70,24)]:
    dates,data=load(ds,start,end,m,b)
    fingerprint=hashlib.sha256(json.dumps([dates,data.tolist()],separators=(",",":")).encode()).hexdigest()
    for name in BASE:assert ARCH[name][game]["history_sha256"]==fingerprint,("Data revision",game,name,fingerprint)
    maps={name:{r["date"]:r for r in ARCH[name][game]["records"]} for name in BASE}
    test=list(maps[BASE[0]])
    assert all(list(maps[name])==test for name in BASE)
    idx={d:i for i,d in enumerate(dates)}
    rng=np.random.default_rng(2026);control=np.random.default_rng(42)
    seed=2026
    def legacy_vote(values,maximum):
        global seed
        options=[]
        for v in range(1,maximum+1):
            seed=(1664525*seed+1013904223)&0xffffffff
            options.append((-values.count(v),seed,v))
        return [v for _,_,v in sorted(options)]
    scores={k:[] for k in ALL+("ensemble_three","ensemble_all","random_control")}
    per_draw=[]
    for j,day in enumerate(test):
        i=idx[day];h=data[:i];y=data[i].tolist();recent=h[-256:]
        assert i>=60
        preds={}
        for name in BASE:
            row=maps[name][day];assert row["actual"]==y;preds[name]=row["prediction"]
        if j%25==0:models,scale=fit(h,m,b)
        preds.update(ml_predict(models,scale,h,m,b))
        preds["arima_1_0_0"]=decode(ar1(recent),m,b)
        a,z=indicator(h,m,b);ar,zr=indicator(recent,m,b)
        preds["markov"]=rank(markov(ar),markov(zr),rng)
        preds["historical_frequency"]=rank(a.sum(0),z.sum(0),rng)
        w=np.exp(-np.arange(len(ar)-1,-1,-1)/64)
        preds["weighted_frequency"]=rank(w@ar,w@zr,rng)
        preds["bayesian"]=rank(rng.beta(ar.sum(0)+1,len(ar)-ar.sum(0)+1),rng.beta(zr.sum(0)+1,len(zr)-zr.sum(0)+1),rng)
        preds["intervals"]=rank(interval(ar),interval(zr),rng)
        preds["ensemble_three"]=legacy_vote([v for k in BASE for v in preds[k][:5]],m)[:5]+legacy_vote([preds[k][5] for k in BASE],b)[:1]
        preds["ensemble_all"]=vote([preds[k] for k in ALL],m,b,rng)
        preds["random_control"]=sorted(control.choice(np.arange(1,m+1),5,replace=False).tolist())+[int(control.integers(1,b+1))]
        daily={k:score(p,y) for k,p in preds.items()}
        for k,v in daily.items():scores[k].append(v)
        per_draw.append({"date":day,"actual":y,"predictions":preds,"scores":daily})
        if j%50==0:print(game,j,"/",len(test),flush=True)
    n=len(test);sim=np.random.default_rng(123456)
    null=np.column_stack([sim.hypergeometric(5,m-5,5,size=(10000,n)).sum(1),sim.binomial(n,1/b,10000)])
    stats={}
    for k,v in scores.items():
        obs=np.sum(v,axis=0)
        p=(1+(null>=obs).sum(0))/10001
        stats[k]={"hits":obs.tolist(),"p_one_sided":p.tolist(),"p_adjusted_60":np.minimum(1,60*p).tolist()}
    report[game]={"n":n,"dates":[test[0],test[-1]],"history_sha256":fingerprint,"expected":[25*n/m,n/b],"null_95":np.quantile(null,[.025,.975],axis=0).T.tolist(),"methods":stats,"per_draw_scores":per_draw}
def summarize(rows, methods):
    actual=Counter(v for r in rows for v in r["actual"][:5])
    main=Counter(v for r in rows for k in methods for v in r["predictions"][k][:5])
    bonus=Counter(r["predictions"][k][5] for r in rows for k in methods)
    def ranked(c):return [[int(v),int(n)] for v,n in sorted(c.items(),key=lambda x:(-x[1],x[0]))]
    per_method={}
    for k in methods:
        per_method[k]={"main":ranked(Counter(v for r in rows for v in r["predictions"][k][:5])),"bonus":ranked(Counter(r["predictions"][k][5] for r in rows))}
    return {"draws":len(rows),"methods":list(methods),"main":ranked(main),"bonus":ranked(bonus),"actual_main":ranked(actual),"actual_bonus":ranked(Counter(r["actual"][5] for r in rows)),"per_method":per_method}
summary={}
for game,r in report.items():
    rows=r["per_draw_scores"]
    summary[game]={"all_13":summarize(rows,ALL),"other_10":summarize(rows,ML+OTHER),"foundation_3":summarize(rows,BASE),"recent_20_all_13":summarize(rows[-20:],ALL),"recent_20_other_10":summarize(rows[-20:],ML+OTHER),"last_draw":rows[-1],"dates":r["dates"],"history_sha256":r["history_sha256"],"stats":r["methods"]}
out=Path("audit/individual-selections")
out.mkdir(parents=True,exist_ok=True)
(out/"retrospective-predictions.json").write_text(json.dumps(report,separators=(",",":")))
(out/"consensus-rankings.json").write_text(json.dumps(summary,indent=2))
for game,r in summary.items():
    for group in ("other_10","all_13","recent_20_all_13"):
        print("RANKING",game,group,json.dumps({k:r[group][k][:20] for k in ("main","bonus","actual_main")}),flush=True)

print(json.dumps({g:{k:v for k,v in r.items() if k!="per_draw_scores"} for g,r in report.items()},indent=2))
