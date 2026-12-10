import os,json,urllib.request,urllib.parse,hashlib
from collections import Counter
import numpy as np
import torch
model_name=os.environ["MODEL"]
torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)
def load(dataset,start,maxball,bonus):
    q=urllib.parse.urlencode({"$limit":5000,"$order":"draw_date ASC","$where":f"draw_date >= '{start}'"})
    with urllib.request.urlopen("https://data.ny.gov/resource/"+dataset+".json?"+q,timeout=60) as r:
        rows=json.load(r)
    out=[]
    dates=[]
    for row in rows:
        n=list(map(int,row["winning_numbers"].split()))
        if len(n)==5: n.append(int(row["mega_ball"]))
        if len(n)!=6 or len(set(n[:5]))!=5 or not all(1<=v<=maxball for v in n[:5]) or not 1<=n[5]<=bonus: raise ValueError(row)
        out.append(sorted(n[:5])+n[5:])
        dates.append(row['draw_date'][:10])
    return np.asarray(out),dates
if model_name=="timesfm":
    import timesfm
    model=timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=256,max_horizon=16))
    def forecast(x): return np.asarray(model.forecast(horizon=1,inputs=list(x.T.astype(np.float32)))[0]).reshape(6,-1)[:,0]
elif model_name=="chronos":
    from chronos import ChronosPipeline
    model=ChronosPipeline.from_pretrained("amazon/chronos-t5-small",device_map="cpu",torch_dtype=torch.float32)
    def forecast(x): return model.predict(torch.tensor(x.T.copy(),dtype=torch.float32),prediction_length=1,num_samples=16).median(dim=1).values.numpy().reshape(6)
else:
    from timesfm3 import TimesFM3Forecaster
    model=TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    def forecast(x): return np.array([np.asarray(model.predict(context=c,horizon=1).forecast).reshape(-1)[0] for c in x.T])
rng=np.random.default_rng(42)
def score(p,y): return [len(set(p[:5]) & set(y[:5])),int(p[5]==y[5])]
def decode(p,m,b):
    if not np.isfinite(p).all(): raise ValueError("Nonfinite forecast")
    used=[]
    for v in p[:5]:
        used.append(min((i for i in range(1,m+1) if i not in used),key=lambda i:abs(i-v)))
    return sorted(used)+[int(np.clip(round(p[5]),1,b))]
results={}
for name,ds,start,m,b in [("powerball","d6yy-54nr","2015-10-07",69,26),("megamillions","5xaw-6ayf","2025-04-08",70,24)]:
    data,dates=load(ds,start,m,b)
    cutoff={"powerball":"2023-10-02","megamillions":"2025-12-26"}[name]
    end=sum(d<cutoff for d in dates)
    data,dates=data[:end],dates[:end]
    if any(d>=cutoff for d in dates): raise ValueError("Overlap with exploratory sample")
    if len(data)<60: raise ValueError("Insufficient history")
    holdout=min(500 if name=="powerball" else 100,len(data)-60)
    scores=[]; baseline=[]; records=[]
    for i in range(len(data)-holdout,len(data)):
        p=decode(forecast(data[max(0,i-256):i]),m,b)
        scores.append(score(p,data[i]))
        records.append({'date':dates[i],'prediction':p,'actual':data[i].tolist()})
        baseline.append(score(list(rng.choice(np.arange(1,m+1),5,replace=False))+[int(rng.integers(1,b+1))],data[i]))
    sim=np.random.default_rng(2026)
    null_main=sim.hypergeometric(5,m-5,5,size=(10000,holdout)).sum(axis=1)
    null_bonus=sim.binomial(holdout,1/b,size=10000)
    observed=np.sum(scores,axis=0)
    p=[float((1+np.sum(null_main>=observed[0]))/10001),float((1+np.sum(null_bonus>=observed[1]))/10001)]
    results[name]={"draws":len(data),"holdout":holdout,"model_mean":np.mean(scores,axis=0).tolist(),"random_mean":np.mean(baseline,axis=0).tolist(),"expected_random":[25/m,1/b],"observed_totals":observed.tolist(),"null_simulations":10000,"null_95_percent_main":np.quantile(null_main,[.025,.975]).tolist(),"null_95_percent_bonus":np.quantile(null_bonus,[.025,.975]).tolist(),"p_one_sided":p,"p_bonferroni_12":[min(1,12*v) for v in p],"per_draw_scores":scores,"records":records,"history_sha256":hashlib.sha256(json.dumps([dates,data.tolist()],separators=(",",":")).encode()).hexdigest(),"historical_main_frequency":Counter(v for row in records for v in row["prediction"][:5]).most_common(),"historical_bonus_frequency":Counter(row["prediction"][5] for row in records).most_common()}
with open("evaluation-"+model_name+".json","w") as f: json.dump(results,f,indent=2)
print(json.dumps(results,indent=2))
