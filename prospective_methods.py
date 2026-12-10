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
