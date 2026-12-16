"""Consenso IA 2.0: virtual research only. No wagering or predictive claims."""
import datetime as dt
import json, hashlib, math, os
from pathlib import Path
from collections import Counter
import numpy as np
from prospective_generate import GAMES, ROOT, ET, history, deadline, now, preceding, target_for, digest

OUT=Path("prospective_v2")
REPORT=Path("audit/consenso-v2")
CUTS=(10,25,50,100)
SELECT=("intervals","markov","chronos","lightgbm","lstm")
VERSION="virtual-v2.0"
def write_new(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.write("\n")
def write_report(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
def load(p):
    return json.loads(p.read_text())
def rng_for(*args):
    return np.random.default_rng(int(digest(args)[:16],16))
def verified(p,g):
    r=load(p); check=dict(r); h=check.pop("sha256")
    if digest(check)!=h or r["game"]!=g or r["target"]!=p.stem: raise ValueError("bad record "+str(p))
    if dt.datetime.fromisoformat(r["generated_utc"])>=deadline(r["target"]): raise ValueError("late record")
    m,b=GAMES[g][2:4]
    for ls in r["lines"].values():
        for l in ls:
            if len(l)!=6 or len(set(l[:5]))!=5 or not all(1<=n<=m for n in l[:5]) or not 1<=l[5]<=b:raise ValueError("bad line")
    return r
def counts(ls,m,b):
    return np.bincount([n for l in ls for n in l[:5]],minlength=m+1)[1:]/len(ls),np.bincount([l[5] for l in ls],minlength=b+1)[1:]/len(ls)
def vote(lines,weights,m,b):
    w=np.array([weights[k] for k in weights],float); w/=w.sum()
    arr=[counts(lines[k],m,b) for k in weights]
    return w@np.array([a for a,z in arr]),w@np.array([z for a,z in arr])
def top(a,z):
    return sorted((np.argsort(-a,kind="stable")[:5]+1).tolist())+[int(np.argmax(z))+1]
def sample(a,z,rng):
    def probs(v):
        v=np.asarray(v,float); v=np.maximum(v,0)+.02
        return v/v.sum()
    return sorted((rng.choice(len(a),5,replace=False,p=probs(a)).astype(int)+1).tolist())+[int(rng.choice(len(z),p=probs(z)))+1]
def variants(a,z,rng,n=4):
    ls=[]
    while len(ls)<n-1:
        l=sample(a,z,rng)
        if l not in ls and l!=top(a,z):ls.append(l)
    return ls+[top(a,z)]
def score(l,y):
    return len(set(l[:5])&set(y[:5])),int(l[5]==y[5])
def weights_for(prior,names,m,b):
    # Shrink to uniform; cap weights. Only previously resolved draws.
    obs={k:[0,0] for k in names}
    for r,y in prior:
        for k in names:
            if k in r["lines"]:
                ls=r["lines"][k]; obs[k][0]+=sum(sum(score(l,y)) for l in ls);obs[k][1]+=len(ls)
    null=25/m+1/b
    return {k:float(np.clip((v+100*null)/(n+100)/null,.75,1.25)) for k,(v,n) in obs.items()}
def stacking(prior,lines,names,m,b):
    # Regularized nonnegative-free logistic stacking, with cold start.
    if len(prior)<10:return None
    from sklearn.linear_model import LogisticRegression
    result=[]
    for special,size in ((False,m),(True,b)):
        def features(r):
            return np.array([counts(r[k],m,b)[int(special)] for k in names]).T
        xs=[];ys=[]
        for r,y in prior:
            if not set(names)<=set(r["lines"]):continue
            xs.append(features(r["lines"]))
            ys.extend(int(i in (y[5:] if special else y[:5])) for i in range(1,size+1))
        if len(xs)<10:return None
        model=LogisticRegression(C=.1,max_iter=200).fit(np.vstack(xs),ys)
        result.append(model.predict_proba(features(lines))[:,1])
    return tuple(result)
def diversify(a,z,rng,n=4):
    # Preserve deterministic modal line as fourth; other lines cover different numbers.
    anchor=top(a,z); used=Counter(anchor[:5]); bonus=Counter(anchor[5:]); out=[]
    for _ in range(n-1):
        l=top(a/(1+np.array([used[i] for i in range(1,len(a)+1)]))**2,z/(1+np.array([bonus[i] for i in range(1,len(z)+1)]))**2)
        if l in out or l==anchor:
            while l in out or l==anchor:l=sample(np.ones_like(a),np.ones_like(z),rng)
        out.append(l);used.update(l[:5]);bonus.update(l[5:])
    return out+[anchor]
def genetic(a,z,rng):
    # Evolutionary search on coverage objective, not observed future outcomes.
    anchor=top(a,z)
    def obj(ls):
        u=set(n for l in ls for n in l[:5]);v=set(l[5] for l in ls)
        return len(u)+len(v)*.3+.1*sum(a[i-1] for i in u)+.1*sum(z[i-1] for i in v)
    pop=[variants(a,z,rng) for _ in range(24)]
    for _ in range(25):
        elite=sorted(pop,key=obj,reverse=True)[:6];pop=list(elite)
        while len(pop)<24:
            p=[list(x) for x in elite[int(rng.integers(len(elite)))]]
            i=int(rng.integers(3));q=sample(a,z,rng)
            if q not in p:p[i]=q
            p[3]=anchor;pop.append(p)
    return max(pop,key=obj)
def make(g,r,prior,hist):
    m,b=GAMES[g][2:4]; day=r["target"]; lines=r["lines"]
    # Existing ensembles are comparators, not independent votes.
    names=sorted(k for k in lines if not k.startswith("ensemble"))
    a,z=vote(lines,dict.fromkeys(names,1),m,b)
    sel=[k for k in SELECT if k in names]
    if not sel:raise ValueError("missing pre-registered selective models")
    w=weights_for(prior,names,m,b)
    ad,zd=vote(lines,w,m,b); sa,sz=vote(lines,dict.fromkeys(sel,1),m,b)
    # Agreement counts each independent method once per number.
    ca=np.mean([counts(lines[k],m,b)[0]>0 for k in names],axis=0)
    cz=np.mean([counts(lines[k],m,b)[1]>0 for k in names],axis=0)
    recent=hist[-50:]; ra,rz=counts(recent,m,b)
    rng=lambda name:rng_for(VERSION,g,day,name)
    result={
      "A_equal":variants(a,z,rng("A")),
      "B_selective":variants(sa,sz,rng("B")),
      "C_adaptive":variants(ad,zd,rng("C")),
      "D_agreement":variants(ca,cz,rng("D")),
      "E_diversified":diversify(a,z,rng("E")),
      "genetic_coverage":genetic(a,z,rng("genetic")),
      "combinatorial_coverage":diversify(ad,zd,rng("comb")),
      "recent_frequency":variants(ra,rz,rng("recent")),
      "uniform_control":variants(np.ones(m),np.ones(b),rng("uniform"))}
    # Uniform control must be entirely random, not modal tie-break.
    result["uniform_control"]=[sample(np.ones(m),np.ones(b),rng("control"+str(i))) for i in range(4)]
    # Bayesian dynamic: posterior expected joint score, prior strength 100 lines.
    bw={}
    for k in names:
        trials=0; hits=0
        for old,y in prior:
            for l in old["lines"].get(k,[]):
                hits+=score(l,y)[0]; trials+=5
        p=(hits+100*5/m)/(trials+100)
        bw[k]=float(np.clip(p/(5/m),.75,1.25))
    ba,bz=vote(lines,bw,m,b);result["bayesian_dynamic"]=variants(ba,bz,rng("bayes"))
    st=stacking(prior,lines,names,m,b)
    if st is not None:result["stacking"]=variants(*st,rng("stacking"))
    # Equal-size v1 comparator, preserving first four original lines.
    for k in ("ensemble_three","ensemble_all"):
        if k in lines:result["v1_"+k]=lines[k][:4]
    return result,{"adaptive_weights":w,"bayesian_weights":bw,"selective":sel,"stacking":"fitted" if st is not None else "deferred_until_10_resolved_draws","training_draws":len(prior),"base_methods":names}
def null_mc(records,keys,m,b,seed,nsim=1000000):
    # One shared fair draw per date and simulation; retains within-portfolio overlap.
    rng=np.random.default_rng(seed); hits=np.zeros((len(keys),nsim),np.int16)
    for r,y in records:
        wm=np.zeros((len(keys),m+1),np.int16); bm=np.zeros((len(keys),b+1),np.int16)
        for j,k in enumerate(keys):
            for l in r["lines"][k]:
                for x in l[:5]:wm[j,x]+=1
                bm[j,l[5]]+=1
        for lo in range(0,nsim,20000):
            n=min(20000,nsim-lo);a=np.empty((n,5),np.int16)
            for j in range(5):
                a[:,j]=rng.integers(1,m+1,n)
                if j:
                    bad=(a[:,:j]==a[:,j,None]).any(1)
                    while bad.any():
                        a[bad,j]=rng.integers(1,m+1,int(bad.sum()))
                        bad=(a[:,:j]==a[:,j,None]).any(1)
            z=rng.integers(1,b+1,n)
            hits[:,lo:lo+n]+=wm[:,a].sum(2)+bm[:,z]
    out={}
    for j,k in enumerate(keys):
        observed=sum(sum(sum(score(l,y)) for l in r["lines"][k]) for r,y in records)
        p=(1+int((hits[j]>=observed).sum()))/(nsim+1)
        out[k]={"observed_joint":observed,"null_mean":float(hits[j].mean()),"conditional_tail_fraction":p,"interpretation":"fixed realized portfolios; descriptive, not calibrated for adaptive generation","simulations":nsim}
    return out
def sequential_evidence(records,keys,m,b):
    # Valid conditional fair-draw likelihood ratios even for adaptive portfolios.
    # Fixed mixture of four exponential tilts; each factor has conditional mean 1.
    out={}; lambdas=(.1,.25,.5,1.)
    for k in keys:
        log_e=np.zeros(len(lambdas))
        for r,y in records:
            wm=np.zeros(m);bm=np.zeros(b)
            ls=r["lines"][k]
            for l in ls:
                for n in l[:5]:wm[n-1]+=1
                bm[l[5]-1]+=1
            obs=sum(sum(score(l,y)) for l in ls)
            for j,lam in enumerate(lambdas):
                dp=np.zeros(6);dp[0]=1
                for weight in np.exp(lam*wm):
                    for i in range(5,0,-1):dp[i]+=weight*dp[i-1]
                mgf=dp[5]/math.comb(m,5)*np.exp(lam*bm).mean()
                log_e[j]+=lam*obs-math.log(mgf)
        peak=float(log_e.max())
        log_mix=peak+math.log(float(np.exp(log_e-peak).mean()))
        # 13 pre-registered portfolios, 2 lotteries, 4 planned cuts.
        # Conservative fixed-cut correction; no optional stopping claim for p.
        out[k]={"log_e_value":log_mix,"p_bound":min(1.,math.exp(-min(max(log_mix,0),700))),"p_bound_bonferroni":min(1.,104*math.exp(-min(max(log_mix,0),700)))}
    return out
def summarize(g,records):
    m,b=GAMES[g][2:4];out={}
    for r,y in records:
        for k,ls in r["lines"].items():
            a=out.setdefault(k,{"draws":0,"lines":0,"white":0,"special":0,"white_hist":[0]*6,"coverage_white_sum":0})
            a["draws"]+=1;a["lines"]+=len(ls);a["coverage_white_sum"]+=len(set(n for l in ls for n in l[:5]))
            for l in ls:
                w,s=score(l,y);a["white"]+=w;a["special"]+=s;a["white_hist"][w]+=1
    for a in out.values():
        a["expected_white"]=a["lines"]*25/m;a["expected_special"]=a["lines"]/b
        a["white_per_line"]=a["white"]/a["lines"]
    return out
def run():
    for g,(ds,start,m,b,days) in GAMES.items():
        t=now().astimezone(ET); day=target_for(g,t).isoformat()
        dates,data=history(g,(t.date()+dt.timedelta(days=1)).isoformat());actual=dict(zip(dates,data))
        originals=[]
        for p in sorted((ROOT/g).glob("*.json")):
            r=verified(p,g)
            if r["target"] in actual:originals.append((r,actual[r["target"]]))
        path=OUT/g/(day+".json");src=ROOT/g/(day+".json")
        previous=[(r,y) for r,y in originals if r["target"]<day]
        # No backfill. Only freeze when official previous draw is present.
        if len(list((OUT/g).glob("*.json")))<100 and not path.exists() and src.exists() and now()<deadline(day) and dates[-1]==preceding(g,dt.date.fromisoformat(day)).isoformat():
            r=verified(src,g); h=[v for d,v in zip(dates,data) if d<day]
            if len(h)<50:raise ValueError("insufficient history")
            ls,meta=make(g,r,previous,h)
            obj={"game":g,"target":day,"generated_utc":now().isoformat(),"deadline_et":deadline(day).isoformat(),"protocol":VERSION,"data_cutoff":dates[-1],"source_v1_sha256":r["sha256"],"history_sha256":digest([dates,data]),"metadata":meta,"lines":ls}
            if now()>=deadline(day):raise ValueError("missed cutoff")
            obj["sha256"]=digest(obj);write_new(path,obj);print("FROZEN",g,day,meta,flush=True)
        records=[]
        for p in sorted((OUT/g).glob("*.json")):
            r=verified(p,g)
            if r["target"] in actual:records.append((r,actual[r["target"]]))
        records=records[:100]
        report={"game":g,"protocol":VERSION,"resolved_draws":len(records),"metrics":summarize(g,records),"v1_all_resolved":summarize(g,originals),"pending_target":day,"cuts":{}}
        for n in CUTS:
            if len(records)<n:continue
            rs=records[:n];keys=sorted(set.intersection(*(set(r["lines"]) for r,y in rs)))
            cp=REPORT/g/("cut-"+str(n)+".json")
            if not cp.exists():
                write_new(cp,{"draws":n,"dates":[r["target"] for r,y in rs],"metrics":summarize(g,rs),"monte_carlo":null_mc(rs,keys,m,b,int(digest([VERSION,g,n])[:16],16)),"sequential_evidence":sequential_evidence(rs,keys,m,b)})
            report["cuts"][str(n)]=str(cp)
        write_report(REPORT/g/"latest.json",report);print("SCORED",g,len(records),flush=True)
if __name__=="__main__":run()
