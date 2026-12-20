"""Virtual prospective experiment; no real-money wagering."""
import csv, datetime as dt, hashlib, io, json, os, random, sys, time, urllib.error, urllib.parse, urllib.request
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo
GAMES={"powerball":("d6yy-54nr","2015-10-07",69,26,(0,2,5)),
       "megamillions":("5xaw-6ayf","2025-04-08",70,24,(1,4))}
BASE=("chronos","timesfm","timesfm3")
OTHER=("random_forest","xgboost","lightgbm","lstm","arima_1_0_0","markov","bayesian","historical_frequency","weighted_frequency","intervals")
ALL=BASE+OTHER
ET=ZoneInfo("America/New_York")
ROOT=Path("prospective")
PLAN=Path("run-input/plan.json")
def now():return dt.datetime.now(dt.timezone.utc)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def seed(*x):return int(digest(x)[:8],16)
def deadline(day):return dt.datetime.combine(dt.date.fromisoformat(day),dt.time(20),ET)
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def target_for(game,t):
    d=t.date()
    if t.time()>=dt.time(20):d+=dt.timedelta(days=1)
    while d.weekday() not in GAMES[game][4]:d+=dt.timedelta(days=1)
    return d
def preceding(game,d):
    d-=dt.timedelta(days=1)
    while d.weekday() not in GAMES[game][4]:d-=dt.timedelta(days=1)
    return d
def fetch_history(url, reader, attempts=5):
    """Retry transient upstream failures; never substitute stale/synthetic results."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                return reader(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == attempts-1:
                raise
            error = f"HTTP {exc.code}"
            exc.close()
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == attempts-1:
                raise
            error = str(exc)
        delay = min(4 * 2**attempt, 60)
        print(f"History source unavailable ({error}); retry {attempt+2}/{attempts} in {delay}s", file=sys.stderr, flush=True)
        time.sleep(delay)

def fetch_history_json(url, attempts=5):
    return fetch_history(url, json.load, attempts)

TEXAS = {
    "powerball": "https://www.texaslottery.com/export/sites/lottery/Games/Powerball/Winning_Numbers/powerball.csv",
    "megamillions": "https://www.texaslottery.com/export/sites/lottery/Games/Mega_Millions/Winning_Numbers/megamillions.csv",
}

def draw_days(game, start, last):
    """The current Powerball number matrix predates Monday drawings."""
    d=dt.date.fromisoformat(start); end=dt.date.fromisoformat(last)
    while d<=end:
        days=(2,5) if game=="powerball" and d<dt.date(2021,8,23) else GAMES[game][4]
        if d.weekday() in days:
            yield d.isoformat()
        d+=dt.timedelta(days=1)

def validate_history(game, target, rows):
    _,start,m,b,_=GAMES[game]
    pairs=sorted(rows)
    dates=[];data=[]
    for day,v in pairs:
        if not start<=day<target or dt.date.fromisoformat(day).isoformat()!=day:
            raise ValueError("out-of-range history date "+day)
        if len(v)!=6 or len(set(v[:5]))!=5 or not all(1<=n<=m for n in v[:5]) or not 1<=v[5]<=b:
            raise ValueError("invalid winning numbers for "+day)
        dates.append(day);data.append(sorted(v[:5])+v[5:])
    if len(dates)<60 or dates!=list(draw_days(game,start,dates[-1])):
        raise ValueError("history incomplete, duplicated, or invalid draw dates")
    # Do not require the current day's result before it is published.
    # Earlier scheduled draws must be present before auditing or forecasting.
    today=now().astimezone(ET).date()
    before=min(today,dt.date.fromisoformat(target))-dt.timedelta(days=1)
    if before.isoformat()>dates[-1]:
        expected=list(draw_days(game,start,before.isoformat()))
        if expected and expected[-1]>dates[-1]:
            raise ValueError("history stale: expected "+expected[-1]+", got "+dates[-1])
    return dates,data

def new_york_rows(game,target):
    ds,start,*_=GAMES[game]
    q=urllib.parse.urlencode({"$limit":5000,"$order":"draw_date ASC","$where":f"draw_date >= '{start}' AND draw_date < '{target}'"})
    raw=fetch_history_json("https://data.ny.gov/resource/"+ds+".json?"+q)
    if not isinstance(raw,list):
        raise ValueError("New York history is not a list")
    rows=[]
    for row in raw:
        v=list(map(int,row["winning_numbers"].split()))
        if len(v)==5:v.append(int(row["mega_ball"]))
        rows.append((row["draw_date"][:10],v))
    return rows

def texas_rows(game,target):
    _,start,*_=GAMES[game]
    raw=fetch_history(TEXAS[game],lambda response:response.read().decode("utf-8-sig"))
    rows=[]
    for row in csv.reader(io.StringIO(raw),strict=True):
        if not row or not any(x.strip() for x in row):
            continue
        name=row[0].strip().casefold().replace(" ","")
        if name in ("gamename","game"):
            continue
        if name!=game or len(row)<10:
            raise ValueError("unexpected Texas CSV row or game")
        month,day,year=map(int,row[1:4])
        day=dt.date(year,month,day).isoformat()
        if start<=day<target:
            rows.append((day,list(map(int,row[4:10]))))
    return rows

def history(game,target):
    errors=[]
    for source,loader in (("New York",new_york_rows),("Texas Lottery",texas_rows)):
        try:
            dates,data=validate_history(game,target,loader(game,target))
        except (urllib.error.URLError,TimeoutError,ValueError,TypeError,KeyError,AttributeError,csv.Error) as exc:
            errors.append(f"{source}: {exc}")
            print(f"History {game}: {source} unavailable or invalid: {exc}",file=sys.stderr,flush=True)
            continue
        print(f"HISTORY {game}: {source}, {len(dates)} verified draws through {dates[-1]}",flush=True)
        return dates,data
    raise RuntimeError(f"No verified official history for {game}: "+"; ".join(errors))
def prepare():
    t=now().astimezone(ET);plan={"created_utc":now().isoformat(),"games":{},"skipped":{}}
    for g in GAMES:
        d=target_for(g,t);day=d.isoformat()
        if (ROOT/g/(day+".json")).exists():plan["skipped"][g]="already frozen";continue
        dates,data=history(g,day)
        if dates[-1]!=preceding(g,d).isoformat():
            plan["skipped"][g]="previous draw not yet present: "+dates[-1];continue
        plan["games"][g]={"target":day,"dates":dates,"data":data,"history_sha256":digest([dates,data]),"data_cutoff":dates[-1]}
    write(PLAN,plan);print("PLAN",canonical({g:v["target"] for g,v in plan["games"].items()}),canonical(plan["skipped"]),flush=True)
def init_rng(s):
    import numpy as np, torch
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.set_num_threads(2)
    return np.random.default_rng(s)
def decode(p,m,b):
    import numpy as np
    assert np.isfinite(p).all()
    used=[]
    for v in p[:5]:used.append(min((i for i in range(1,m+1) if i not in used),key=lambda i:abs(i-v)))
    return sorted(used)+[int(np.clip(round(float(p[5])),1,b))]
def rank(a,z,rng):
    import numpy as np
    def top(v,k):return (np.lexsort((rng.random(len(v)),-np.asarray(v)))[:k]+1).tolist()
    return sorted(top(a,5))+top(z,1)
def five_points(p,m,b,rng):
    import numpy as np
    p=np.asarray(p,float);lines=[decode(p,m,b)]
    for _ in range(1000):
        q=decode(p+rng.normal(0,[2.5]*5+[1.5]),m,b)
        if q not in lines:lines.append(q)
        if len(lines)==5:return lines
    raise RuntimeError("could not obtain distinct point variants")
def five_scores(a,z,rng):
    import numpy as np
    a=np.asarray(a,float);z=np.asarray(z,float)
    def norm(v):return (v-v.mean())/max(v.std(),1e-12)
    lines=[rank(a,z,rng)]
    for _ in range(1000):
        q=rank(norm(a)+rng.gumbel(0,.65,len(a)),norm(z)+rng.gumbel(0,.65,len(z)),rng)
        if q not in lines:lines.append(q)
        if len(lines)==5:return lines
    raise RuntimeError("could not obtain distinct ranked variants")
def foundation(name):
    import numpy as np,torch
    if name=="timesfm":
        import timesfm
        model=timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        model.compile(timesfm.ForecastConfig(max_context=256,max_horizon=16))
        return lambda x:np.asarray(model.forecast(horizon=1,inputs=list(x.T.astype(np.float32)))[0]).reshape(6,-1)[:,0]
    if name=="chronos":
        from chronos import ChronosPipeline
        model=ChronosPipeline.from_pretrained("amazon/chronos-t5-small",device_map="cpu",torch_dtype=torch.float32)
        return lambda x:model.predict(torch.tensor(x.T.copy(),dtype=torch.float32),prediction_length=1,num_samples=16).median(dim=1).values.numpy().reshape(6)
    from timesfm3 import TimesFM3Forecaster
    model=TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    return lambda x:np.array([np.asarray(model.predict(context=c,horizon=1).forecast).reshape(-1)[0] for c in x.T])
def execute(group):
    plan=read(PLAN);result={}
    if not plan["games"]:write("run-output/"+group+".json",result);return
    import numpy as np
    import importlib.metadata as md
    rng=init_rng(42)
    forecast=foundation(group) if group in BASE else None
    versions={}
    for package in ("torch","numpy","scikit-learn","xgboost","lightgbm","timesfm","chronos-forecasting"):
        try:versions[package]=md.version(package)
        except md.PackageNotFoundError:pass
    for g,info in plan["games"].items():
        m,b=GAMES[g][2:4];h=np.asarray(info["data"]);recent=h[-256:];out={}
        s=seed(g,info["target"],group);rng=init_rng(s)
        if forecast:
            out[group]=five_points(forecast(recent),m,b,rng)
        else:
            import prospective_methods as pm
            models,scale=pm.fit(h,m,b)
            x=h[-8:].astype(np.float32)/scale;xf=x.reshape(1,-1)
            import torch
            pts={"random_forest":models["random_forest"].predict(xf)[0]}
            for k in ("xgboost","lightgbm"):pts[k]=np.array([f.predict(xf)[0] for f in models[k]])
            with torch.no_grad():pts["lstm"]=models["lstm"](torch.tensor(x[None])).numpy()[0]
            for k,v in pts.items():out[k]=five_points(v*scale,m,b,rng)
            out["arima_1_0_0"]=five_points(pm.ar1(recent),m,b,rng)
            a,z=pm.indicator(h,m,b);ar,zr=pm.indicator(recent,m,b);w=np.exp(-np.arange(len(ar)-1,-1,-1)/64)
            out["markov"]=five_scores(pm.markov(ar),pm.markov(zr),rng)
            out["historical_frequency"]=five_scores(a.sum(0),z.sum(0),rng)
            out["weighted_frequency"]=five_scores(w@ar,w@zr,rng)
            out["bayesian"]=five_scores(rng.beta(ar.sum(0)+1,len(ar)-ar.sum(0)+1),rng.beta(zr.sum(0)+1,len(zr)-zr.sum(0)+1),rng)
            out["intervals"]=five_scores(pm.interval(ar),pm.interval(zr),rng)
        result[g]={"target":info["target"],"history_sha256":info["history_sha256"],"seed":s,"versions":versions,"lines":out}
    write("run-output/"+group+".json",result)
def ensemble(lines,methods,m,b,s):
    # Equal model weights; one first-line vote, then four deterministic alternatives.
    # Aggregate ranked votes over all five lines for variants, with fixed seeded tie-breaks.
    rng=random.Random(s);main=Counter();bonus=Counter();first=Counter();fb=Counter()
    for k in methods:
        for i,l in enumerate(lines[k]):
            main.update(l[:5]);bonus.update(l[5:])
            if i==0:first.update(l[:5]);fb.update(l[5:])
    def pick(a,z,jitter):
        order=sorted(range(1,m+1),key=lambda n:-(a[n]+rng.random()*jitter))
        special=max(range(1,b+1),key=lambda n:z[n]+rng.random()*jitter)
        return sorted(order[:5])+[special]
    out=[pick(first,fb,.999)]
    for _ in range(2000):
        q=pick(main,bonus,3.0)
        if q not in out:out.append(q)
        if len(out)==5:return out
    # Fixed fallback broadens tie jitter if votes are concentrated.
    for _ in range(2000):
        q=pick(main,bonus,10.0)
        if q not in out:out.append(q)
        if len(out)==5:return out
    raise RuntimeError("ensemble variants not distinct")
def combine():
    plan=read(PLAN)
    parts={k:read("run-output/"+k+".json") for k in BASE+("other",)}
    for g,info in plan["games"].items():
        day=info["target"];m,b=GAMES[g][2:4];path=ROOT/g/(day+".json")
        if path.exists():continue
        if now()>=deadline(day):raise RuntimeError("Missed prospective cutoff "+g+" "+day)
        lines={};metadata={}
        for k,part in parts.items():
            v=part[g];assert v["target"]==day and v["history_sha256"]==info["history_sha256"]
            lines.update(v["lines"]);metadata[k]={x:v[x] for x in ("seed","versions")}
        assert set(lines)==set(ALL)
        for name,group in (("ensemble_three",BASE),("ensemble_all",ALL)):
            lines[name]=ensemble(lines,group,m,b,seed(g,day,name))
        assert len(lines)==15
        for k,ls in lines.items():
            assert len(ls)==5 and len({tuple(l) for l in ls})==5
            for l in ls:assert len(l)==6 and len(set(l[:5]))==5 and all(1<=n<=m for n in l[:5]) and 1<=l[5]<=b
        record={"game":g,"target":day,"data_cutoff":info["data_cutoff"],"history_sha256":info["history_sha256"],"training_draws":len(info["data"]),"generated_utc":now().isoformat(),"deadline_et":deadline(day).isoformat(),"run_id":os.environ.get("GITHUB_RUN_ID"),"code_commit":os.environ.get("GITHUB_SHA"),"metadata":metadata,"protocol":"virtual-v1: point methods use one original forecast plus four seeded Gaussian variants; ranked methods use seeded Gumbel variants; ensembles use equal-weight votes; no proven advantage","lines":lines}
        record["sha256"]=digest(record);write(path,record)
        print("FROZEN",g,day,record["sha256"],len(lines)*5,flush=True)
if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="prepare":prepare()
    elif mode=="combine":combine()
    else:execute(mode)
