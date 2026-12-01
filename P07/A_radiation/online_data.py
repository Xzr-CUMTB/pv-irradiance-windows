"""Build explicitly time-filtered histories and separate realized window labels."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).absolute().parents[2]
BASE=ROOT/"P07/A_radiation"
OUT=ROOT/"outputs/P07/A"
DURATIONS=np.array([5,10,15,30,60])
PRIMARY=15
THRESHOLD=600.
HISTORY=np.arange(-60,0)
FUTURE=np.arange(60)
GAP=15
STATIONS={
    "Xianghe":("Asia/Shanghai",39.754,116.962),
    "Tateno":("Asia/Tokyo",36.058,140.126),
    "Desert_Rock":("Etc/GMT+8",36.624,-116.019),
    "Penn_State":("Etc/GMT+5",40.72,-77.93),
    "Bondville":("Etc/GMT+6",40.05192,-88.37309),
    "Goodwin_Creek":("Etc/GMT+6",34.2547,-89.8729),
    "Sioux_Falls":("Etc/GMT+6",43.734,-96.623),
}


def history(values,center,lag):
    if lag<0 or min(center,default=60)<60+lag:
        raise ValueError("A causal minute history needs 60 completed samples before the declared delay")
    items=values[np.asarray(center)[:,None]+HISTORY-lag]
    return items


def features(h,index,lat,lon,zone):
    good=np.isfinite(h)&(h>=0)&(h<=1500)
    scaled=np.where(good,h/1000.,0.).astype("f4")
    x=np.stack([scaled,good.astype("f4")],axis=-1)
    local=index.tz_convert(zone)
    time=2*np.pi*(local.hour+local.minute/60)/24
    decl=np.deg2rad(-23.44*np.cos(2*np.pi*(index.dayofyear+10)/365.25))
    solar=2*np.pi*(index.hour+index.minute/60+lon/15-12)/24
    lat=np.deg2rad(lat)
    elev=np.sin(lat)*np.sin(decl)+np.cos(lat)*np.cos(decl)*np.cos(solar)
    last=scaled[:,-15:]
    c=np.column_stack([np.sin(time),np.cos(time),elev,np.sin(decl),np.cos(decl),scaled[:,-1],
                      last.mean(1),last.min(1),last.std(1),scaled[:,-30:].mean(1),
                      scaled.mean(1),scaled.std(1),good.mean(1),good[:,-1]]).astype("f4")
    return x,c,good.sum(1)>=54


def input_series(path,roles,support=None):
    # A mechanism file is retained with native timestamp provenance. Training reads
    # only the explicitly permitted roles and GHI from the named Parquet.
    f=[("role","in",sorted(roles))]
    if support:
        f.append(("support_id","==",support))
    cols=pd.read_parquet(path,columns=["utc","ghi","role"],filters=f)
    cols["utc"]=pd.to_datetime(cols.utc,utc=True)
    assert not cols.duplicated("utc").any()
    return cols.sort_values("utc")


def prepare(path,site,role,lag=0,geometry=None,support=None):
    tz,lat,lon=geometry if geometry else STATIONS[site]
    allowed={
        "train":{"train"},
        "calibrate":{"calibrate"},
        "evaluate":{"mechanism_evaluation"},
        "external_previous":{"external_mechanism"},
        "external_new":{"external_mechanism_p07"},
    }
    if role not in allowed:
        raise ValueError("The online engine accepts named mechanism roles only")
    data=input_series(path,allowed[role],support)
    assert set(data.role)<=allowed[role]
    if data.empty:
        raise ValueError(f"No registered {role} minute rows for {site}")
    frames=[]
    for _,a in data.groupby(data.utc.dt.strftime("%Y-%m"),sort=True):
        g=a.set_index("utc").ghi.asfreq("min")
        values=g.where(g.between(0,1500)).to_numpy()
        clock=g.index
        local=clock.tz_convert(tz)
        t=np.arange(60+lag,len(clock)-60+1)
        record=(local.hour[t]>=9)&(local.hour[t]<=15)&(local.minute[t]<=30)
        if role=="train":
            record &= local.minute[t]%5==0
        t=t[record]
        if not len(t):
            continue
        h=history(values,t,lag)
        x,c,usable=features(h,clock[t],lat,lon,tz)
        y=values[t[:,None]+FUTURE]
        full=np.isfinite(y).all(1)
        first=np.cumprod(y>=THRESHOLD,axis=1).sum(1)
        label=(first[:,None]>=DURATIONS).sum(1)
        joint=(first>=PRIMARY)&(y[:,PRIMARY+GAP:2*PRIMARY+GAP]>=THRESHOLD).all(1)
        meta=pd.DataFrame(dict(site=site,role=role,minute=local.minute[t],issue=clock[t].floor("h"),
                               utc=clock[t],local_day=local[t].strftime("%Y-%m-%d"),full_realized=full,
                               valid_history=usable,run_minutes=np.where(full,first,-1),joint=joint&full,
                               label=np.where(full,label,-1),latest=values[t-1-lag],
                               recent_min=np.min(h[:,-15:],axis=1),delay=lag))
        frames.append((x,c,meta))
    if not frames:
        raise ValueError(f"No complete calendar segments for {site} / {role}")
    return np.concatenate([r[0] for r in frames]),np.concatenate([r[1] for r in frames]),pd.concat(
        [r[2] for r in frames],ignore_index=True)
