"""Measure the consequences of hourly aggregation for continuous task windows."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from acquire import HERE, OUTPUT, ROOT, digest
from prepare_minutes import finite_measure, geometry, transpose

THRESHOLDS=(550,600,650)
LENGTHS=(5,10,15,30,60)
ANGLES=((20,180),(40,180),(30,150),(30,210))
OLD_STATIONS=(
    ("BSRN_XIANGHE_044","P06/radiation/xianghe_minute.parquet","mechanism_evaluation",39.754,116.962,"Asia/Shanghai"),
    ("BSRN_TATENO_016","P06/radiation/external_minute.parquet","external_mechanism",36.0581,140.1258,"Asia/Tokyo"),
)
COUNTS=("both_pass","hourly_only","window_only","neither")
SEASONS={12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"}


def contiguous(signal, threshold, duration):
    full = np.isfinite(signal)
    hit = full & (signal>=threshold)
    windows = sliding_window_view(hit, duration, axis=1).all(axis=2)
    possible = windows.any(axis=1)
    return windows[:,0], possible, np.where(possible,windows.argmax(axis=1),np.nan)


def longest_signal(signal,threshold):
    good=np.isfinite(signal)&(signal>=threshold)
    active=np.zeros(len(signal),dtype=np.int16)
    best=active.copy()
    for minute in good.T:
        active=np.where(minute,active+1,0)
        best=np.maximum(best,active)
    return best


def confusion(p,t,denom):
    t=t[denom]; p=p[denom]
    return dict(n=len(p),both_pass=int((p&t).sum()),hourly_only=int((p&~t).sum()),
                window_only=int((~p&t).sum()),neither=int((~p&~t).sum()))


def cross_hour(values, threshold, duration, complete):
    # Appended missing values cannot be accepted as observations.
    flat=np.r_[values.reshape(-1),np.full(duration-1,np.nan)]
    rolling=sliding_window_view(np.isfinite(flat)&(flat>=threshold),duration).all(axis=1).reshape(-1,60)
    valid_next = np.r_[complete[1:],False]
    return rolling.any(axis=1), complete & valid_next


def paired_window(values,elevation,threshold,duration,complete,gap=15, witness=False):
    if gap<0:
        raise ValueError("The second task cannot start before the first ends")
    flat=values.reshape(-1)
    point=np.isfinite(flat)&(flat>=threshold)
    starts=np.arange(0,len(flat)-(duration*2+gap)+1,15,dtype=int)
    stop=starts+duration+gap
    assert (starts+duration<=stop).all()
    head=np.r_[0,np.cumsum(point,dtype=np.int32)]
    one=head[starts+duration]-head[starts]==duration
    two=head[stop+duration]-head[stop]==duration
    h1,a1,h2,a2=starts//60,(starts+duration-1)//60,stop//60,(stop+duration-1)//60
    ok=complete[h1]&complete[a1]&complete[h2]&complete[a2]
    ok&=(elevation[h1]>5)&(elevation[h2]>5)
    avg=values.mean(axis=1)>=threshold
    proxy=avg[h1]&avg[a1]&avg[h2]&avg[a2]
    result=confusion(proxy,one&two,ok)
    result.update(four_00=int((~one[ok]&~two[ok]).sum()),four_01=int((~one[ok]&two[ok]).sum()),
                  four_10=int((one[ok]&~two[ok]).sum()),four_11=int((one[ok]&two[ok]).sum()))
    if not witness:
        return result
    j=np.flatnonzero(ok&one&two)
    if len(j)>3:
        j=j[np.linspace(0,len(j)-1,3).astype(int)]
    candidate=pd.DataFrame(dict(first_offset_min=starts[j],second_offset_min=stop[j],
                         first_min_wm2=flat[starts[j,None]+np.arange(duration)].min(axis=1),
                         second_min_wm2=flat[stop[j,None]+np.arange(duration)].min(axis=1),
                         first_length_min=duration,second_length_min=duration,gap_min=gap,
                         overlap=(starts[j]+duration>stop[j])))
    return result,candidate


def read_minima(frame,support):
    if not support.startswith("BSRN"):
        return frame
    quality=pd.read_csv(ROOT/"P06/radiation/radiation_native_coverage.csv")
    source=quality[quality.support_id.eq(support)&quality.role.isin(["mechanism_evaluation","external_mechanism"])]
    minima=[]
    for record in source.itertuples(index=False):
        raw=(ROOT/record.local_path).read_bytes()
        assert digest(raw)==record.sha256
        _,data=raw.split(b"*/",1)
        raw_min=[name for name in pd.read_csv(BytesIO(data),sep="\t",nrows=0).columns if name.startswith("SWD min")]
        if len(raw_min)!=1:
            continue
        d=pd.read_csv(BytesIO(data),sep="\t",usecols=["Date/Time",raw_min[0]])
        y=finite_measure(d[raw_min[0]])
        minima.append(pd.Series(y.to_numpy(),index=pd.to_datetime(d["Date/Time"],utc=True),name="ghi_min"))
    if minima:
        frame["ghi_min"]=pd.concat(minima).reindex(frame.index)
    return frame


def frames(data_dir):
    f=pd.read_parquet(data_dir/"new_minutes.parquet")
    metadata=json.loads((data_dir/"new_station_metadata.json").read_text(encoding="utf8"))
    for support,g in f.groupby("support_id",sort=True):
        yield metadata[support],g.set_index("utc").sort_index()
    lock=json.loads((ROOT/"P06/radiation/radiation_role_lock.json").read_text(encoding="utf8"))
    for support,path,role,lat,lon,tz in OLD_STATIONS:
        filename=ROOT/path
        if support in lock["sources"]:
            assert digest(filename.read_bytes())==lock["sources"][support]["canonical_sha256"]
        df=pd.read_parquet(filename,filters=[("role","=",role)]).set_index("utc").sort_index()
        assert df.role.eq(role).all()
        df=read_minima(df,support)
        if "ghi_min" in df:
            df["ghi_min"]=df.ghi_min.where(df.ghi_min<=df.ghi+1.)
        d=dict(support_id=support,role="historical_"+role.removeprefix("mechanism_"),
               latitude=lat,longitude=lon,local_timezone=tz)
        yield d,df


def month_blocks(minute):
    for month,m in minute.groupby(minute.index.strftime("%Y-%m"),sort=True):
        start=pd.Timestamp(month,tz="UTC")
        end=start+pd.offsets.MonthBegin(1)
        axis=pd.date_range(start,end,freq="min",inclusive="left")
        yield month,m.reindex(axis),axis[::60]


def emit(site, minute, rows, witnesses, blocks, lengths, paired_witnesses):
    for month,m,hours in month_blocks(minute):
        solar,_=geometry(hours,site,minutes=False)
        z=dict(support_id=site["support_id"],role=site["role"],month=month,season=SEASONS[int(month[-2:])])
        reporting_local=hours.tz_convert(site["local_timezone"]).strftime("%Y-%m-%d")
        measured={key:m[key].to_numpy() for key in ("ghi","ghi_min","scenario_poa_30","measured_poa") if key in m}
        if set(("ghi","dni","dhi","solar_elevation_deg","solar_azimuth_deg")).issubset(m):
            args=[m[k].to_numpy() for k in ("ghi","dni","dhi","solar_elevation_deg","solar_azimuth_deg")]
            if np.isfinite(args[1]).any():
                for tilt,az in ANGLES:
                    measured[f"scenario_poa_{tilt}_{az}"]=transpose(*args,tilt,az)
        for kind,y in measured.items():
            values=y.reshape(-1,60)
            complete=np.isfinite(values).all(axis=1)
            if not complete.any():
                continue
            daylight=(solar>5)&complete
            means=values.mean(axis=1)
            # Minute-minimum truth shares the measured GHI mean as comparator.
            proxy_values = m.ghi.to_numpy().reshape(-1,60).mean(axis=1) if kind=="ghi_min" else means
            daylight &= np.isfinite(proxy_values)
            identity=dict(**z,signal=kind)
            joint=not(kind.startswith("scenario_poa_") and kind!="scenario_poa_30")
            for threshold in (THRESHOLDS if joint else (600,)):
                q=dict(**identity,threshold_w_m2=threshold)
                proxy=proxy_values>=threshold
                run=longest_signal(values,threshold)
                for duration in (LENGTHS if joint else (15,)):
                    d=dict(**q,duration_min=duration)
                    scheduled,within,lag=contiguous(values,threshold,duration)
                    active=daylight & proxy & ~scheduled & within
                    described=dict(recovered=int(active.sum()),lag_sum=float(np.nansum(lag[active])))
                    rows.extend([
                        dict(**d,window="scheduled",**confusion(proxy,scheduled,daylight)),
                        dict(**d,window="movable_within_hour",**confusion(proxy,within,daylight),**described),
                    ])
                    if joint:
                        across,good=cross_hour(values,threshold,duration,complete)
                        rows.append(dict(**d,window="movable_cross_hour",**confusion(proxy,across,daylight&good)))
                if joint:
                    computed=paired_window(values,solar,threshold,15,complete,witness=threshold==600)
                    if threshold==600:
                        computed, pair=computed
                        pair=pair.assign(first_start_utc=m.index[0]+pd.to_timedelta(pair.first_offset_min,unit="min"),
                                         second_start_utc=m.index[0]+pd.to_timedelta(pair.second_offset_min,unit="min"),**q)
                        paired_witnesses.append(pair)
                    rows.append(dict(**q,duration_min=15,window="paired_15_min_gap_15",
                                     **computed))
                if threshold==600 and joint:
                    scheduled,within,lag=contiguous(values,threshold,15)
                    result=pd.DataFrame(dict(local_day=reporting_local,n=1,above_hourly=proxy.astype(int),
                               scheduled_false=(proxy&~scheduled).astype(int),movable_false=(proxy&~within).astype(int),
                               recovered=(proxy&~scheduled&within).astype(int),hidden=(~proxy&within).astype(int),
                               wait=lag))
                    eligible=result.loc[daylight].copy()
                    group=eligible.groupby("local_day",sort=True)
                    daily=group[["n","above_hourly","scheduled_false","movable_false","recovered","hidden"]].sum()
                    blocks.append(daily.reset_index().assign(**identity))
                    cohort=daylight & (proxy&~scheduled&within|(~proxy&within))
                    indices=np.flatnonzero(cohort)
                    witness=pd.DataFrame(dict(hour_utc=hours[cohort],
                        earliest_start_utc=hours[cohort]+pd.to_timedelta(lag[cohort],unit="min"),
                        start_delay_min=lag[cohort].astype(int),
                        label=np.where(proxy[cohort],"recoverable", "hourly_missed"),
                        window_min_wm2=values[indices[:,None],lag[cohort,None].astype(int)+np.arange(15)].min(axis=1),
                        hourly_proxy_wm2=proxy_values[cohort]))
                    witnesses.append(witness.assign(**identity))
                    lengths.append(pd.Series(run[daylight]).value_counts().sort_index().rename_axis(
                        "longest_min").reset_index(name="hours").assign(**identity))


def on_days(daily):
    rng=np.random.default_rng(67001)
    estimates=[]
    outcomes=("scheduled_false","movable_false","recovered","hidden")
    group=daily.groupby(["support_id","role","signal"],sort=True)
    for k,df in group:
        a=df.groupby("local_day",sort=True)[["above_hourly","n",*outcomes]].sum().to_numpy()
        count=len(a)
        draw=rng.multinomial(count,np.full(count,1/count),size=2000)@a
        for index,name in enumerate(outcomes,2):
            d=0 if name!="hidden" else 1
            valid=draw[:,d]>0
            q=np.quantile(draw[valid,index]/draw[valid,d],[.025,.975]) if valid.any() else [np.nan,np.nan]
            totals=a.sum(axis=0)
            if totals[d]==0:
                continue
            estimates.append(dict(support_id=k[0],role=k[1],signal=k[2],metric=name,day_blocks=count,
                        denominator=int(totals[d]),numerator=int(totals[index]),
                        rate=totals[index]/totals[d],q025=q[0],q975=q[1],bootstrap_draws=int(valid.sum())))
    return pd.DataFrame(estimates)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    rows,witnesses,daily,stretch,paired=[],[],[],[],[]
    for station,minute in frames(out):
        emit(station,minute,rows,witnesses,daily,stretch,paired)
    moons=pd.DataFrame.from_records(rows)
    moons.to_csv(out/"mechanism_monthly.csv",index=False)
    dimensions=["support_id","role","signal","threshold_w_m2","duration_min","window"]
    numeric=["n",*COUNTS,"four_00","four_01","four_10","four_11","recovered","lag_sum"]
    aggregate=moons.groupby(dimensions,sort=True)[numeric].sum(min_count=1).reset_index()
    assert aggregate.n.eq(aggregate[list(COUNTS)].sum(axis=1)).all()
    aggregate.to_csv(out/"mechanism_windows.csv",index=False)
    seasons=moons.groupby(dimensions+["season"],sort=True)[numeric].sum(min_count=1).reset_index()
    seasons.to_csv(out/"mechanism_seasons.csv",index=False)
    ws=pd.concat(witnesses,ignore_index=True)
    ws.to_csv(out/"window_witnesses.csv",index=False)
    delays=ws.groupby(["support_id","signal","label"]).start_delay_min.agg(
        n="size",median="median", p10=lambda c:c.quantile(.1),p90=lambda c:c.quantile(.9)).reset_index()
    delays.to_csv(out/"window_delay.csv",index=False)
    day=pd.concat(daily,ignore_index=True)
    day.to_csv(out/"mechanism_days.csv",index=False)
    on_days(day).to_csv(out/"mechanism_day_intervals.csv",index=False)
    pd.concat(stretch,ignore_index=True).to_csv(out/"window_longest.csv",index=False)
    pd.concat(paired,ignore_index=True).to_csv(out/"paired_window_witnesses.csv",index=False)
    print(aggregate.query("threshold_w_m2==600 and duration_min==15 and window=='movable_within_hour'").to_string(
        index=False,columns=["support_id","signal","n","hourly_only","window_only","recovered"]),flush=True)


if __name__=="__main__":
    main()
