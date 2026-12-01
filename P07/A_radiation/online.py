"""Train once, calibrate on separate years, then replay issue-by-issue continuous windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from online_data import BASE, DURATIONS, OUT, PRIMARY, ROOT, THRESHOLD, prepare
from online_models import calibrate, endurance, fit, predict, tempered

MODELS=("logistic","lightgbm","flat_gru","survival_gru")
FROZEN="frozen_p06_hierarchical_15min_scope"
XIANGHE=ROOT/"P06/radiation/xianghe_minute.parquet"
TATENO=ROOT/"P06/radiation/external_minute.parquet"
ARTIFACTS=BASE/"models"
THRESHOLDS=(.5,.6,.7,.8,.85,.9,.925,.95,.97,.99,.995)
RISKS=(.05,.10,.20)


def selected(t):
    return np.asarray(t.full_realized&t.valid_history)


def score(p,y):
    v=np.clip(p.astype(float),1e-7,1-1e-7)
    y=np.asarray(y,dtype=bool)
    return dict(n=len(y),positive=int(y.sum()),brier=brier_score_loss(y,v),
                log_loss=log_loss(y,v,labels=[False,True]),
                average_precision=average_precision_score(y,v) if y.any() else np.nan,
                false_positive_at_half=int((~y&(v>=.5)).sum()),false_negative_at_half=int((y&(v<.5)).sum()))


def reliability(p,y):
    for k in range(10):
        b=np.minimum(9,(10*p).astype(int))==k
        if b.any():
            yield dict(bin=k,rows=int(b.sum()),probability=p[b].mean(),frequency=y[b].mean())


class Jobs:
    """One attempt per hourly job and an explicit upper limit on waiting."""
    def __init__(self,t):
        g=t.assign(position=np.arange(len(t))).groupby("issue",sort=True)
        complete=g.agg(n=("minute","size"),full=("full_realized","all"))
        ids=complete.index[complete.n.eq(31)&complete.full]
        raw=t.issue.isin(ids)
        order=t.loc[raw].assign(position=np.flatnonzero(raw)).sort_values(["issue","minute"])
        self.positions=order.position.to_numpy().reshape(-1,31)
        assert np.array_equal(order.minute.to_numpy().reshape(-1,31),np.broadcast_to(np.arange(31),self.positions.shape))
        self.meta=order.iloc[::31][["site","role","issue","local_day","delay"]].reset_index(drop=True)
        self.actual=order.run_minutes.to_numpy().reshape(self.positions.shape)
        self.known=order.valid_history.to_numpy().reshape(self.positions.shape)
        self.total_slots=len(complete)

    def evaluate(self,available,length,scheduled=False,with_rows=False,force_verify=False):
        t=np.arange(31)
        permitted=t+length<=60
        true=(self.actual>=length)&permitted
        opportunity=true.any(1)
        flags=np.zeros(self.positions.shape,bool)
        if scheduled:
            flags[:,0]=True
        else:
            flags=available[self.positions]&self.known&permitted
        found=flags.any(1)
        at=flags.argmax(1)
        succeeded=found&true[np.arange(len(at)),at]
        failed=found&~succeeded
        wait=np.where(found,at,np.flatnonzero(permitted)[-1])
        verification=~found&(force_verify|(~self.known&permitted).any(1))
        risk=failed.sum()/found.sum() if found.any() else np.nan
        captured=succeeded.sum()/opportunity.sum() if opportunity.any() else np.nan
        r=dict(hourly_registered=self.total_slots,hourly_scorable=len(at),missing_or_boundary=self.total_slots-len(at),
               days=self.meta.local_day.nunique(),supports=1,oracle_opportunities=int(opportunity.sum()),
               starts=int(found.sum()),success=int(succeeded.sum()),false_start=int(failed.sum()),false_start_rate=risk,
               captured=captured,missed_opportunity=int((opportunity&~succeeded).sum()),
               verify=int(verification.sum()),unavailable=int((~found&~verification).sum()),
               mean_wait_all_min=wait.mean(),mean_wait_success_min=at[succeeded].mean() if succeeded.any() else np.nan,
               total_failed_attempt_proxy_min=int(failed.sum()*length))
        if not with_rows:
            return r
        return r,self.meta.assign(oracle=opportunity,started=found,success=succeeded,failed=failed,
                                  wait_min=wait,verify=verification,scheduled_minute=np.where(found,at,-1),
                                  attempted_minutes=np.where(found,length,0))


def predict_site(x,c,t,folder,times):
    for name in MODELS:
        d,j=predict(name,x,c,folder)
        yield name,*tempered(d,j,times[name])
    local=pd.DatetimeIndex(t.utc).tz_convert(t.attrs["timezone"])
    yield FROZEN,*predict(FROZEN,x,c,folder,local=local)


def installed_data(source=None):
    yield "Xianghe",XIANGHE,"evaluate",None,None
    yield "Tateno",TATENO,"external_previous",None,None
    if source:
        for site in json.loads(source.read_text(encoding="utf-8")):
            yield site["evaluation_name"],ROOT/site["path"],"external_new",site["support_id"],tuple(site["geometry"])


def survival(p,name):
    if name==FROZEN:
        return {15:p}
    return dict(zip(DURATIONS,endurance(p).T))


def query_role(path,site,role,lag=0,geometry=None,support=None):
    from online_data import STATIONS
    seq,ctx,t=prepare(path,site,role,lag,geometry,support)
    t.attrs["timezone"]=(geometry or STATIONS[site])[0]
    return seq,ctx,t


def fit_and_calibrate(folder):
    xx,cc,t=query_role(XIANGHE,"Xianghe","train")
    idx=selected(t)
    fit(xx[idx],cc[idx],t.label.to_numpy()[idx].astype("int64"),t.joint.to_numpy()[idx],folder)
    train=int(idx.sum())
    del xx,cc,t
    x,c,t=query_role(XIANGHE,"Xianghe","calibrate")
    idx=selected(t)
    times={}
    for name in MODELS:
        d,j=predict(name,x[idx],c[idx],folder)
        times[name]=calibrate(d,j,t.label.to_numpy()[idx],t.joint.to_numpy()[idx])
    jobs=Jobs(t)
    risk_rows=[]
    chosen={}
    for name,p,_ in predict_site(x,c,t,folder,times):
        for duration,s in survival(p,name).items():
            values=[dict(threshold=a,**jobs.evaluate(s>=a,duration)) for a in THRESHOLDS]
            for target in RISKS:
                eligible=[v for v in values if v["starts"]>=30 and v["false_start_rate"]<=target]
                best=max(eligible,key=lambda k:(k["success"],-k["false_start"],-k["threshold"]),default=None)
                threshold=best["threshold"] if best else None
                chosen[f"{name}|{duration}|{target}"]=threshold
                risk_rows.append(dict(method=name,duration=duration,risk_target=target,
                                      chosen_threshold=threshold,status="eligible_on_calibration" if best else
                                      "minimum_risk_or_starts_not_met",calibrate_starts=best["starts"] if best else 0,
                                      calibrate_realized_risk=best["false_start_rate"] if best else np.nan,
                                      calibrate_success=best["success"] if best else 0))
    state=dict(train_rows=train,calibration_rows=int(idx.sum()),temperatures=times,thresholds=chosen,
               original_role="Xianghe P06 train/calibrate; no external site labels consumed")
    (folder/"config.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf-8")
    pd.DataFrame(risk_rows).to_csv(folder/"operating_points.csv",index=False)
    print("calibrated",len(risk_rows),"operating points",flush=True)
    return state


def evaluate(folder,out,new,lag):
    state=json.loads((folder/"config.json").read_text(encoding="utf-8"))
    metrics=[]; reliab=[]; policies=[]; traces=[]; design=[]; curve=[]
    methods=[("scheduled",None),("latest_threshold","latest"),("history_min_persistence","recent_min")]
    for site,path,role,support,coords in installed_data(new):
        x,c,t=query_role(path,site,role,lag,coords,support)
        mask=selected(t)
        jobs=Jobs(t)
        sample=dict(site=site,role=role,delay=lag)
        design.append(dict(sample,candidate_rows=len(t),complete_target_rows=int(t.full_realized.sum()),
                           scored_candidates=int(mask.sum()),hourly_registered=jobs.total_slots,
                           hourly_scorable=len(jobs.meta),days=jobs.meta.local_day.nunique()))
        for name,signal in methods:
            for duration in DURATIONS:
                start=t[signal].ge(THRESHOLD).to_numpy() if signal else None
                result,trace=jobs.evaluate(start,duration,scheduled=signal is None,with_rows=True)
                policies.append(dict(sample,method=name,duration=duration,risk_target=np.nan,threshold=np.nan,
                                     operating_status="fixed_physical_rule",**result))
                if duration==PRIMARY:
                    traces.append(trace.assign(method=name,risk_target=np.nan))
        for name,p,j in predict_site(x,c,t,folder,state["temperatures"]):
            targets=[("joint15_gap15",j,t.joint.to_numpy()[mask])]
            d=survival(p,name)
            targets.extend((str(l),s,t.run_minutes.to_numpy()[mask]>=l) for l,s in d.items())
            for kind,vals,y in targets:
                scalar=vals[mask]
                context=dict(sample,method=name,target=kind,days=int(t.loc[mask,"local_day"].nunique()),supports=1)
                metrics.append(dict(context,**score(scalar,y)))
                reliab.extend(dict(context,**row) for row in reliability(scalar,y))
            for duration,s in d.items():
                if duration==PRIMARY:
                    curve.extend(dict(sample,method=name,threshold=a,**jobs.evaluate(s>=a,duration)) for a in THRESHOLDS)
                for risk in RISKS:
                    threshold=state["thresholds"][f"{name}|{duration}|{risk}"]
                    start=s>=threshold if threshold is not None else np.zeros(len(s),bool)
                    result,trace=jobs.evaluate(start,duration,with_rows=True,force_verify=threshold is None)
                    policies.append(dict(sample,method=name,duration=duration,risk_target=risk,threshold=threshold,
                                         operating_status="calibrated" if threshold is not None else
                                         "route_to_verification_no_calibrated_threshold",**result))
                    if duration==PRIMARY and risk==.1:
                        traces.append(trace.assign(method=name,risk_target=risk))
        print("evaluated",site,lag,int(mask.sum()),len(jobs.meta),flush=True)
    for name,df in (("prediction_metrics",metrics),("prediction_reliability",reliab),("online_decisions",policies),
                    ("online_population",design),("online_operating_curve",curve),("online_ledger",pd.concat(traces))):
        pd.DataFrame(df).to_csv(out/f"{name}.csv",index=False)


def fixture(folder):
    x,c,t=query_role(TATENO,"Tateno","external_previous")
    good=np.flatnonzero(selected(t))
    chosen=good[np.linspace(0,len(good)-1,12).astype(int)]
    raw,dual=predict("lightgbm",x[chosen],c[chosen],folder)
    model=json.loads((folder/"config.json").read_text(encoding="utf-8"))
    p,j=tempered(raw,dual,model["temperatures"]["lightgbm"])
    np.savez_compressed(folder/"local_fixture.npz",x=x[chosen],c=c[chosen],expected=endurance(p),expected_joint=j)


def main():
    warnings.filterwarnings("ignore",category=UserWarning,module=r"sklearn\..*")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,default=ARTIFACTS)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--external-sites",type=Path)
    p.add_argument("--lag",type=int,choices=(0,2,5),default=0)
    p.add_argument("--train",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.train:
        fit_and_calibrate(a.models)
        fixture(a.models)
    evaluate(a.models,a.out,a.external_sites,a.lag)
    manifest=a.models/"manifest.json"
    if a.train or not manifest.exists():
        files=[v for v in a.models.iterdir() if v.is_file() and v.name!="manifest.json"]
        manifest.write_text(json.dumps(
            {v.name:sha256(v.read_bytes()).hexdigest() for v in sorted(files)},indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
