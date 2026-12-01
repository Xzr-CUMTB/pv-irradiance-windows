"""Emit inspection-window advice from observable minute intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from online_data import BASE, DURATIONS, THRESHOLD, features
from online_models import endurance, predict, tempered

MODELS=BASE/"models"


def clock(s):
    t=pd.Timestamp(s)
    if t.tzinfo is None or t.floor("min")!=t:
        raise ValueError("Use an explicit UTC offset and minute-aligned timestamp")
    return t.tz_convert("UTC")


def advise(task,model_dir=MODELS):
    now=clock(task["clock"])
    lag=int(task["latency_minutes"])
    if lag<0 or lag>60:
        raise ValueError("Minute latency must be in [0,60]")
    block=pd.date_range(end=now-pd.Timedelta(minutes=1+lag),periods=60,freq="min")
    expected=set(block)
    items={}
    measured=[]
    for datapoint in task["history"]:
        begin=clock(datapoint["interval_start"])
        if begin in items:
            raise ValueError("More than one minute value for the same interval")
        received=clock(datapoint.get("available_at",str(begin+pd.Timedelta(minutes=1+lag))))
        if received<begin+pd.Timedelta(minutes=1):
            raise ValueError("Arrival precedes interval end")
        if begin in expected and received<=now:
            value=datapoint.get("value_w_m2")
            if value is not None and 0<=float(value)<=1500:
                items[begin]=float(value)
                measured.append((begin,received))
    values=np.array([[items.get(t,np.nan) for t in block]])
    x,c,sufficient=features(values,pd.DatetimeIndex([now]),float(task["latitude"]),float(task["longitude"]),
                            task["local_timezone"])
    length=int(task["task_minutes"])
    threshold=float(task["threshold_w_m2"])
    signal=task["signal"]
    if signal not in {"measured_ghi","measured_poa","scenario_poa"} or length<1 or length>60 or threshold<=0:
        raise ValueError("Malformed task length, radiation quantity or threshold")
    horizon=None
    risk=task.get("false_start_target",.1)
    result=dict(clock=now.isoformat(),signal=signal,threshold_w_m2=threshold,task_minutes=length,
                latency_minutes=lag,past_samples=len(items),latest_observed_value=items.get(block[-1]),
                newest_visible_interval=max(z[0] for z in measured).isoformat() if measured else None,
                site_checks=["sensor health","measured POA and stability","wind and equipment state","site sign-off"],
                action="verify",next_review=(now+pd.Timedelta(minutes=1)).isoformat(),
                array_orientation=task.get("array_orientation"))
    if threshold==THRESHOLD and length in DURATIONS and sufficient[0] and signal=="measured_ghi":
        config=json.loads((model_dir/"config.json").read_text(encoding="utf-8"))
        dist,duo=predict("lightgbm",x,c,model_dir)
        dist,duo=tempered(dist,duo,config["temperatures"]["lightgbm"])
        horizon=dict(zip(map(str,DURATIONS),map(float,endurance(dist)[0])))
        cut=config["thresholds"].get(f"lightgbm|{length}|{risk}")
        result.update(window_probability=horizon,joint_15min_gap_15min_probability=float(duo[0]),
                      selected_risk_target=risk,calibration_threshold=cut)
        if cut is not None:
            result["action"]="candidate_start_verify_on_site" if horizon[str(length)]>=cut else "wait"
    else:
        result["window_probability"]=horizon
        result["probability_status"]="not_calibrated_or_history_insufficient"
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,required=True)
    cli.add_argument("--models",type=Path,default=MODELS)
    args=cli.parse_args()
    job=json.loads(args.input.read_text(encoding="utf-8-sig"))
    print(json.dumps(advise(job,args.models),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
