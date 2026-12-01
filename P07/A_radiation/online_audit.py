"""Estimate site-specific paired day-block intervals for decision outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from online_data import OUT


def intervals(trace):
    methods=[("lightgbm","history_min_persistence"),("survival_gru","lightgbm"),("lightgbm","latest_threshold")]
    output=[]
    rng=np.random.default_rng(120701)
    for site,site_data in trace.groupby("site"):
        for a,b in methods:
            sub=site_data[site_data.method.isin([a,b])]
            left=sub[sub.method.eq(a)].set_index("issue").sort_index()
            right=sub[sub.method.eq(b)].set_index("issue").sort_index()
            assert left.index.equals(right.index) and left.oracle.equals(right.oracle)
            cols=["success","failed","started","wait_min"]
            data=pd.concat([left[cols].astype(int).add_suffix("_a"),right[cols].astype(int).add_suffix("_b"),
                            left.local_day,left.oracle.astype(int),pd.Series(1,index=left.index,name="n")],axis=1)
            blocks=data.groupby("local_day").sum()
            w=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),2000)
            boot=pd.DataFrame(w@blocks.to_numpy(),columns=blocks.columns)
            boot.loc[len(boot)]=blocks.sum()
            f={"capture_difference":(boot.success_a-boot.success_b)/boot.oracle.replace(0,np.nan),
               "false_start_rate_difference":boot.failed_a/boot.started_a.replace(0,np.nan)-
                                               boot.failed_b/boot.started_b.replace(0,np.nan),
               "waiting_difference_min":(boot.wait_min_a-boot.wait_min_b)/boot.n}
            for n,x in f.items():
                used=x.iloc[:-1].dropna()
                lo,hi=np.quantile(used,[.025,.975]) if len(used) else (np.nan,np.nan)
                output.append(dict(site=site,method=a,reference=b,metric=n,n=len(left),day_blocks=len(blocks),
                                   finite_draws=len(used),point=x.iloc[-1],q025=lo,q975=hi))
    return pd.DataFrame(output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    result = intervals(pd.read_csv(args.out / "online_ledger.csv"))
    result.to_csv(args.out / "online_day_intervals.csv", index=False)
    print(f"Computed {len(result)} paired day-block estimates.")


if __name__ == "__main__":
    main()
