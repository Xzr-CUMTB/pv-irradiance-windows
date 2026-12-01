"""Pair minute window labels with hourly ERA5 at each registered solar support."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from acquire import OUTPUT, ROOT, digest, records
from prepare_minutes import geometry, transpose
from windows import contiguous, month_blocks

FIELDS={"shortwave_radiation":"ghi","direct_normal_irradiance":"dni","diffuse_radiation":"dhi"}


def grid_distance(lat1,lon1,lat2,lon2):
    a,x,b,y=np.deg2rad([lat1,lon1,lat2,lon2])
    d=np.sin((b-a)/2)**2+np.cos(a)*np.cos(b)*np.sin((y-x)/2)**2
    return 6371*2*np.arcsin(np.sqrt(d))


def load_product(receipt,site):
    data=(ROOT/receipt["path"]).read_bytes()
    assert digest(data)==receipt["sha256"] and len(data)==int(receipt["bytes"])
    src=json.loads(data)
    assert src["timezone"] in {"GMT","UTC"} and src["utc_offset_seconds"]==0
    assert all(src["hourly_units"][field]=="W/m²" for field in FIELDS)
    f=pd.DataFrame(src["hourly"]).rename(columns=FIELDS)
    f.index=pd.DatetimeIndex(pd.to_datetime(f.pop("time"),utc=True))-pd.Timedelta(hours=1)
    assert f.index.is_unique and f.index.is_monotonic_increasing
    elevation,azimuth=geometry(f.index,site,minutes=False)
    poa=transpose(f.ghi.to_numpy(),f.dni.to_numpy(),f.dhi.to_numpy(),
                  elevation,azimuth,site.get("tilt",30),site.get("azimuth",180),reference=False)
    f["hourly_era5_transposed_poa"]=poa
    f["hourly_era5_ghi"]=f.ghi
    geo=dict(era5_grid_latitude=src["latitude"],era5_grid_longitude=src["longitude"],
             era5_grid_distance_km=grid_distance(site["latitude"],site["longitude"],src["latitude"],src["longitude"]),
             era5_elevation_m=src["elevation"])
    return f,geo


def station_hours(minute,site,signal):
    rows=[]
    for month,frame,hours in month_blocks(minute):
        level,_=geometry(hours,site,minutes=False)
        block=frame[signal].to_numpy().reshape(-1,60)
        keep=np.isfinite(block).all(axis=1)&(level>5)
        mat=block[keep]
        s,h,lag=contiguous(mat,600,15)
        rows.append(pd.DataFrame(dict(hour_utc=hours[keep],station_hour_mean_wm2=mat.mean(axis=1),
                                      scheduled_15min=s,movable_15min=h,earliest_within_hour_min=lag,
                                      site_solar_elevation_deg=level[keep],month=month)))
    return pd.concat(rows,ignore_index=True)


def bridge_hours(minute,site,signal,shift_method,product,model_column):
    aligned=minute.copy()
    if shift_method=="end_label_sensitivity":
        aligned.index-=pd.Timedelta(minutes=1)
    if shift_method=="fixed_mst_sensitivity":
        aligned.index+=pd.to_timedelta(aligned.clock_shift_fixed_mst_min,unit="min")
    if shift_method=="provider_utc_verified_day":
        aligned=aligned.loc[aligned.source_calendar.eq("2021-07-08")]
        aligned.index+=pd.to_timedelta(aligned.clock_shift_fixed_mst_min,unit="min")
    f=station_hours(aligned,site,signal)
    f["local_day"]=f.hour_utc.dt.tz_convert(site["local_timezone"]).dt.strftime("%Y-%m-%d")
    t=f.merge(product[[model_column]],left_on="hour_utc",right_index=True,how="left",validate="one_to_one")
    t=t.rename(columns={model_column:"product_hour_mean_wm2"})
    t["hourly_product_pass"]=t.product_hour_mean_wm2.ge(600).where(t.product_hour_mean_wm2.notna())
    return t


def score(t):
    valid=t.dropna(subset=["product_hour_mean_wm2"])
    p=valid.hourly_product_pass.astype(bool)
    error=valid.product_hour_mean_wm2-valid.station_hour_mean_wm2
    m=dict(full_station_hours=len(t),n_paired_hours=len(valid),day_blocks=valid.local_day.nunique(),
           bias_Wm2=error.mean(),MAE_Wm2=error.abs().mean(),RMSE_Wm2=np.sqrt(np.mean(error**2)))
    for field in ("scheduled_15min","movable_15min"):
        y=valid[field]
        m[f"{field}_both_pass"]=int((p&y).sum())
        m[f"{field}_product_only"]=int((p&~y).sum())
        m[f"{field}_site_window_only"]=int((~p&y).sum())
        m[f"{field}_neither"]=int((~p&~y).sum())
    return m


def common_clock_results(matched):
    arms=("archive_label_as_minute_start","fixed_mst_sensitivity")
    target=matched[matched.layer.eq("B2")&matched.minute_clock.isin(arms)].dropna(subset=["product_hour_mean_wm2"])
    parts={a:target.loc[target.minute_clock.eq(a)].set_index("hour_utc") for a in arms}
    shared=parts[arms[0]].index.intersection(parts[arms[1]].index)
    position={a:f.loc[shared].reset_index() for a,f in parts.items()}
    assert np.array_equal(position[arms[0]].product_hour_mean_wm2,position[arms[1]].product_hour_mean_wm2)
    return pd.DataFrame([dict(b2_utc_clock=a,scope="all frames in intersection of both UTC clocks",
                              **score(t)) for a,t in position.items()])


def bridge_plot_cells(matched):
    b2=matched.loc[(matched.layer=="B2")&(matched.minute_clock=="archive_label_as_minute_start")]
    keep=b2.dropna(subset=["product_hour_mean_wm2"]).copy()
    keep["product_bin_lower_Wm2"]=(keep.product_hour_mean_wm2//100*100).astype(int)
    keep["observed_bin_lower_Wm2"]=(keep.station_hour_mean_wm2//100*100).astype(int)
    return (keep.groupby(["product_bin_lower_Wm2","observed_bin_lower_Wm2"],sort=True)
            .size().reset_index(name="matched_hours"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default=OUTPUT,type=Path)
    arg=p.parse_args()
    table=pd.read_parquet(arg.out/"new_minutes.parquet")
    site=json.loads((arg.out/"new_station_metadata.json").read_text(encoding="utf8"))
    receipts={r["support"]:r for r in records() if r["typ"]=="era5" and r["status"] in ("downloaded","local_cached")}
    results,matched=[],[]
    for support,minute in table.groupby("support_id",sort=True):
        minute=minute.set_index("utc")
        info=site[support]
        if support not in receipts:
            results.append(dict(support_id=support,status="ERA5_NOT_AVAILABLE"))
            continue
        product,coordinates=load_product(receipts[support],info)
        schemas=[("B1","ghi","hourly_era5_ghi"),("B1","scenario_poa_30","hourly_era5_transposed_poa")]
        arms=["archive_label_as_minute_start","end_label_sensitivity"]
        if support=="NREL_PVDAQ_4":
            schemas=[("B2","measured_poa","hourly_era5_transposed_poa")]
            arms.append("fixed_mst_sensitivity")
            metadata_path=OUTPUT/"clock_probe_pvdaq.json"
            if metadata_path.exists():
                from clock_probe import offline
                check=offline()
                if check["contains_utc_field"] and check["provider_utc_offset_counts_hours"]=={"7.0":21600}:
                    arms.append("provider_utc_verified_day")
        for layer,signal,column in schemas:
            for clock in arms:
                facts=dict(layer=layer,support_id=support,signal=signal,station_role=info["role"],
                           product="Open-Meteo ERA5 historical mean at nearest grid",
                           product_signal=column,minute_clock=clock,fixture_tilt_deg=info.get("tilt",30),
                           fixture_azimuth_deg=info.get("azimuth",180),**coordinates)
                joined=bridge_hours(minute,info,signal,clock,product,column)
                matched.append(joined.assign(**facts))
                stats=score(joined)
                results.append(dict(**facts,**stats,status="paired" if stats["n_paired_hours"] else "NO_MATCH"))
    columns=["layer","support_id","signal","minute_clock","n_paired_hours","bias_Wm2","MAE_Wm2",
             "scheduled_15min_product_only","movable_15min_site_window_only","era5_grid_distance_km"]
    res=pd.DataFrame(results)
    res.to_csv(arg.out/"bridge_summary.csv",index=False)
    checks=pd.concat(matched,ignore_index=True)
    checks.to_csv(arg.out/"bridge_hourly.csv",index=False)
    common_clock_results(checks).to_csv(arg.out/"bridge_clock_common.csv",index=False)
    bridge_plot_cells(checks).to_csv(arg.out/"bridge_plot_cells.csv",index=False)
    print(res[columns].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
