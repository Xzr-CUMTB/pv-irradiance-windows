"""Decode and independently check the frozen P07 minute acquisition receipts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

from acquire import HERE, OUTPUT, RAW, ROOT, STATIONS, digest, inputs, load_roles, records

RECEIPTS = ("downloaded", "local_cached")
QUALITY_LABEL = "P07 range -4..1500 W/m² and archived QC=0 where present"
BASE_POA = (30,180)
ORI_FIELDS = ("latitude","longitude","local_timezone")


def finite_measure(x):
    numeric = pd.to_numeric(x, errors="coerce")
    return numeric.where(numeric.between(-4,1500)).clip(lower=0)


def geometry(index, site, minutes=True):
    midpoint = index + pd.Timedelta(seconds=30 if minutes else 1800)
    p = pvlib.solarposition.get_solarposition(midpoint,site["latitude"],site["longitude"])
    return p.apparent_elevation.to_numpy(), p.azimuth.to_numpy()


def transpose(ghi, dni, dhi, elevation, azimuth, tilt, direction, reference=True):
    poa = pvlib.irradiance.get_total_irradiance(tilt,direction,90-elevation,azimuth,dni,ghi,dhi,
                                               albedo=.2,model="isotropic")["poa_global"]
    if not reference:
        return np.asarray(poa,dtype=float)
    closure = np.abs(ghi-dhi-dni*np.sin(np.deg2rad(elevation)))
    plausible = (elevation<10)|(closure<=np.maximum(50,.15*ghi))
    return np.where(plausible,poa,np.nan)


def decode_noaa(path, info, calendar):
    raw, meta = pvlib.iotools.read_surfrad(path)
    assert abs(meta["latitude"]-info["latitude"])<.01 and abs(meta["longitude"]-info["longitude"])<.01
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    assert raw.index.strftime("%Y-%m-%d").isin([calendar]).all()
    assert len(raw)<=1440
    frame = pd.DataFrame(index=raw.index)
    for name in ("ghi","dni","dhi"):
        frame[name+"_qc_flag"] = raw[name+"_flag"]
        frame[name] = finite_measure(raw[name]).where(raw[name+"_flag"].eq(0))
    frame["ghi_min"] = np.nan
    frame["measured_poa"] = np.nan
    frame["measured_poa_alt"] = np.nan
    return frame, "NOAA SURFRAD native UTC archive minute averages"


def pvdaq_site():
    src = RAW/"metadata/pvdaq4.json"
    if not src.exists():
        return None
    meta = json.loads(src.read_text(encoding="utf-8"))
    site = meta["Site"]
    mount = meta["Mount"]["Mount 0"]
    if int(meta["System"]["system_id"])!=4 or str(mount["tracking"]).lower()!="f":
        raise ValueError("Expected the documented fixed PVDAQ system 4")
    return dict(latitude=float(site["latitude"]),longitude=float(site["longitude"]),
                tilt=float(mount["tilt"]),azimuth=float(mount["azimuth"]),climate=site["climate_type"])


def decode_pvdaq(path, info, calendar):
    # OEDI's system metadata and data dictionary tie this archive's measured_on
    # to the instrument-local clock and channel 313 to array-plane irradiance.
    raw=pd.read_csv(path,usecols=["system_id","measured_on","poa_irradiance__313"])
    assert raw.system_id.eq(4).all()
    local=pd.DatetimeIndex(pd.to_datetime(raw.measured_on,format="%Y-%m-%d %H:%M:%S"))
    assert local.strftime("%Y-%m-%d").isin([calendar]).all() and local.is_unique
    assert len(local)<=1440 and local.is_monotonic_increasing
    periods=np.diff(local.asi8)//60_000_000_000
    assert (periods>=1).all() and np.median(periods)==1
    actual=local.tz_localize(info["local_timezone"],ambiguous="raise",nonexistent="raise").tz_convert("UTC")
    fixed=local.tz_localize("Etc/GMT+7").tz_convert("UTC")
    frame=pd.DataFrame(index=actual)
    frame["measured_poa"]=finite_measure(raw["poa_irradiance__313"]).to_numpy()
    frame["clock_shift_fixed_mst_min"]=(fixed-actual).total_seconds()/60
    for signal in ("ghi","dni","dhi","ghi_min","measured_poa_alt"):
        frame[signal]=np.nan
    return frame, "local measured_on; America/Denver main; fixed year-round MST sensitivity; minute statistic/anchor undocumented"


def metadata():
    result={}
    for r in load_roles():
        code = r["station_code"]
        _, lat, lon = STATIONS[code]
        site = dict(support_id=r["id"], latitude=lat,longitude=lon,local_timezone=r["tz"],
                     role=r["role"],source=r["dataset"], scope=r["scope"])
        if code=="4":
            site.update(pvdaq_site() or {})
        result[site["support_id"]]=site
    return result


def reread_receipt(entry,receipt,info):
    name=Path(receipt["path"])
    assert name.as_posix() == (RAW/entry.relative).relative_to(ROOT).as_posix()
    path = ROOT/name
    raw = path.read_bytes()
    assert digest(raw)==receipt["sha256"] and len(raw)==int(receipt["bytes"])
    if entry.support=="NREL_PVDAQ_4":
        data, clock=decode_pvdaq(path,info,entry.calendar)
    else:
        data, clock=decode_noaa(path,info,entry.calendar)
    if data.empty:
        return data, dict(rows=0,time_anchor=clock)
    index = pd.DatetimeIndex(data.index)
    assert index.tz is not None and index.floor("min").equals(index)
    elevation, azimuth = geometry(index,info)
    data["solar_elevation_deg"]=elevation
    data["solar_azimuth_deg"]=azimuth
    args=[data[x].to_numpy() for x in ("ghi","dni","dhi")]
    data["scenario_poa_30"]=transpose(*args,elevation,azimuth,*BASE_POA)
    for k,v in info.items():
        if k in (*ORI_FIELDS,"support_id","role"):
            data[k]=v
    data["source_calendar"] = entry.calendar
    data.index.name = "utc"
    data = data.reset_index()
    counts={f"valid_{signal}":int(data[signal].count()) for signal in
            ("ghi","dni","dhi","scenario_poa_30","measured_poa","measured_poa_alt")}
    return data, dict(rows=len(data),time_anchor=clock,**counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    arg = parser.parse_args()
    out = arg.out
    out.mkdir(exist_ok=True,parents=True)
    phase = records()
    indexed = {q["relative"]:q for q in phase}
    site = metadata()
    frames, ledger = [], []
    for entry in inputs(load_roles()):
        if entry.typ!="minute":
            continue
        receipt = indexed.get(entry.relative)
        key = dict(support_id=entry.support,calendar=entry.calendar,source_license=entry.license,
                   source_url=entry.url,role=site[entry.support]["role"])
        if not receipt or receipt["status"] not in RECEIPTS:
            label = receipt["status"] if receipt else "not_acquired"
            ledger.append(dict(**key,status=label,rows=0,http=receipt["http"] if receipt else ""))
            continue
        data, quality = reread_receipt(entry,receipt,site[entry.support])
        if not data.empty:
            frames.append(data)
        ledger.append(dict(**key,**quality,status="decoded" if len(data) else "downloaded_unqualified",
                           bytes=int(receipt["bytes"]),sha256=receipt["sha256"],http=int(receipt["http"])))
    canon = pd.concat(frames,ignore_index=True).sort_values(["support_id","utc"])
    assert not canon.duplicated(["support_id","utc"]).any()
    canon.to_parquet(out/"new_minutes.parquet",index=False)
    pd.DataFrame(ledger).to_csv(out/"new_coverage.csv",index=False)
    coverage = (pd.DataFrame(ledger).groupby("support_id").agg(
        registered_days=("calendar","size"),decoded_days=("status",lambda x: x.eq("decoded").sum()),
        native_minutes=("rows","sum")))
    (out/"new_station_metadata.json").write_text(json.dumps(site,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(coverage.to_string(),flush=True)


if __name__ == "__main__":
    main()
