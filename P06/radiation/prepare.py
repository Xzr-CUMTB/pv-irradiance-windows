"""Rebuild auditable minute geometry and measurements from DOI-locked public tables."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pvlib

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[1]


SOURCE = {"ghi": "SWD [W/m**2]", "dni": "DIR [W/m**2]", "dhi": "DIF [W/m**2]"}
STATIONS = {
    "BSRN_XIANGHE_044": (39.754, 116.962, "Asia/Shanghai"),
    "BSRN_TATENO_016": (36.0581, 140.1258, "Asia/Tokyo"),
}


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_month(row):
    assert row.role in {"train", "calibrate", "mechanism_evaluation", "external_mechanism"}
    assert row.month <= "2014-12" and row.month[:4] != "2010" and row.month != "2009-11"
    path = ROOT / row.local_path
    assert path.parent == HERE.parent / "raw/radiation"
    raw = path.read_bytes()
    assert sha_bytes(raw) == row.sha256 and len(raw) == row.downloaded_bytes
    meta, body = raw.split(b"*/", 1)
    assert row.doi.encode() in meta and b"BSRN-1.0" in meta and raw.endswith(b"\n")
    size = int(re.search(rb"Size:\s*(\d+) data points", meta)[1])
    data = pd.read_csv(BytesIO(body), sep="\t", encoding="utf-8")
    t = pd.DatetimeIndex(pd.to_datetime(data["Date/Time"], utc=True), name="utc")
    assert t.is_unique and t.is_monotonic_increasing and (t.strftime("%Y-%m") == row.month).all()
    number = int(data.drop(columns=["Date/Time","Height [m]"], errors="ignore").notna().sum().sum())
    assert number == size, (row.month, number, size)
    n_month = int(pd.Period(row.month,"M").days_in_month * 1440)
    assert len(t) <= n_month
    y = {name: pd.to_numeric(data[col], errors="coerce") for name,col in SOURCE.items()}
    valid = {name: (col.ge(-4) & col.le(1500)).to_numpy() for name,col in y.items()}
    obs = pd.DataFrame({name: np.where(valid[name],col.clip(lower=0),np.nan) for name,col in y.items()},index=t)
    lat,lon,tz = STATIONS[row.support_id]
    solar = pvlib.solarposition.get_solarposition(t+pd.Timedelta(seconds=30),lat,lon)
    cos_sza = np.cos(np.deg2rad(solar.apparent_zenith.to_numpy()))
    closure = np.abs(obs.ghi-obs.dhi-obs.dni*cos_sza)
    joint = obs.notna().all(axis=1)
    obs["component_closure_ok"] = joint & ((solar.apparent_elevation.to_numpy() < 10) | (closure <= np.maximum(50, .15*obs.ghi)))
    poa = pvlib.irradiance.get_total_irradiance(30,180,solar.apparent_zenith.to_numpy(),solar.azimuth.to_numpy(),
            obs.dni.to_numpy(),obs.ghi.to_numpy(),obs.dhi.to_numpy(),albedo=.20,model="isotropic")["poa_global"]
    obs["scenario_poa_30"] = np.where(obs.component_closure_ok,poa,np.nan)
    obs["solar_elevation_deg"] = solar.apparent_elevation.to_numpy()
    obs["solar_azimuth_deg"] = solar.azimuth.to_numpy()
    obs["support_id"],obs["role"],obs["month"],obs["local_timezone"] = row.support_id,row.role,row.month,tz
    numeric_cols = [*SOURCE, "scenario_poa_30","solar_elevation_deg","solar_azimuth_deg"]
    obs[numeric_cols] = obs[numeric_cols].astype("float32")
    return obs, dict(rows=len(obs), missing_calendar_minutes=n_month-len(obs), metadata_nonmissing_points=size,
                     valid_ghi=int(obs.ghi.count()), valid_dni=int(obs.dni.count()), valid_dhi=int(obs.dhi.count()),
                     valid_joint_components=int(joint.sum()), valid_derived_poa=int(obs.component_closure_ok.sum()),
                     negative_noise_clipped=sum(int((y[name].lt(0) & valid[name]).sum()) for name in SOURCE),
                     first_utc=t[0].isoformat(), last_utc=t[-1].isoformat(), latitude=lat, longitude=lon,
                     time_resolution="one-minute mean; midpoint geometry; UTC-labelled original",
                     measured_quantities="GHI,DNI,DHI",poa_usage="scenario_30deg_south_not_measured",
                     old_dataset_overlap="none by registered source month",
                     repository_license=row.license,download_status=row.status,step="parsed_and_screened")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--station",choices=("xianghe","external","both"),default="both")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    receipt_tables = []
    if a.station in {"xianghe","both"}:
        receipt_tables.append(("xianghe",pd.read_csv(HERE/"radiation_receipts_all.csv",dtype=str)))
    if a.station in {"external","both"} and (HERE/"radiation_receipts_external.csv").is_file():
        receipt_tables.append(("external",pd.read_csv(HERE/"radiation_receipts_external.csv",dtype=str)))
    checkpoints = []
    for label, frame in receipt_tables:
        frame["downloaded_bytes"] = frame.downloaded_bytes.astype(int)
        screened = frame[frame.status.eq("downloaded_header_verified")]
        obs, details = [], []
        for row in screened.sort_values("month").itertuples(index=False):
            df, quality = read_month(row)
            obs.append(df)
            details.append(dict(**row._asdict(),**quality))
        d=pd.concat(obs).reset_index()
        assert len(d)==sum(r["rows"] for r in details) and not d.duplicated("utc").any()
        d.to_parquet(a.out/f"{label}_minute.parquet",index=False)
        pd.DataFrame(details).to_csv(a.out/f"{label}_quality.csv",index=False)
        summary=d.groupby("role",sort=True).agg(rows=("utc","size"),months=("month","nunique"),
             start=("utc","min"),end=("utc","max"),valid_ghi=("ghi","count"),
             valid_poa=("scenario_poa_30","count")).reset_index()
        report = dict(station=label,months_attempted=len(frame),months_parsed=len(screened),
            source_collection="PANGAEA.931828" if label=="xianghe" else "PANGAEA.968727",
            by_role=json.loads(summary.to_json(orient="records",date_format="iso")),
            sha256_derivative=sha_bytes((a.out/f"{label}_minute.parquet").read_bytes()))
        checkpoints.append(report)
        print(json.dumps(report,ensure_ascii=False),flush=True)
    registered = [k for k in ("xianghe","external") if (a.out/f"{k}_quality.csv").is_file()]
    pd.concat([pd.read_csv(a.out/f"{k}_quality.csv") for k in registered],
              ignore_index=True).to_csv(a.out/"radiation_native_coverage.csv",index=False)
    for record in checkpoints:
        (a.out/f"native_summary_{record['station']}.json").write_text(
            json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    merged=[json.loads((a.out/f"native_summary_{k}.json").read_text(encoding="utf-8"))
            for k in registered if (a.out/f"native_summary_{k}.json").is_file()]
    if "xianghe" in registered and not (a.out/"native_summary_xianghe.json").is_file():
        previous=json.loads((a.out/"native_summary.json").read_text(encoding="utf-8"))
        assert previous[0]["station"]=="xianghe"
        merged=[previous[0],*merged]
    (a.out/"native_summary.json").write_text(json.dumps(merged,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
