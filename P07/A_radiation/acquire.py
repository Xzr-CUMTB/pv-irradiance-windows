"""Registered source locations and validated acquisition receipt access."""
from dataclasses import dataclass
from datetime import date
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

HERE = Path(__file__).absolute().parent
ROOT = HERE.parents[1]
RAW = HERE / "raw"
OUTPUT = ROOT / "outputs/P07/A"
PROTOCOL = HERE / "metadata_roles.json"
S3 = "https://oedi-data-lake.s3.amazonaws.com"
NOAA = "https://gml.noaa.gov/aftp/data/radiation/surfrad"
ERA5 = "https://archive-api.open-meteo.com/v1/archive"
STATIONS = {
    "dra": ("Desert_Rock_NV", 36.62373, -116.01947),
    "psu": ("Penn_State_PA", 40.72012, -77.93085),
    "4": ("PVDAQ_4", 39.7406, -105.1774),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_roles():
    data = PROTOCOL.read_bytes()
    assert digest(data) == PROTOCOL.with_suffix(".sha256").read_text(encoding="utf-8").strip()
    return json.loads(data)["new_roles"]


@dataclass(frozen=True)
class Entry:
    support: str
    typ: str
    calendar: str
    url: str
    relative: str
    license: str


def inputs(roles):
    for station in roles:
        code = station["station_code"]
        slug, latitude, longitude = STATIONS[code]
        year = station["year"]
        first, last = station["days_inclusive"]
        for month in station["months"]:
            for day in range(first, last + 1):
                dt = date(year, month, day)
                if code == "4":
                    name = f"system_4__date_{year}_{month:02d}_{day:02d}.csv"
                    key = f"pvdaq/csv/pvdata/system_id=4/year={year}/month={month}/day={day}/{name}"
                    url = S3 + "/" + key
                    license = "CC BY 4.0, PVDAQ dataset"
                else:
                    name = f"{code}{year%100:02d}{dt.timetuple().tm_yday:03d}.dat"
                    url = f"{NOAA}/{slug}/{year}/{name}"
                    license = "NOAA GML United States Government observational data"
                yield Entry(station["id"], "minute", dt.isoformat(), url,
                            f"minute/{slug}/{name}", license)
        param = dict(latitude=latitude, longitude=longitude,
                     start_date=f"{year}-01-07", end_date=f"{year}-10-22",
                     models="era5", timezone="UTC", cell_selection="nearest",
                     hourly="shortwave_radiation,direct_normal_irradiance,diffuse_radiation")
        yield Entry(station["id"], "era5", str(year), ERA5+"?"+urlencode(param),
                    f"hourly/{slug}_{year}.json", "CC BY 4.0, Open-Meteo API")


def records():
    manifest = OUTPUT / "acquisition_attempts.csv"
    if not manifest.exists():
        return []
    with manifest.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))
