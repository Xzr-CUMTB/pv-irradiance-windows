"""Check one official Parquet counterpart for independent UTC clock metadata."""
import argparse
from io import BytesIO
import json
from urllib.parse import urlencode
from xml.etree import ElementTree

import pandas as pd
import requests

from acquire import OUTPUT, RAW, S3, digest, load_roles


def offline():
    expected=RAW/"metadata/pvdaq4_clock_20210708.parquet"
    if not expected.exists():
        return {"status":"UTC_METADATA_UNAVAILABLE"}
    buf=expected.read_bytes()
    table=pd.read_parquet(BytesIO(buf))
    result = dict(status="downloaded_and_parsed",sha256=digest(buf),
                  bytes=len(buf),rows=len(table),fields=table.columns.tolist(),
                  contains_utc_field="utc_measured_on" in table)
    if {"measured_on","utc_measured_on"} <= set(table.columns):
        local=pd.to_datetime(table["measured_on"]).dt.tz_localize(None)
        utc=pd.to_datetime(table["utc_measured_on"],utc=True).dt.tz_localize(None)
        offsets = (utc-local).dt.total_seconds()/3600
        result["provider_utc_offset_counts_hours"]={str(k):int(v) for k,v in offsets.value_counts().to_dict().items()}
        csv=RAW/"minute/PVDAQ_4/system_4__date_2021_07_08.csv"
        narrow=pd.read_csv(csv,usecols=["measured_on","poa_irradiance__313"])
        narrow["measured_on"]=pd.to_datetime(narrow.measured_on)
        channel=table.loc[table.metric_id.eq(313),["measured_on","value"]]
        joint=narrow.merge(channel,how="inner",validate="one_to_one",on="measured_on")
        result["channel_313_matches"] = len(joint)
        result["channel_313_absolute_max_difference_Wm2"]=(joint.value-joint["poa_irradiance__313"]).abs().max()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline",action="store_true")
    arg=p.parse_args()
    load_roles()
    result_path=OUTPUT/"clock_probe_pvdaq.json"
    if arg.offline:
        result = {}
        result.update(**offline())
        result_path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(result),flush=True)
        return
    base="system_id=4/year=2021/month=7/day=8/"
    records=[]
    dest=RAW/"metadata/pvdaq4_clock_20210708.parquet"
    for stem in ("pvdaq/parquet/pvdata/","pvdata/"):
        url=S3+"/?"+urlencode({"list-type":"2","prefix":stem+base,"max-keys":4})
        record=dict(request=url,status="not_found")
        records.append(record)
        try:
            r=requests.get(url,timeout=(8,15))
            record.update(http=r.status_code,bytes=len(r.content))
            r.raise_for_status()
            xml=ElementTree.fromstring(r.content)
            items = [e.text for e in xml.iter() if e.tag.endswith("}Key")]
            parquet=[path for path in items if path.endswith(".parquet")]
            if not parquet:
                continue
            address=S3+"/"+parquet[0]
            packet=requests.get(address,timeout=(8,20))
            record.update(object_url=address,object_http=packet.status_code)
            packet.raise_for_status()
            assert packet.content.startswith(b"PAR1") and packet.content.endswith(b"PAR1")
            with dest.open("xb") as out:
                out.write(packet.content)
            record.update(status="counterpart_obtained",sha256=digest(packet.content))
            break
        except (AssertionError, OSError, ElementTree.ParseError, requests.RequestException) as error:
            record["reason"]=str(error)
    result=dict(scope="metadata cross-check of 2021-07-08, already within registered CSV coverage; no new samples",
                checks=records,**offline())
    result_path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
