"""Materialize the exact public archive objects used by the experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import requests


ROOT = Path(__file__).absolute().parent
MANIFEST = ROOT / "data_sources/inputs.csv"
ARCHIVE = Path("P07/A_radiation/raw")
OUT = ROOT / "outputs/P07/A"
PROVIDERS = {
    "doi.pangaea.de",
    "gml.noaa.gov",
    "archive-api.open-meteo.com",
    "oedi-data-lake.s3.amazonaws.com",
}


def check(path, row):
    if not path.is_file() or path.stat().st_size != int(row["bytes"]):
        return False
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == row["sha256"]


def materialize(row, cache_root):
    target = ROOT / row["path"]
    if check(target, row):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        if cache_root is not None:
            shutil.copyfile(cache_root / row["path"], partial)
        else:
            request = requests.Request("GET", row["url"]).prepare()
            address = urlsplit(request.url)
            if address.scheme != "https" or address.hostname not in PROVIDERS:
                raise ValueError(f"Unexpected source URL: {request.url}")
            with requests.Session() as client, client.send(request, stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for block in response.iter_content(chunk_size=256 * 1024):
                        stream.write(block)
        if not check(partial, row):
            raise ValueError(f"Size or SHA-256 changed: {row['url']}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, help="Read originals from a local copy of the exact archive tree")
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(lambda row: materialize(row, args.cache_root), rows))
    OUT.mkdir(parents=True, exist_ok=True)
    receipts = [
        dict(support=r["support"], typ=r["kind"], calendar=r["calendar"], url=r["url"],
             relative=Path(r["path"]).relative_to(ARCHIVE).as_posix(), path=r["path"],
             status="local_cached", http=200, bytes=r["bytes"], sha256=r["sha256"])
        for r in rows if r["group"] == "external"
    ]
    with (OUT / "acquisition_attempts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(receipts[0]))
        writer.writeheader()
        writer.writerows(receipts)
    print(f"Verified {len(rows)} public archive objects (size and SHA-256).")


if __name__ == "__main__":
    main()
