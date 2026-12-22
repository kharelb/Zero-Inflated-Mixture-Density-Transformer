"""
Download the CHIME/FRB Catalog 2 table (every burst, every column) from the CHIME/FRB API.

    python scripts/download_catalog2.py --out-dir data/catalog2

Writes `CHIME_FRB_Catalog2_<version>.csv` and a `..._metadata.json` file with the units and
descriptions of the columns.  The paper uses version 20251231.  Note that the table has one
row per sub-burst: the event-level values (the ones used as `fitburst` truth in the paper)
are the rows with `sub_num == 0`.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

API = "https://chime-frb.ca/api/v1"


def make_session() -> requests.Session:
    """HTTP session that retries on rate limits and server errors."""
    session = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                    allowed_methods=["GET"])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def download_metadata(session: requests.Session, catalog: str, version: str) -> dict:
    """Column names, units and descriptions of the catalog."""
    response = session.get(f"{API}/catalogs/{catalog}", params={"version": version}, timeout=60)
    response.raise_for_status()
    return response.json()


def download_catalog(session: requests.Session, catalog: str, version: str) -> pd.DataFrame:
    """All rows of the catalog, following the API's pagination."""
    url = f"{API}/catalogs/{catalog}/bursts"
    params = {"version": version, "per_page": 1000, "view": "all"}
    rows, total = [], None
    with tqdm(desc=f"CHIME/FRB {catalog}", unit="rows") as bar:
        while url:
            response = session.get(url, params=params, timeout=60)
            response.raise_for_status()
            page = response.json()
            if total is None:
                total = page["total"]
                bar.total = total
                bar.refresh()
            rows.extend(page["rows"])
            bar.update(len(page["rows"]))
            url = page["links"]["next"]
            params = None                       # the "next" link already carries the query
    if len(rows) != total:
        raise RuntimeError(f"expected {total} rows but downloaded {len(rows)}")
    return pd.DataFrame(rows)


def main():
    """Download the catalog and its metadata and save them as CSV and JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default="catalog2")
    parser.add_argument("--version", default="20251231")
    parser.add_argument("--out-dir", default="data/catalog2")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"CHIME_FRB_{args.catalog.capitalize()}_{args.version}"

    with make_session() as session:
        metadata = download_metadata(session, args.catalog, args.version)
        (out_dir / f"{stem}_metadata.json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")
        table = download_catalog(session, args.catalog, args.version)

    # Keep event IDs as text: they are identifiers, not numbers.
    if "event_id" in table.columns:
        table["event_id"] = table["event_id"].astype("string")
    table.to_csv(out_dir / f"{stem}.csv", index=False)

    print(f"{len(table)} rows, {table.shape[1]} columns, "
          f"{table['event_id'].nunique() if 'event_id' in table else '?'} unique events")
    print(f"saved to {out_dir / (stem + '.csv')}")


if __name__ == "__main__":
    main()
