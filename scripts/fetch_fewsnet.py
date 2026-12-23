"""Download FEWS NET historical Current Situation (CS) IPC classifications (2011-2023)
and exact FNID GPS centroids from the public FEWS NET Data Warehouse (FDW) API.

Saves:
  - data/fewsnet_cs_2011_2023.csv
  - data/fewsnet_centroids.csv

2011-2023 only (disjoint from the 2024-2025 IPC test set).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import time
import urllib.request

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_CS = DATA_DIR / "fewsnet_cs_2011_2023.csv"
OUT_CENT = DATA_DIR / "fewsnet_centroids.csv"

# All 50 IPC countries + major FEWS NET countries (ISO-2 -> ISO-3)
ISO2_TO_ISO3 = {
    "AF": "AFG", "AO": "AGO", "BI": "BDI", "BJ": "BEN", "BF": "BFA",
    "BD": "BGD", "CF": "CAF", "CI": "CIV", "CM": "CMR", "CD": "COD",
    "CV": "CPV", "DJ": "DJI", "DO": "DOM", "EC": "ECU", "ET": "ETH",
    "GH": "GHA", "GN": "GIN", "GM": "GMB", "GW": "GNB", "GT": "GTM",
    "HN": "HND", "HT": "HTI", "KE": "KEN", "LB": "LBN", "LR": "LBR",
    "LS": "LSO", "MG": "MDG", "ML": "MLI", "MZ": "MOZ", "MR": "MRT",
    "MW": "MWI", "NA": "NAM", "NE": "NER", "NG": "NGA", "PK": "PAK",
    "PS": "PSE", "SD": "SDN", "SN": "SEN", "SL": "SLE", "SV": "SLV",
    "SO": "SOM", "SS": "SSD", "SZ": "SWZ", "TD": "TCD", "TG": "TGO",
    "TL": "TLS", "TZ": "TZA", "UG": "UGA", "YE": "YEM", "ZM": "ZMB",
    # Extra FEWS NET countries
    "ZW": "ZWE", "RW": "RWA", "NI": "NIC", "MM": "MMR",
}

CS_URL = (
    "https://fdw.fews.net/api/ipcphase/"
    "?country_code={cc}&scenario=CS&preference=best"
    "&start_date=2011-01-01&end_date=2023-12-31&format=csv&fields=simple"
)
GEO_URL = "https://fdw.fews.net/api/geographicunit/?country_code={cc}&format=json"


def fetch_url(url: str, timeout: int = 60) -> bytes:
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "foodshock/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed {url}: {last_err}")


def fetch_country(cc: str, iso3: str):
    cs_raw = fetch_url(CS_URL.format(cc=cc), timeout=90).decode("utf-8-sig", errors="replace")
    rows = []
    fnids_needed = set()
    reader = csv.DictReader(io.StringIO(cs_raw))
    for r in reader:
        val_s = (r.get("value") or "").strip()
        fnid = (r.get("fnid") or "").strip()
        p_start = (r.get("projection_start") or "").strip()
        p_end = (r.get("projection_end") or "").strip()
        if not (val_s and fnid and p_start):
            continue
        try:
            ph = int(round(float(val_s)))
        except ValueError:
            continue
        if ph < 1 or ph > 5:
            continue
        rows.append((
            iso3,
            cc,
            fnid,
            (r.get("geographic_unit_name") or "").strip(),
            (r.get("geographic_unit_full_name") or "").strip(),
            p_start,
            p_end,
            ph,
        ))
        fnids_needed.add(fnid)

    cents = []
    if fnids_needed:
        geo_raw = fetch_url(GEO_URL.format(cc=cc), timeout=60).decode("utf-8", errors="replace")
        geo = json.loads(geo_raw)
        seen = set()
        for g in geo:
            fnid = g.get("fnid")
            c = g.get("centroid")
            if fnid in fnids_needed and fnid not in seen and isinstance(c, list) and len(c) == 2:
                seen.add(fnid)
                lon, lat = float(c[0]), float(c[1])
                cents.append((iso3, cc, fnid, g.get("name") or "", g.get("admin_1") or "", lat, lon))
    return iso3, rows, cents


def main():
    t0 = time.time()
    all_rows = []
    all_cents = []
    done = 0
    total = len(ISO2_TO_ISO3)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_country, cc, iso3): iso3 for cc, iso3 in ISO2_TO_ISO3.items()}
        for fut in as_completed(futs):
            iso3 = futs[fut]
            done += 1
            try:
                _, rows, cents = fut.result()
                all_rows.extend(rows)
                all_cents.extend(cents)
                if rows:
                    print(f"  [{done:2d}/{total}] {iso3}: {len(rows):6,d} rows, {len(cents):4,d} centroids ({time.time()-t0:.1f}s)")
            except Exception as e:
                print(f"  [{done:2d}/{total}] {iso3}: ERROR {e}")

    with open(OUT_CS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country", "cc", "fnid", "area", "full_name", "date_from", "date_to", "phase"])
        w.writerows(all_rows)

    with open(OUT_CENT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country", "cc", "fnid", "area", "admin1", "lat", "lon"])
        w.writerows(all_cents)

    print(
        f"\nSaved {len(all_rows):,} FEWS NET rows -> {OUT_CS} ({OUT_CS.stat().st_size/1e6:.2f} MB)"
        f"\nSaved {len(all_cents):,} FEWS NET centroids -> {OUT_CENT} ({OUT_CENT.stat().st_size/1e6:.2f} MB)"
        f" in {time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
