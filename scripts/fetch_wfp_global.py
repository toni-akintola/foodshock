"""Download and aggregate Global WFP Food Prices (2011-2025) from HDX into a compact
hyperinflation-proof monthly market & country food-price shock index (.npz).

Causal features:
  - Spatial relative local price: log(local_price) - national median log(local_price)
  - USD food inflation: 3-month and 12-month log change in USD price per (market, commodity, unit)
  - Relative 3-month local inflation: market 3m log change minus national median 3m log change
  - Causal USD z-score: standardized against prior history (<= ym - 12, min 6 obs)

Saves: data/wfp_global_monthly_2011_2025.npz
"""

import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import math
from pathlib import Path
import time
import urllib.request

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_NPZ = DATA_DIR / "wfp_global_monthly_2011_2025.npz"
PKG_URL = "https://data.humdata.org/api/3/action/package_show?id=global-wfp-food-prices"
HEADERS = {"User-Agent": "foodshock/1.0"}

STAPLE_CATS = {
    "cereals and tubers",
    "pulses and nuts",
    "oil and fats",
    "meat, fish and eggs",
}


def fetch_bytes(url: str, timeout: int = 120) -> bytes:
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed {url}: {last_err}")


def fetch_year(year: int, url: str):
    raw = fetch_bytes(url, timeout=180).decode("utf-8-sig", errors="replace")
    # Aggregate to (country, market_id, lat, lon, comm_key, ym) -> list of (log_usd, log_loc)
    markets = {}  # market_id -> (country, lat, lon)
    obs = collections.defaultdict(list)  # (market_id, comm_key, ym) -> [(log_usd, log_loc)]
    reader = csv.DictReader(io.StringIO(raw))
    n_rows = 0
    for r in reader:
        cat = (r.get("category") or "").strip().lower()
        if cat not in STAPLE_CATS:
            continue
        dt = (r.get("date") or "").strip()
        if len(dt) < 7:
            continue
        c = (r.get("countryiso3") or "").strip().upper()
        mid = (r.get("market_id") or "").strip()
        cid = (r.get("commodity_id") or "").strip()
        unit = (r.get("unit") or "").strip()
        ptype = (r.get("pricetype") or "").strip()
        if not (c and mid and cid):
            continue
        try:
            lat = float(r.get("latitude") or "")
            lon = float(r.get("longitude") or "")
            usd = float(r.get("usdprice") or "")
            loc = float(r.get("price") or "")
        except ValueError:
            continue
        if usd <= 0 or loc <= 0 or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        ym = int(dt[:4]) * 12 + int(dt[5:7])
        if mid not in markets:
            markets[mid] = (c, lat, lon)
        obs[(mid, f"{cid}|{unit}|{ptype}", ym)].append((math.log(usd), math.log(loc)))
        n_rows += 1

    # Collapse multiple dates within same month to median
    collapsed = {}
    for k, vals in obs.items():
        if len(vals) == 1:
            collapsed[k] = vals[0]
        else:
            u = float(np.median([v[0] for v in vals]))
            l = float(np.median([v[1] for v in vals]))
            collapsed[k] = (u, l)
    return year, n_rows, markets, collapsed


def main():
    t0 = time.time()
    pkg = json.loads(fetch_bytes(PKG_URL, timeout=30).decode("utf-8"))["result"]
    year_urls = {}
    for r in pkg["resources"]:
        name = (r.get("name") or "").strip()
        for yr in range(2010, 2026):
            if name.endswith(f" {yr}"):
                year_urls[yr] = r["url"]
    print(f"Found {len(year_urls)} yearly WFP global CSVs (2010-2025)", flush=True)

    all_markets = {}
    # series[(mid, comm_key)][ym] = (log_usd, log_loc)
    series = collections.defaultdict(dict)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_year, yr, url): yr for yr, url in sorted(year_urls.items())}
        for fut in as_completed(futs):
            yr, n_rows, mkts, col = fut.result()
            all_markets.update(mkts)
            for (mid, ckey, ym), val in col.items():
                series[(mid, ckey)][ym] = val
            print(f"  Year {yr}: {n_rows:7,d} staple rows, {len(col):6,d} market-comm-months ({time.time()-t0:.1f}s)", flush=True)

    print(f"Total unique markets: {len(all_markets):,}, series: {len(series):,} ({time.time()-t0:.1f}s)", flush=True)

    # 1. National median log_loc per (country, comm_key, ym) for spatial relative price
    nat_loc_vals = collections.defaultdict(list)
    nat_loc3_vals = collections.defaultdict(list)
    for (mid, ckey), ym_map in series.items():
        c = all_markets[mid][0]
        for ym, (_, l_cur) in ym_map.items():
            nat_loc_vals[(c, ckey, ym)].append(l_cur)
            prev3 = ym_map.get(ym - 3)
            if prev3 is not None:
                nat_loc3_vals[(c, ckey, ym)].append(l_cur - prev3[1])

    nat_loc_med = {k: float(np.median(v)) for k, v in nat_loc_vals.items() if len(v) >= 2}
    nat_loc3_med = {k: float(np.median(v)) for k, v in nat_loc3_vals.items() if len(v) >= 2}
    del nat_loc_vals, nat_loc3_vals

    # 2. Compute per-(mid, ym) shock lists across staple commodities
    mkt_rel_loc = collections.defaultdict(list)
    mkt_usd_yoy = collections.defaultdict(list)
    mkt_usd_3m = collections.defaultdict(list)
    mkt_loc_3m_rel = collections.defaultdict(list)
    mkt_usd_z = collections.defaultdict(list)

    cnt_usd_yoy = collections.defaultdict(list)
    cnt_usd_3m = collections.defaultdict(list)
    cnt_usd_z = collections.defaultdict(list)

    min_ym = 2011 * 12 + 1
    max_ym = 2025 * 12 + 12

    for (mid, ckey), ym_map in series.items():
        c = all_markets[mid][0]
        sorted_yms = sorted(ym_map.keys())
        hist_u = []
        hist_yms = []
        j_ptr = 0  # pointer to maintain strictly causal history <= ym - 12

        for ym in sorted_yms:
            u_cur, l_cur = ym_map[ym]
            while j_ptr < len(sorted_yms) and sorted_yms[j_ptr] <= ym - 12:
                hist_yms.append(sorted_yms[j_ptr])
                hist_u.append(ym_map[sorted_yms[j_ptr]][0])
                j_ptr += 1

            if ym < min_ym or ym > max_ym:
                continue

            # Spatial relative local price (hyperinflation cancels out)
            nm = nat_loc_med.get((c, ckey, ym))
            if nm is not None:
                mkt_rel_loc[(mid, ym)].append(l_cur - nm)

            # 12-month USD inflation
            p12 = ym_map.get(ym - 12)
            if p12 is not None:
                dy12 = u_cur - p12[0]
                if -2.5 <= dy12 <= 2.5:
                    mkt_usd_yoy[(mid, ym)].append(dy12)
                    cnt_usd_yoy[(c, ym)].append(dy12)

            # 3-month USD inflation & relative local 3m inflation
            p3 = ym_map.get(ym - 3)
            if p3 is not None:
                du3 = u_cur - p3[0]
                if -2.0 <= du3 <= 2.0:
                    mkt_usd_3m[(mid, ym)].append(du3)
                    cnt_usd_3m[(c, ym)].append(du3)
                nm3 = nat_loc3_med.get((c, ckey, ym))
                if nm3 is not None:
                    dl3r = (l_cur - p3[1]) - nm3
                    if -2.0 <= dl3r <= 2.0:
                        mkt_loc_3m_rel[(mid, ym)].append(dl3r)

            # Strictly causal expanding USD z-score (using history <= ym - 12)
            if len(hist_u) >= 6:
                mu = float(np.mean(hist_u))
                sd = max(float(np.std(hist_u)), 0.10)
                z = max(-4.0, min(4.0, (u_cur - mu) / sd))
                mkt_usd_z[(mid, ym)].append(z)
                cnt_usd_z[(c, ym)].append(z)

    # Pack into compact [M, T] and [C, T] arrays
    yms = np.arange(min_ym, max_ym + 1, dtype=np.int32)
    T = len(yms)
    ym_to_t = {int(ym): t for t, ym in enumerate(yms)}

    mids = sorted(all_markets.keys())
    mid_to_i = {m: i for i, m in enumerate(mids)}
    M = len(mids)
    mkt_countries = np.array([all_markets[m][0] for m in mids])
    mkt_lats = np.array([all_markets[m][1] for m in mids], dtype=np.float32)
    mkt_lons = np.array([all_markets[m][2] for m in mids], dtype=np.float32)

    def pack_mkt(d_map):
        arr = np.full((M, T), np.nan, dtype=np.float32)
        for (mid, ym), vals in d_map.items():
            t = ym_to_t.get(ym)
            if t is not None and vals:
                arr[mid_to_i[mid], t] = float(np.median(vals))
        return arr

    arr_rel_loc = pack_mkt(mkt_rel_loc)
    arr_usd_yoy = pack_mkt(mkt_usd_yoy)
    arr_usd_3m = pack_mkt(mkt_usd_3m)
    arr_loc_3m_rel = pack_mkt(mkt_loc_3m_rel)
    arr_usd_z = pack_mkt(mkt_usd_z)

    countries = sorted({v[0] for v in all_markets.values()})
    c_to_i = {c: i for i, c in enumerate(countries)}
    C = len(countries)

    def pack_cnt(d_map):
        arr = np.full((C, T), np.nan, dtype=np.float32)
        for (c, ym), vals in d_map.items():
            t = ym_to_t.get(ym)
            if t is not None and vals:
                arr[c_to_i[c], t] = float(np.median(vals))
        return arr

    c_usd_yoy = pack_cnt(cnt_usd_yoy)
    c_usd_3m = pack_cnt(cnt_usd_3m)
    c_usd_z = pack_cnt(cnt_usd_z)

    np.savez_compressed(
        OUT_NPZ,
        yms=yms,
        mkt_ids=np.array(mids),
        mkt_countries=mkt_countries,
        mkt_lats=mkt_lats,
        mkt_lons=mkt_lons,
        rel_local=arr_rel_loc,
        usd_yoy=arr_usd_yoy,
        usd_3m=arr_usd_3m,
        loc_3m_rel=arr_loc_3m_rel,
        usd_z=arr_usd_z,
        cnt_names=np.array(countries),
        cnt_usd_yoy=c_usd_yoy,
        cnt_usd_3m=c_usd_3m,
        cnt_usd_z=c_usd_z,
    )
    print(
        f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.2f} MB): "
        f"{M:,} markets, {C} countries, {T} months in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
