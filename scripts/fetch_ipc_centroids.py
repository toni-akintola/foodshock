"""Downloads official per-country IPC GeoJSON files from HDX and extracts exact (lat, lon) centroids per IPC Area."""

import concurrent.futures
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
GEO_DIR = DATA_DIR / "geojson"
GEO_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "foodshock/1.0"}


def geom_centroid(geom):
    """Computes simple mean (lat, lon) of exterior ring coordinates in a GeoJSON Polygon/MultiPolygon."""
    if not geom:
        return None
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        return None
    pts = []
    if gtype == "Point":
        pts.append(coords)
    elif gtype == "Polygon":
        pts.extend(coords[0])
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly and poly[0]:
                pts.extend(poly[0])
    if not pts:
        return None
    lon = sum(p[0] for p in pts) / len(pts)
    lat = sum(p[1] for p in pts) / len(pts)
    return lat, lon


def main():
    q = urllib.parse.urlencode({"q": "acute-food-insecurity-country-data", "rows": 100})
    url = f"https://data.humdata.org/api/3/action/package_search?{q}"
    pkgs = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30).read())["result"]["results"]

    tasks = []
    for p in pkgs:
        for r in p.get("resources", []):
            name = r.get("name", "")
            if name.startswith("ipc_") and name.endswith(".geojson"):
                iso3 = name[4:-8].upper()
                tasks.append((iso3, name, r["url"]))
    print(f"Found {len(tasks)} official IPC country GeoJSON files on HDX", flush=True)

    def fetch_one(item):
        iso3, name, dl_url = item
        dest = GEO_DIR / name
        if not (dest.exists() and dest.stat().st_size > 100):
            raw = urllib.request.urlopen(urllib.request.Request(dl_url, headers=HEADERS), timeout=60).read()
            dest.write_bytes(raw)
        gj = json.loads(dest.read_text(encoding="utf-8", errors="ignore"))
        out = []
        for feat in gj.get("features", []):
            props = feat.get("properties") or {}
            title = (props.get("title") or props.get("name") or props.get("area") or "").strip()
            c = geom_centroid(feat.get("geometry"))
            if title and c:
                out.append((iso3, title, round(c[0], 5), round(c[1], 5)))
        return iso3, out

    all_rows = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(fetch_one, t) for t in tasks]):
            try:
                iso3, rows = fut.result()
                for c, title, lat, lon in rows:
                    all_rows[(c, title)] = (lat, lon)
            except Exception as e:
                print(f"  warning: {e}", flush=True)

    out_csv = DATA_DIR / "ipc_centroids.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["country", "area", "lat", "lon"])
        for (c, title), (lat, lon) in sorted(all_rows.items()):
            w.writerow([c, title, lat, lon])
    print(f"Saved {len(all_rows):,} unique IPC area centroids -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
