"""Fetches public subnational IPC food-insecurity CSV + East Africa WFP food price CSVs from HDX (no auth needed)."""

import json
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "foodshock/1.0"}


def get_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"reusing {dest.name} ({dest.stat().st_size:,} bytes)", flush=True)
        return
    print(f"downloading {dest.name} from {url}...", flush=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        f.write(resp.read())
    print(f"  saved {dest.name} ({dest.stat().st_size:,} bytes)", flush=True)


def main():
    # 1. Global IPC Acute Food Insecurity dataset on HDX
    q = urllib.parse.urlencode({"q": "global acute food insecurity country data", "rows": 5})
    res = get_json(f"https://data.humdata.org/api/3/action/package_search?{q}")
    pkg = None
    for p in res["result"]["results"]:
        if "ipc" in p["name"].lower() or "acute-food-insecurity" in p["name"].lower():
            pkg = p
            break
    assert pkg is not None, "Could not find global IPC package on HDX"
    print(f"Found IPC package: {pkg['name']} ({len(pkg['resources'])} resources)", flush=True)
    for r in pkg["resources"]:
        name = r.get("name", "")
        url = r.get("url", "")
        if name.endswith(".csv") and ("area_long" in name or "level1_long" in name):
            download(url, DATA_DIR / name)

    # 2. WFP Food Prices for East Africa (ETH, SOM, KEN, SSD)
    for iso3 in ("eth", "som", "ken", "ssd"):
        q = urllib.parse.urlencode({"q": f"wfp food prices {iso3}", "rows": 5})
        r_pkg = get_json(f"https://data.humdata.org/api/3/action/package_search?{q}")
        found = False
        for p in r_pkg["result"]["results"]:
            if "wfp-food-prices" in p["name"].lower():
                for r in p["resources"]:
                    rn = r.get("name", "")
                    if rn.lower() == f"wfp_food_prices_{iso3}.csv":
                        download(r["url"], DATA_DIR / rn.lower())
                        found = True
                        break
            if found:
                break
        if not found:
            print(f"warning: did not find wfp_food_prices_{iso3}.csv", flush=True)


if __name__ == "__main__":
    main()
