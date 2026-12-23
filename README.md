# FoodShock: Predicting Sudden Food Crises by District

FoodShock is an open benchmark and machine-learning pipeline that forecasts when a currently calm district will suddenly tip into a food crisis.

Food security agencies rate districts on a 1-to-5 scale called the IPC (Integrated Food Security Phase Classification). Phase 1 and Phase 2 mean a district is stable or stressed. Phase 3 or higher means at least 20% of the population is facing acute hunger. FoodShock predicts which Phase 1 or 2 districts will cross into Phase 3+ at their next assessment.

## Why this benchmark exists
Many forecasting models accidentally cheat by using data that was not actually published yet on the day a forecast would have been made. FoodShock enforces three real-world rules to prevent that:

- **Real publication dates:** Each forecast starts on `t_issue = max(From, Date of analysis)`, not the earlier period start date.
- **1-month delay on external feeds:** Conflict, rainfall, food price, and satellite data are lagged by 1 month (`<= t_issue - 1`) to reflect real reporting delays.
- **No overlap between training and testing:** To predict crises in year Y, the model only trains on past outcomes that already finished on or before December of year Y-1. Alert thresholds are also frozen using only past predictions whose outcomes were already known by year-end.
- **No peeking at the assessment schedule:** The model is never told how many months away the next assessment will be. Instead, we group test results afterward by how far ahead the next report actually landed (3-5, 6-8, or 9-14 months).

## Data (6 free public sources, 2011-2025)
1. **Food security ratings:** Subnational IPC reports (2020-2025, 3,708 districts across 50 countries) combined with historical FEWS NET assessments (2011-2023, 147,410 calm-to-next transitions, 16,010 locations).
2. **Geography and neighbors:** Official GPS coordinates for 3,248 IPC districts, linking each district to nearby districts within 500 km (including across national borders).
3. **Conflict (UCDP GED v26.1):** 302,565 lethal conflict events (2010-2025).
4. **Rainfall and drought (CHIRPS v2.0):** Monthly 5 km rainfall maps and drought scores compared against a 2011-2019 baseline (99.9% coverage).
5. **Food prices (WFP Global):** Staple food prices from 4,768 markets in 95 countries (2010-2025). Because country-wide hyperinflation can swamp raw prices, we measure local prices relative to the national median, 3- and 12-month USD price changes, and historical USD price spikes.
6. **Crop health (NOAA STAR):** Monthly 16 km satellite vegetation and heat-stress scores (VCI, TCI, VHI, 2019-2025, 99.2% coverage).

## Models and evaluation
- **4 model families:** Three gradient-boosted decision tree models (XGBoost, LightGBM, CatBoost) plus a 37-token Spatio-Temporal Map Transformer that reads 12 months of local history and 24 neighboring districts at once.
- **Honest uncertainty estimates:** Neighboring districts in the same country often hit crisis at the same time, so standard confidence intervals are too narrow. We resample whole `(country, quarter)` blocks 2,000 times (a cluster bootstrap) to get realistic 95% confidence intervals.
- **Practical alert budgets:** Alongside standard ranking scores, we measure `R@Top10%` and `R@Top20%`: if aid agencies only have budget to inspect the top 10% or 20% highest-risk districts, what share of real crises do they catch?

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to reproduce

1. **Download public datasets** (all free, no API keys required):
   ```bash
   python scripts/fetch_data.py          # IPC global area long CSV (HDX)
   python scripts/fetch_ipc_centroids.py # Official IPC GPS centroids (HDX GeoJSONs)
   python scripts/fetch_chirps.py        # CHIRPS v2.0 monthly 5 km rainfall (2011-2025)
   python scripts/fetch_fewsnet.py       # FEWS NET 2011-2023 Current Situation + centroids (FDW)
   python scripts/fetch_wfp_global.py    # Global WFP food prices (2010-2025, HDX)
   python scripts/fetch_vhi.py           # NOAA STAR 16 km VCI/TCI/VHI (2019-2025)
   ```
   *(Place the UCDP GED v26.1 CSV at `data/ucdp_ged.csv` and filter 2010-2025 to `data/ucdp_2010_2025.csv`.)*

2. **Run Benchmark v2** (year-by-year backtests for 2023-2025, data-source ablations, lead-time splits, and cluster confidence intervals):
   ```bash
   python scripts/benchmark_v2_clean.py
   ```

3. **Build the space-time dataset and train the 37-token `ST-MapTransformer`:**
   ```bash
   python scripts/build_v2_st_dataset.py
   python scripts/train_st_transformer.py \
     --data data/v2_space_k24.npz \
     --time data/v2_time12.npz \
     --out data/v2_st_transformer_preds.npz \
     --epochs 1 --lr 1.0e-3 --ema-decay 0.985 --batch-size 512 --seeds 0,1,2,3,4
   ```

4. **Run the final combined evaluation** (`ST-MapTransformer`, `GBDT Trio`, and cluster CIs):
   ```bash
   python scripts/eval_v2_final.py
   ```

## Results
See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for the full Benchmark v2 results, data-source ablations, lead-time breakdowns, 95% confidence intervals, competitive baselines (including a four-neighbor spatial random forest and TabPFN v2), and the human IPC analyst comparison.
