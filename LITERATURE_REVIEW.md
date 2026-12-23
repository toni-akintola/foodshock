# What is new in cross-border food-crisis forecasting?

Research assessment · 23 December 2026 · foodshock (pre-v2 scoping review)

## Decision

The strongest potential paper asks **whether observations from across national borders help predict new food crises in places currently below Phase 3, and whether training on FEWS NET improves that prediction on IPC data**. Both questions can be tested with this repository. Neither has been answered by its current leaderboard. The most defensible existing contribution is an implementation that brings these questions together. Priority for the task, the input families, spatial forecasting, or the use of transformers is unlikely.

## How the search was conducted

This is a targeted scoping review of public research available by the review date. Web search and arXiv full-text search covered journal articles, preprints, working papers and institutional evaluations. Search terms combined IPC, IPC/CH, FEWS NET and acute food insecurity with onset, escalation, transition, outbreak, crisis prediction, expert outlook, XGBoost, spatial lags, neighboring districts, graph neural network, attention, transformer, satellite and transfer learning. I also searched World Bank and arXiv domains and followed relevant leads from reviews and recent papers.

I prioritized forecasts of subnational acute food insecurity with explicit lead times. Household consumption, crop yield, price prediction, nowcasting and generic neural architectures inform particular components only. Evidence ranges from full methods to abstracts and indexed excerpts. The review does not include a deduplicated bibliographic database export, exhaustive non-English coverage, private operational systems or independent replication of the cited studies. An unsuccessful search for an exact match cannot establish priority or patent novelty.

## Closest precedents

| Work | Relevant evidence | Consequence for this project |
|---|---|---|
| [Andrée et al., Predicting Food Crises, World Bank (2020), pp. 4–9](https://documents1.worldbank.org/curated/en/304451600783424495/pdf/Predicting-Food-Crises.pdf) | District forecasts across 21 countries, random forests, four-neighbor spatial means, up to twelve temporal lags and historical outlook comparisons. | Direct precedent for regional context and expert benchmarking. The local single-area XGBoost omits the spatial baseline and uses a different algorithm. Rename it and add an adapted four-neighbor random forest. |
| [Predicting food crises using news streams (2023)](https://pubmed.ncbi.nlm.nih.gov/36867695/) | Adds text-derived signals to district predictions across 21 countries at horizons up to a year. | Multicountry outbreak prediction and incremental value of external indicators are established. Its controlled comparison is a useful template. |
| [Busker et al., Earth’s Future (2024), §3.2](https://doi.org/10.1029/2023EF004211) | Evaluates movement from FEWS IPC below 3 to at least 3 in the Horn of Africa. Uses XGBoost and more than 20 datasets and examines FEWS NET outlooks. | Closest direct target precedent. Evaluating onsets from a phase forecast differs from fitting a classifier exclusively on initially calm cases. Reproduce both formulations on the same rows. |
| [Harmonized Food Insecurity Dataset (2025)](https://arxiv.org/abs/2501.06076) | Brings IPC/CH, FEWS NET and other food-insecurity measures into a monthly subnational resource. | Harmonization is established. Test the predictive consequences of using one label source to supplement another. |
| [Machefer et al., JRC-led preprint (25 November 2026), Results and Methods](https://arxiv.org/html/2611.34629v1) | Uses an 80-country data resource, both classification systems, 3/6/9-month leads, tree models and TabPFN. Explicitly investigates escalation into Phase 3+, then concentrates on occurrence because escalation is difficult. | Closest broad competitor. A serious paper should explain when escalation can be forecast. Their occurrence scores cannot be ranked against this repository’s conditional onset scores. Their escalation definition also needs denominator alignment. |
| [CERES, preprint (2026)](https://arxiv.org/abs/2603.09425) | Describes 90-day country risks from six streams including rainfall, vegetation, prices, conflict and IPC. Historical checks cover four selected events. | Six-stream fusion has precedent. Its prospective archiving protocol is relevant. Its historical checks do not establish comparative district-level skill. |

## What related fields already establish

- **Input selection.** The [2025 review of machine learning for acute food insecurity](https://www.sciencedirect.com/science/article/pii/S2211912425000343) documents widespread use of agroclimatic, conflict, economic and historical indicators. The precise combination of UCDP, CHIRPS, WFP and NOAA products may be useful for replication. Counting modalities is a weak contribution.
- **Learned representations.** [Spatiotemporal satellite pretraining](https://www.cambridge.org/core/journals/environmental-data-science/article/spatiotemporal-selfsupervised-pretraining-on-satellite-imagery-improves-food-insecurity-prediction/47FDCFF96FF9A99D31548C1539D506A5) learns spatial and temporal features from Landsat. [HungerGist](https://arxiv.org/abs/2311.10953) learns from news. This repository instead uses structured histories and nearby assessments. A claim about a new satellite representation would be misleading.
- **Attention.** [T-Graphormer](https://arxiv.org/abs/2501.13274) and [spatially informed transformers](https://arxiv.org/abs/2512.17696) establish adjacent methods for space-time attention and distance-dependent biases. Neither is a direct IPC benchmark. The specific design here is a candidate domain adaptation.
- **Outcome alignment.** [On the forecastability of food insecurity](https://www.nature.com/articles/s41598-023-29700-y) forecasts insufficient food consumption. [The IPC accuracy study](https://www.ipcinfo.org/fileadmin/user_upload/ipcinfo/docs/IPC_Accuracy_Study.pdf) and [the FEWS NET–IPC interchangeability analysis](https://www.anticipation-hub.org/news/food-insecurity-data-for-anticipatory-action-can-fews-net-and-the-ipc-be-used-interchangeably) are more relevant to assessing human comparisons and source differences. Keep population shares, area classifications and probabilities of transitions distinct.

## What the code contributes

*(Note: This section reflects the initial v1 prototype scripts and counts before the Benchmark v2 `Date of analysis` cutoff (`n=3,863`). Those builders now live in [benchmark_v2_clean.py](scripts/benchmark_v2_clean.py) and [build_v2_st_dataset.py](scripts/build_v2_st_dataset.py).)*

The target builder reconstructs area phases from population shares. It selects consecutive assessments 1–14 months apart, conditional on a starting phase below 3. The estimand is the chance that the next recorded assessment meets a derived threshold. The onset date between assessments is unknown. This design excludes persistent crises, making it operationally interesting and sensitive to the timing of assessments.

The neighborhood builder retains the most recent observation for each nearby area within a four-month window and selects up to 24 within 500 km. [The transformer](scripts/train_st_transformer.py#L126) jointly attends to one target, twelve target-history tokens and those neighbors. Attention depends on distance, relative month, shared country and token types. This allows measurements from different dates and jurisdictions to enter one forecast. I found no exact duplicate of this configuration in the reviewed work. Token counts alone say little about scientific value.

The v1 benchmark showed matched-origin AP of 0.364 for the space-time transformer and 0.392 for boosted trees. At one month the saved full mixture scored 0.42128 versus 0.42065 for the tree stack. The mixture changes several components together, including an additional XGBoost model, so its difference cannot identify the neural contribution. The point estimates also leave room for calibration gains. (See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for updated Benchmark v2 results.)

### Is there enough cross-border information to study?

I counted valid slots in the saved matched-origin arrays. Of 5,018 test rows, 4,151 have any neighbor. **1,796 (35.8%) have a foreign neighbor, including 194 of 617 positive outcomes.** Another 2,355 have domestic neighbors only and 867 have none. These are transition counts. Country codes and centroids were taken as stored. Coverage demonstrates feasibility, not benefit or causality.

```python
import numpy as np
d = np.load("data/map_dataset_matched_k24.npz")
test = d["is_test"]
cid = d["node_cid"][test]
valid = d["node_mask"][test]
foreign = (valid & (cid != cid[:, :1])).any(axis=1)
print(test.sum(), valid[:, 1:].any(axis=1).sum(),
      foreign.sum(), d["y_bin"][test][foreign].sum())
```

## Experiments that could change the novelty verdict

1. **Reconstruct availability first.** Use issue dates and release vintages for every input and training outcome. When unavailable, test conservative delays and document residual uncertainty. The prior audit found 2,422 origin analyses dated later than the assumed origin. Freeze date-specific training folds, remove realized assessment gaps unless known at issue, and report actual lead distributions. Keep next-assessment prediction separate from fixed-window forecasts. Treat unobserved outcomes as missing.
2. **Isolate information across borders.** Train domestic-only and unrestricted models with equal neighbor budgets. Compare against simple spatial means, a tree with the same summaries, and attention without country or distance terms. Add a placebo that permutes foreign measurements within comparable dates and distances. Evaluate paired predictions on all rows and the predetermined foreign-neighbor subset. Preserve rows with no coverage. An improvement only over a single-area model would support spatial context generally.
3. **Measure transfer.** Compare IPC-only, FEWS-only where compatible, pooled, and FEWS-pretrained then IPC-fine-tuned models on identical IPC outcomes. Match training volume where possible. Check whether overlapping assessments duplicate information. Report negative transfer by country, source coverage and lead. The benchmark contains roughly 25 FEWS training rows for every IPC row.
4. **Match established baselines.** Fit a seasonal country risk model, a prior-share model, spatial random forest, phase-prediction XGBoost and direct conditional-onset XGBoost. Hold available information fixed. Compare experts only on forecasts actually issued by the same date for the same target window. For probability scores, calibrate projected shares on past data or use categorical metrics.
5. **Predefine the decision.** Use paired differences in average precision and recall at a fixed alert budget, plus calibration and Brier score. Report prevalence, macro-country results, uncertainty by country and assessment round, and leave-country-out sensitivity. Freeze choices before opening a fresh period. A null cross-border effect with narrow uncertainty would still inform operational model selection.

## Suggested manuscript framing

**Do cross-border observations improve forecasts of new food crises? A multi-country evaluation using FEWS NET and IPC assessments**

The study would estimate how much predictive information comes from neighboring areas and from additional training labels collected under a different assessment system. The current evidence supports describing the implementation and retrospective results. Claims of superior human performance, first-ever onset forecasting, causal spillovers, or state-of-the-art accuracy require evidence beyond the current benchmark.
