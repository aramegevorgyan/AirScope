# Completion and verification

Arame Gevorgyan · UFAR IMA Year 3 · academic year 2026–2027

## Starting state and improvements

The original system had valid chronological splits and four models but used fixed parameters, focused its EDA on Aram coverage, persisted only daily station summaries for the other two streets, and lacked a complete engineering test suite and academic report. It could issue a prediction after 23:00 from a newly fetched response without proving those inputs had arrived before the cutoff. The audit confirmed the original MAEs, preserved all original model/report pairs and found the local course EXAM cell. The complete configuration and baseline checksums are in historical/initial-state.json.

The revision recovered and froze original archive members, reconstructed historic hourly and daily values, expanded EDA to all three sensors, and added training-fold feature sensitivity, model-family selection, later temporal evaluation, local app checks, source documentation, worked mathematics, 48 defense questions and the printable report. Linear coefficients, forest impurity weights and validation permutation importance are available. APIs for results and chat use the selected station’s own files. Live inference verifies a pre-cutoff snapshot; older fixed-parameter results remain available.

## Original versus current selections

| street | original | original_mae | selected | valid_mae | historical_mae | historical_rmse | n | later_mae | later_n |
|---|---|---|---|---|---|---|---|---|---|
| Aram | Histogram gradient boosting | 3.32 | Linear regression | 21.10 | 3.76 | 5.91 | 28 | 47.93 | 3 |
| Rubinyants | Random forest | 3.28 | Random forest | 15.36 | 3.28 | 5.86 | 46 | 17.99 | 3 |
| Arshakunyats | Random forest | 15.44 | Persistence | 23.82 | 10.85 | 20.92 | 45 | 70.15 | 1 |

All entries labelled MAE or RMSE use µg/m³. The original and current test values use the same dates at a given station. The later dates were reserved before searching. Arshakunyats has one later outcome and undefined later R². One cannot infer a reliable future winner from seven station-date examples.

## Real Grid Search

| street | model | settings | CV MAE | SD |
|---|---|---|---|---|
| Aram | Histogram gradient boosting | {'l2_regularization': 1.0, 'learning_rate': 0.03, 'max_leaf_nodes': 7} | 20.09 | 10.67 |
| Aram | Random forest | {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2} | 13.99 | 10.32 |
| Arshakunyats | Histogram gradient boosting | {'l2_regularization': 0.0, 'learning_rate': 0.03, 'max_leaf_nodes': 7} | 17.92 | 15.87 |
| Arshakunyats | Random forest | {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2} | 15.53 | 13.71 |
| Rubinyants | Histogram gradient boosting | {'l2_regularization': 1.0, 'learning_rate': 0.03, 'max_leaf_nodes': 15} | 12.50 | 10.26 |
| Rubinyants | Random forest | {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2} | 11.16 | 8.62 |

Three independent station experiments, two grids, eight candidates and three expanding folds produced 144 candidate-fold fits plus six winner refits. Forests use 200 trees. Boosting uses 150 iterations and disables internal early stopping. Full settings, individual fold scores, variability and costs are exported in tables/grid_search.csv and tables/parameters.csv.

## Verified behavior

- Full nine-stage controller executed from fresh Jupyter kernels. All executed notebooks were checked for saved error outputs.
- Fresh raw-only offline replay reproduced validation, historical and later MAE at all three stations.
- Twelve automated tests passed. They exercise timestamp and duplicate handling, calendar gaps, coverage rules, cutoff isolation, fold boundaries, metrics, serialization, live/training parity, endpoints, assistant grounding and comparison follow-ups. See tables/test_run.txt.
- Independently recomputed MAE, MSE, RMSE and defined R² from per-date predictions for every train/validation/historical/later station–model combination. Checked SHA-256 for the original historical report/model pairs, raw archive ZIPs, and new versioned model bundles.
- Captured three local dashboard screenshots with Chromium. Real Ollama/Gemma 3n E2B answered the named two-street MAE request and its RMSE follow-up while Arshakunyats was the selected page.
- JavaScript passed `node --check static/app.js`; Compose passed `docker compose config -q`. Built `airscope:ufar-academic`. Gunicorn served all station routes in an isolated temporary container. Its fitted-model predictions matched the saved replays.
- The report was rendered with local Chromium, inspected for pagination, and checked against its numerical sources. The December 21, 2026 submission PDF has 49 US Letter pages. All 17 required sections appear in syllabus order. Checks matched 48 internal contents links to their printed page numbers, verified return navigation, and confirmed 23 tables and 31 figures in sequence. Recomputing MAE, MSE and RMSE from 901 station–date rows reproduced all 48 non-CV model/split scores and the three validation winners.

## Where to find everything

- [Academic report (PDF)](ACADEMIC_REPORT.pdf) · [Markdown](ACADEMIC_REPORT.md) · [HTML](ACADEMIC_REPORT.html)
- [Exact file inventory](file_inventory.csv) lists source edits and all generated deliverables, including individual figures and CSV tables.
- [Figure index](FIGURE_INDEX.md) describes 36 items with file links, origin and interpretation. The 31 analytical figure panels have both PNG and SVG versions; two system diagrams and three real website screenshots are also included.
- [Dataset statistics](DATASET_STATISTICS.md), [feature definitions](tables/feature_dictionary.csv), [SQL and raw data dictionary](tables/data_dictionary.csv), [EDA findings](EDA_FINDINGS.md).
- [Grid Search](GRID_SEARCH_RESULTS.md), [model comparison](MODEL_COMPARISON.md), [mathematical foundations](MATHEMATICAL_FOUNDATIONS.md), [oral defense](ORAL_DEFENSE_QA.md).
- [Seven-criterion evidence checklist](EXAM_REQUIREMENTS_CHECKLIST.md), [reproduction and EC2 instructions](REPRODUCIBILITY.md), [limitations](LIMITATIONS.md) and [references](REFERENCES.md).

## Reproduce locally

From the repository root, use the pinned Python environment. See REPRODUCIBILITY.md for first-time installation and live configuration.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 main.ipynb
python -m unittest discover -s tests -v
python docs/academic_report/build_report.py --pdf
docker compose config -q
docker build -t airscope:ufar-academic .
```

The academic experiment uses the archive. On 17 December 2026 the [EC2 MVP](https://51.21.135.235/) served the dashboard over HTTPS and reported successful archive checks for all three stations. Ollama was available. The OpenAQ v3 key was absent, so live API forecasts remain unverified. The numerical forecasts remain point estimates. Archived measurement timestamps alone cannot establish historical API arrival time.
