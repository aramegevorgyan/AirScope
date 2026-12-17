<a name="page-1"></a>

# AirScope

**Explainable next-day PM₂.₅ forecasting in Yerevan**

**Individual machine learning project** · French University in Armenia (UFAR)

Faculty of IMA · Year 3 · Academic year 2026–2027

**Student** Arame Gevorgyan · 202405007 · **Supervisor** Varazdat Avetisyan

[Open the MVP](https://51.21.135.235/) · [Google Colab](https://colab.research.google.com/drive/1WpW6nMddNU3F8nd_4choV0iU65GH6FY_) · [Colab ZIP](https://github.com/aramegevorgyan/AirScope/raw/refs/heads/app/colab/AirScope_project.zip) · [Source code](https://github.com/aramegevorgyan/AirScope/tree/app)

### Abstract

AirScope forecasts the next day’s average PM₂.₅ concentration at three Clarity monitoring stations in Yerevan. At 23:00 local time the task is to issue one point forecast per eligible station. The prediction target requires at least 18 measured hours. The research question is whether earlier pollution measurements and deterministic calendar features improve on repeating the current-day mean. The selected forecasting method produces the estimate. Gemma explains the results using saved evidence.

We compared four methods using three expanding training folds and a separate chronological validation period. Validation MAE selected linear regression at Aram, random forest at Rubinyants and persistence at Arshakunyats. Their mean absolute errors on the original test dates were 3.76, 3.28 and 10.85 µg/m³, respectively. Only the Rubinyants forest improved on persistence in the historical test. The later evaluation had just seven eligible station-date observations, too few to establish a reliable ranking.

### Reproduce the study

Download the Colab ZIP above, open Google Colab, choose **Runtime → Run all** and upload the compressed file when prompted. Enable **retrain** to repeat the study. The default run displays the saved results.

<!-- page -->

<a name="page-2"></a>

# Contents

- [1. Introduction · p. 3](#page-3)
- [2. Problem statement and 3. Objectives · p. 4](#page-4)
- [4. Data sources · p. 5](#page-5)
- [5. Dataset description · p. 6](#page-6)
- [6. Data preprocessing · p. 7](#page-7)
- [6.1 Feature construction · p. 8](#page-8)
- [6.2 Training-fold feature sensitivity · p. 9](#page-9)
- [7. Exploratory data analysis · p. 10](#page-10)
- [7.1 Aram · concentration and coverage · p. 11](#page-11)
- [7.2 Aram · temporal structure · p. 12](#page-12)
- [7.1 Rubinyants · concentration and coverage · p. 13](#page-13)
- [7.2 Rubinyants · temporal structure · p. 14](#page-14)
- [7.1 Arshakunyats · concentration and coverage · p. 15](#page-15)
- [7.2 Arshakunyats · temporal structure · p. 16](#page-16)
- [8. Machine-learning methodology · p. 17](#page-17)
- [8.1 Model families · p. 18](#page-18)
- [8.2 Boosting and generalization · p. 19](#page-19)
- [9. Model development · p. 20](#page-20)
- [9.1 Hyperparameter search · p. 21](#page-21)
- [9.2 Validation chronology · p. 22](#page-22)
- [9.3 Aram · Grid Search results · p. 23](#page-23)
- [9.3 Rubinyants · Grid Search results · p. 24](#page-24)
- [9.3 Arshakunyats · Grid Search results · p. 25](#page-25)
- [10. Model evaluation · p. 26](#page-26)
- [10.1 Aram · dated residuals · p. 27](#page-27)
- [10.1 Rubinyants · dated residuals · p. 28](#page-28)
- [10.1 Arshakunyats · dated residuals · p. 29](#page-29)
- [11. Model comparison · p. 30](#page-30)
- [11.1 Paired evidence for the baseline · p. 31](#page-31)
- [12. Best model selection · p. 32](#page-32)
- [12.1 Reserved later evaluation · p. 33](#page-33)
- [13. Aram · interpretation · p. 34](#page-34)
- [13. Rubinyants · interpretation · p. 35](#page-35)
- [13. Arshakunyats · interpretation · p. 36](#page-36)
- [13.1 System architecture and assistant · p. 37](#page-37)
- [14. Conclusions · p. 38](#page-38)
- [15. Limitations · p. 39](#page-39)
- [16. Future work · p. 40](#page-40)
- [17. References · p. 41](#page-41)
- [Appendix A · Reproducibility · p. 42](#page-42)
- [Appendix B · Evidence directory · p. 43](#page-43)

<!-- page -->

<a name="page-3"></a>

# 1. Introduction

AirScope forecasts the next day’s average PM₂.₅ concentration at three Clarity monitoring stations in Yerevan. At 23:00 local time the task is to issue one point forecast per eligible station. The prediction target requires at least 18 measured hours. The research question is whether earlier pollution measurements and deterministic calendar features improve on repeating the current-day mean. The selected forecasting method produces the estimate. Gemma explains the results using saved evidence.

A street-level average is useful because it can be paired with a named instrument and a subsequent outcome. A model can therefore be challenged with a concrete question: how far was its estimate from the measured mean on each eligible date? A citywide label would pool different instruments and could hide local failures.

The forecasting study, the dashboard and the explanatory assistant have different roles. The study determines which method to use. The dashboard serves its saved evidence. Gemma helps a user interpret a result or a comparison. Measurement, prediction and explanation remain traceable to different sources.

![The daily target is constructed before chronological evaluation; actual availability at issue time is a separate operational constraint.](figures/pipeline.png)

The daily target is constructed before chronological evaluation; actual availability at issue time is a separate operational constraint.

<!-- page -->

<a name="page-4"></a>

# 2. Problem statement and 3. Objectives

Let t denote the local issue date. The task is to estimate the observed daily mean on date t+1, in µg/m³, for the same station. Forecast eligibility depends on coverage at issue time; evaluation eligibility also requires a later measured outcome. No region-wide exposure or individual health outcome is modeled.

**Objectives.** Establish source identity and coverage, construct issue-time features, compare four methods against persistence, select and explain a station-specific winner, and reproduce the experiment from local files. The website must distinguish live and historical states.

**Success criteria.** Every training label must finish before the next validation forecast cutoff. Each method in a station comparison must use the same dates. An improvement must be quantified against a named baseline on a named split. A missing target cannot become a synthetic observation.

![The fitted forecasting estimator is independent of the local explanation service.](figures/architecture.png)

The fitted forecasting estimator is independent of the local explanation service.

<!-- page -->

<a name="page-5"></a>

# 4. Data sources

Clarity supplied PM₂.₅ records distributed by OpenAQ. The original archive was the source for the fixed historical comparison. The new raw ZIP mirrors preserve daily CSV.gz members and their source names independently of derived databases. All analyses identify both location and sensor; a street label alone is insufficient provenance.

| street | location_id | sensor_id | first_hour | last_hour |
|---|---|---|---|---|
| Aram | 2960639 | 10141051 | 2024-07-31 00:00:00+04:00 | 2026-11-28 22:00:00+04:00 |
| Rubinyants | 2960665 | 10141046 | 2024-07-31 00:00:00+04:00 | 2026-11-28 23:00:00+04:00 |
| Arshakunyats | 2960645 | 10141068 | 2024-07-31 00:00:00+04:00 | 2026-11-28 23:00:00+04:00 |

The displayed first and last hours describe the historical extraction window. Later source files were kept under a separate evaluation protocol. Authenticated v3 can supply precomputed hourly values. Those values and archive source records involve different aggregation stages. The two paths have separate modes and are not silently pooled.

The public archive supplies measurement periods. A recorded interval end is evidence about when pollution was measured. Actual arrival time in the API is unavailable for retrospective records. The live path therefore uses a timestamped snapshot received before issue.

<!-- page -->

<a name="page-6"></a>

# 5. Dataset description

The raw unit of observation is one source record for a pollutant stream. A model example is an issue-date/target-date pair. Multiple source readings can form a single hourly mean, multiple hours can form one daily outcome, and a qualifying daily target can still be ineligible if the previous day lacks the partial-day input.

| street | matched_rows | valid_hours | complete_days | incomplete_days | zero_days |
|---|---|---|---|---|---|
| Aram | 45557 | 14453 | 443 | 408 | 2 |
| Rubinyants | 45373 | 14419 | 451 | 398 | 4 |
| Arshakunyats | 45119 | 14418 | 452 | 398 | 3 |

**Observed source examples.** These are actual archive rows. Offset-bearing timestamps are converted to the same local calendar before aggregation.

| street | timestamp | units | value |
|---|---|---|---|
| Aram | 2024-07-31T00:55:02+04:00 | µg/m³ | 7.42 |
| Rubinyants | 2024-07-31T01:02:02+04:00 | µg/m³ | 6.16 |
| Arshakunyats | 2024-07-31T01:01:35+04:00 | µg/m³ | 7.74 |

Temporal fields identify the hour, issue day and target day. Categorical fields identify sensor, station and split. Numerical fields describe concentrations, coverage and encoded calendar phase. All SQL columns, declared types and table dimensions appear in the machine-readable data dictionary.

<!-- page -->

<a name="page-7"></a>

# 6. Data preprocessing

Read a source timestamp as offset-aware and reject invalid timestamps. Group strictly within the instrument and unit. Parse finite concentrations, reject negative values and collapse identical timestamp/value records. If valid values disagree at one timestamp, exclude that timestamp. A conflict provides no defensible value to retain. Equal-valued readings at different times remain distinct.

| street | invalid_timestamps | wrong_units | negative | nonfinite | exact_duplicates | conflict_rows | retained_records |
|---|---|---|---|---|---|---|---|
| Aram | 0 | 0 | 0 | 0 | 0 | 0 | 45557 |
| Rubinyants | 0 | 0 | 0 | 0 | 0 | 0 | 45373 |
| Arshakunyats | 0 | 0 | 0 | 0 | 0 | 0 | 45119 |

The historical extraction has no detected violations in these fields among matched sensor records. Its principal defect is incomplete coverage. A threshold flags unusual levels for inspection, with valid high values retained. Hourly coverage is aggregated before daily averages so densely sampled hours have equal weight. An interval ending exactly at midnight belongs to the previous day.

Filling a target would turn an assumption into the grading reference. Retain missing targets and exclude them from scoring. Median imputation of optional model inputs occurs inside the training pipeline; missingness indicators retain evidence of gaps. Histogram boosting handles missing inputs internally.

<!-- page -->

<a name="page-8"></a>

# 6.1 Feature construction

| name | definition | availability |
|---|---|---|
| persistence_ug_m3 | Mean of eligible issue-day hours | Intervals ended by 22:00; ≥17 hours |
| hours_through_22 | Count of observed eligible hours | At snapshot |
| pm25_lag_1d | Daily mean on t−1 | Prior midnight |
| pm25_lag_2d | Daily mean on t−2 | Prior midnight |
| pm25_lag_7d | Daily mean on t−7 | Prior midnight |
| pm25_past_7d_mean | Mean of available daily means on t−7 through t−1 | Prior midnight; ≥3 valid days |
| valid_days_past_7d | Number of qualifying dates among t−7,…,t−1 | Prior midnight |
| target_season_sin | sin(2π(j−1)/N), target ordinal j, year length N | Known at issue |
| target_season_cos | cos(2π(j−1)/N) | Known at issue |
| target_is_weekend | 1 if target weekday is Saturday/Sunday, else 0 | Known at issue |

The full dictionary adds source, purpose and limitations. Calendar terms require no external forecast. Fitting separate stations eliminates the need to encode station labels. No distance-based algorithm or coefficient penalty is used, so standardization is unnecessary here. Linear coefficients must be read in their original units.

Seven-day extrema, dispersion and change can encode episode dynamics but are sensitive to sparse windows and correlated with the weekly mean. The confirmatory comparison retains the ten prespecified predictors. A separately labeled training-fold sensitivity comparison addresses extra rolling features without changing the frozen selection rule.

<!-- page -->

<a name="page-9"></a>

# 6.2 Training-fold feature sensitivity

The experiment held OLS, date assignments, imputation policy and outcome constant. The extended version adds the standard deviation, minimum and maximum of qualified daily means in the preceding seven calendar days (at least three measured days), and the change from two days ago to yesterday. These quantities can be computed before issue time.

| street | extra rolling and trend | original | extended minus original |
|---|---|---|---|
| Aram | 18.37 | 16.68 | 1.69 |
| Arshakunyats | 25.33 | 27.14 | -1.80 |
| Rubinyants | 14.67 | 14.70 | -0.03 |

The comparison reports mean MAE over the same three purged training folds. A negative difference favours the extended design. These overlapping summaries can amplify noise or collinearity in short windows. This exploratory check motivates a prospectively locked feature study; the ten-input operational protocol remains fixed.

<!-- page -->

<a name="page-10"></a>

# 7. Exploratory data analysis

| street | n | mean | median | std | q1 | q3 | skew | tukey_flags |
|---|---|---|---|---|---|---|---|---|
| Aram | 443 | 34.73 | 20.50 | 33.24 | 14.48 | 43.57 | 2.44 | 37 |
| Rubinyants | 451 | 29.56 | 16.95 | 27.72 | 13.06 | 37.06 | 2.49 | 37 |
| Arshakunyats | 452 | 37.54 | 20.35 | 38.35 | 14.37 | 49.47 | 2.41 | 37 |

![All three have qualifying observations on 372 common dates. Shared-date medians (µg/m³): Aram 21.19, Rubinyants 17.57, Arshakunyats 21.65. A difference in concentrations does not measure forecast error.](figures/shared_dates.png)

All three have qualifying observations on 372 common dates. Shared-date medians (µg/m³): Aram 21.19, Rubinyants 17.57, Arshakunyats 21.65. A difference in concentrations does not measure forecast error.

A joint-date comparison controls the calendar support; the marginal descriptive table uses each street’s own qualifying days. Both summaries are informative but answer different questions. A station’s pollution variability is distinct from its model accuracy.

<!-- page -->

<a name="page-11"></a>

# 7.1 Aram · concentration and coverage

![The median is 20.50 µg/m³ and the mean is 34.73. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Aram_distribution.png)

The median is 20.50 µg/m³ and the mean is 34.73. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

![443 of 853 calendar days qualify. The largest daily mean was 227.95 µg/m³ on 2026-02-01. The blank intervals restrict both training and evaluation.](figures/Aram_coverage.png)

443 of 853 calendar days qualify. The largest daily mean was 227.95 µg/m³ on 2026-02-01. The blank intervals restrict both training and evaluation.

The sample variance is 1104.57 (µg/m³)², the interquartile range is 29.08 µg/m³ and the full observed range is 6.87–227.95 µg/m³. These statistics concern qualifying daily means.

<!-- page -->

<a name="page-12"></a>

# 7.2 Aram · temporal structure

![The largest hourly average occurs at 21:00 local time. The monthly means range from 13.06 to 78.49 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.](figures/Aram_calendar.png)

The largest hourly average occurs at 21:00 local time. The monthly means range from 13.06 to 78.49 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.

![At a one-day calendar displacement the measured series has autocorrelation 0.88. The cutoff mean and target have r=0.85. This motivates testing persistence alongside the learned models.](figures/Aram_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.88. The cutoff mean and target have r=0.85. This motivates testing persistence alongside the learned models.

The weekday profile groups measured daily means; the hour profile groups measured hourly bins. A change in which dates had coverage can change both. Spearman correlations in the companion table measure monotone rather than strictly linear association.

<!-- page -->

<a name="page-13"></a>

# 7.1 Rubinyants · concentration and coverage

![The median is 16.95 µg/m³ and the mean is 29.56. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Rubinyants_distribution.png)

The median is 16.95 µg/m³ and the mean is 29.56. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

![451 of 853 calendar days qualify. The largest daily mean was 202.79 µg/m³ on 2026-01-31. The blank intervals restrict both training and evaluation.](figures/Rubinyants_coverage.png)

451 of 853 calendar days qualify. The largest daily mean was 202.79 µg/m³ on 2026-01-31. The blank intervals restrict both training and evaluation.

The sample variance is 768.34 (µg/m³)², the interquartile range is 24.00 µg/m³ and the full observed range is 5.11–202.79 µg/m³. These statistics concern qualifying daily means.

<!-- page -->

<a name="page-14"></a>

# 7.2 Rubinyants · temporal structure

![The largest hourly average occurs at 19:00 local time. The monthly means range from 11.05 to 60.57 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.](figures/Rubinyants_calendar.png)

The largest hourly average occurs at 19:00 local time. The monthly means range from 11.05 to 60.57 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.

![At a one-day calendar displacement the measured series has autocorrelation 0.87. The cutoff mean and target have r=0.86. This motivates testing persistence alongside the learned models.](figures/Rubinyants_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.87. The cutoff mean and target have r=0.86. This motivates testing persistence alongside the learned models.

The weekday profile groups measured daily means; the hour profile groups measured hourly bins. A change in which dates had coverage can change both. Spearman correlations in the companion table measure monotone rather than strictly linear association.

<!-- page -->

<a name="page-15"></a>

# 7.1 Arshakunyats · concentration and coverage

![The median is 20.35 µg/m³ and the mean is 37.54. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Arshakunyats_distribution.png)

The median is 20.35 µg/m³ and the mean is 37.54. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

![452 of 853 calendar days qualify. The largest daily mean was 281.76 µg/m³ on 2026-02-02. The blank intervals restrict both training and evaluation.](figures/Arshakunyats_coverage.png)

452 of 853 calendar days qualify. The largest daily mean was 281.76 µg/m³ on 2026-02-02. The blank intervals restrict both training and evaluation.

The sample variance is 1471.07 (µg/m³)², the interquartile range is 35.11 µg/m³ and the full observed range is 6.08–281.76 µg/m³. These statistics concern qualifying daily means.

<!-- page -->

<a name="page-16"></a>

# 7.2 Arshakunyats · temporal structure

![The largest hourly average occurs at 21:00 local time. The monthly means range from 11.85 to 83.06 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.](figures/Arshakunyats_calendar.png)

The largest hourly average occurs at 21:00 local time. The monthly means range from 11.85 to 83.06 µg/m³. Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.

![At a one-day calendar displacement the measured series has autocorrelation 0.90. The cutoff mean and target have r=0.89. This motivates testing persistence alongside the learned models.](figures/Arshakunyats_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.90. The cutoff mean and target have r=0.89. This motivates testing persistence alongside the learned models.

The weekday profile groups measured daily means; the hour profile groups measured hourly bins. A change in which dates had coverage can change both. Spearman correlations in the companion table measure monotone rather than strictly linear association.

<!-- page -->

<a name="page-17"></a>

# 8. Machine-learning methodology

## Supervision, regression and time series

A supervised example pairs inputs with a known outcome, $(x_t,y_{t+1})$. A regression function $f$ estimates a continuous number, $\hat y_{t+1}=f(x_t)$. The index matters: two days with identical averages but different recent histories may have different next-day outcomes. A classifier would discard differences within a pollution category. A continuous prediction preserves the units, while a point estimate cannot convey the entire distribution of possibilities. Notebook 04 builds the pairs; notebook 05 fits the mapping.

For station $s$ and local date $d$, let $H_{s,d}$ be the set of measured hourly intervals. The target is $y_{s,d}=\sum_{h\in H_{s,d}}p_{s,d,h}/|H_{s,d}|$ when $|H_{s,d}|\geq18$. Otherwise it is missing. Each observed hour receives the same weight even if one hour contains more source records than another. If nine hours average 10 and nine average 30, the target is 20. Seventeen measured hours do not qualify. The target may still differ from the unobservable true 24-hour mean.

At issue time 23:00 on date $t$, use observed intervals starting before 22:00. Let $c_t$ be their mean if at least 17 qualify. The persistence estimate is $\hat y_{t+1}=c_t$. If the cutoff mean is 24, this predicts 24. It has no parameters, costs little and is competitive when concentrations change slowly. A rapid reversal creates a large error. In Python the prediction is the persistence_ug_m3 column.


## Feature engineering and chronological validation

A lag feature is $L_k(t)=y_{t-k}$. A rolling mean is $R_t=\sum_{j\in J_t}y_{t-j}/|J_t|$, with $J_t$ the measured days among offsets 1–7 and a minimum of three. If only 10, 20 and 30 are present, $R_t=20$ and coverage is three. Missing days retain their dates. Shifting the previous row in a compressed table would confuse elapsed time with row position. Season is represented by sine and cosine of the target-day angle. On a calendar circle the end of December lies near early January. Component values alone do not identify a local pollution source.

In an expanding fold, the training set grows as the forecast origin advances. Retain a training pair only when its target period end precedes or equals the next fold’s first issue time. For example, the daily label for 10 May ends at midnight on 11 May. At 23:00 on 10 May it is unfinished and cannot train a forecast issued then. Random splitting could reward a model for seeing later conditions. A last-period holdout imitates deployment but can be unstable in a short season. Notebook 08 supplies timestamp-purged TimeSeriesSplit indices to GridSearchCV.


<!-- page -->

<a name="page-18"></a>

# 8.1 Model families

## Linear regression and ordinary least squares

The linear predictor is $\hat y=\beta_0+\sum_j x_j\beta_j$. OLS chooses coefficients minimizing $\sum_i(y_i-\hat y_i)^2$. In a simple regression the slope is centered cross-product divided by centered sum of squares. For inputs 1, 2, 3 and outcomes 3, 5, 7, the means are 2 and 5, the cross-product is 4 and the denominator is 2. Hence slope 2 and intercept 1 predict 9 at input 4. Scikit-learn LinearRegression fits a least-squares solution. A fitted slope is conditional on other inputs and depends on the feature’s unit. Correlated lags can make individual coefficients unstable. The model is inexpensive and interpretable; additive terms can miss nonlinear behavior. Published predictions are floored at zero to respect the target domain.


## Regression trees and random forests

A squared-error regression tree chooses splits reducing within-leaf squared deviations. A leaf predicts its sample mean. With sorted inputs 1, 2, 8, 9 and outcomes 10, 12, 30, 32, one leaf predicts 21 and has summed squared error 404. Splitting between inputs 2 and 8 gives leaf means 11 and 31, and total squared error 4. This captures a threshold without specifying a slope. A deep tree can memorize small groups and cannot extrapolate beyond its leaf values.

A random forest averages trees, $\hat f(x)=B^{-1}\sum_{b=1}^B T_b(x)$. Bootstrap row samples and random candidate features can decorrelate tree errors. Three predictions 18, 24 and 21 yield 21. Averaging reduces instability, but strongly correlated trees retain shared error and averaging can dampen extremes. AirScope uses RandomForestRegressor, fixes the seed, and searches depth, minimum leaf size and the feature fraction. Its impurity weights describe split usage and can favour predictors with many potential split points.


<!-- page -->

<a name="page-19"></a>

# 8.2 Boosting and generalization

## Gradient boosting and histogram bins

Boosting adds small fitted corrections: $F_m(x)=F_{m-1}(x)+\eta h_m(x)$. For squared loss, the negative gradient is proportional to the residual $y-F_{m-1}(x)$. If the initial estimate is 20 and a fitted leaf proposes a correction of 8, a learning rate of 0.1 gives 20.8 after one step. Boosting can learn nonlinear interactions; excess iterations or large leaves can fit noise.

Histogram gradient boosting groups continuous values into bins and evaluates splits on bin statistics. For candidate bins with outputs [9,11] and [30,32], their means are 10 and 31. A boundary between bins expresses a strong difference without testing every distinct input. Binning trades fine resolution for efficiency. HistGradientBoostingRegressor accepts missing features, uses shrinkage and L2 regularization, and runs with early stopping disabled so no random internal validation split enters the time-series experiment.


## Complexity, bias and variance

For squared loss under the usual random-training-sample thought experiment, expected prediction error decomposes into squared bias, variance and irreducible noise. A rigid constant model may underfit a genuinely varying signal. A flexible tree can have low training error yet high validation error. For illustration, equal-probability fitted estimates of 18 and 22 at a true conditional mean of 21 have mean 20, squared bias 1 and variance 4, hence expected squared discrepancy 5 before observation noise. This is an educational calculation. A train/validation gap in AirScope may also reflect a change of season or coverage; it does not directly estimate that decomposition.


<!-- page -->

<a name="page-20"></a>

# 9. Model development

The original four-method comparison is preserved. The revised experiment permits independent tuning of both tree families while including the inexpensive persistence and OLS alternatives at final validation. Complexity is justified only by predictive performance. Negative predictions from learned regressors are floored at zero at scoring and inference.

| street | split | n | first | last | features |
|---|---|---|---|---|---|
| Aram | train | 236 | 2024-08-01 | 2025-12-28 | 10 |
| Aram | validation | 33 | 2026-01-01 | 2026-06-29 | 10 |
| Aram | test | 28 | 2026-07-14 | 2026-11-28 | 10 |
| Rubinyants | train | 212 | 2024-08-04 | 2025-11-21 | 10 |
| Rubinyants | validation | 44 | 2025-11-25 | 2026-03-07 | 10 |
| Rubinyants | test | 46 | 2026-03-09 | 2026-11-28 | 10 |
| Arshakunyats | train | 206 | 2024-08-03 | 2025-10-14 | 10 |
| Arshakunyats | validation | 44 | 2025-10-16 | 2026-01-27 | 10 |
| Arshakunyats | test | 45 | 2026-02-01 | 2026-11-28 | 10 |

Aram uses fixed calendar boundaries. For the additional streets the original chronological sample boundaries are near 70% and 85% of eligible rows. The study preserves these assignments for a paired historical comparison. Dates immediately affected by unfinished labels are purged. Unequal coverage determines actual scored counts.

<!-- page -->

<a name="page-21"></a>

# 9.1 Hyperparameter search

## Hyperparameters and Grid Search

Coefficients are fitted parameters. A maximum tree depth is a hyperparameter chosen outside that fit. A grid enumerates choices and refits independently in each fold. If depth A has fold MAEs 4, 7 and 4, its mean is 5; depth B with 5, 5 and 6 averages 5.33. Negative MAE reverses the sign because GridSearchCV maximizes scores. A wins. Each AirScope tree grid has eight candidates and three folds, giving 24 candidate-fold fits plus one refit. Search is transparent and reproducible but coarse. The minimum of many noisy scores is optimistic. A separate chronological validation block chooses among the four model families.


Keep the original station-specific train/validation/test assignments and all ten predictors. The public listing includes dates after 28 November 2026. Reserve every eligible target from 29 November through 8 December (last complete local day at collection) as a later temporal evaluation. Do not inspect those outcomes for EDA or model selection. This remains retrospective. Require a historical feature/target parity check before using newly downloaded records for later outcomes.

Search two tree families per station: random forest (200 trees; depth 3/5; minimum leaf 2/8; feature fraction 0.5/1.0), and histogram boosting (150 iterations; learning rate 0.03/0.05; 7/15 leaves; L2 0/1; minimum leaf 15; early stopping disabled). Three expanding training folds per grid, seed 42, single worker. Purge by label completion timestamp relative to the first forecast in the next fold. Rank by mean negative absolute error with nonnegative forecasts. Keep linear regression and persistence in final validation selection; ties favor the simpler candidate in declaration order. Fit candidates on training rows only, retain the validation winner, and score it unchanged on both historical and later dates. Repeated inspection of the original test period limits its evidentiary value. No weather, resampling of missing targets or test-guided adjustment.

The random forest explores depth, leaf sample size and available-feature fraction at 200 trees. Boosting explores learning rate, leaf count and L2 at 150 iterations. A small grid is adequate for demonstrating fold sensitivity on a few hundred examples. More candidates increase compute and selection uncertainty.

<!-- page -->

<a name="page-22"></a>

# 9.2 Validation chronology

| street | fold | train_last | score_first | score_last | train_n | score_n |
|---|---|---|---|---|---|---|
| Aram | 1 | 2024-11-06 | 2024-11-08 | 2025-01-24 | 58 | 59 |
| Aram | 2 | 2025-01-24 | 2025-01-31 | 2025-08-13 | 118 | 59 |
| Aram | 3 | 2025-08-12 | 2025-08-14 | 2025-12-28 | 176 | 59 |
| Rubinyants | 1 | 2024-11-05 | 2024-11-07 | 2025-01-03 | 52 | 53 |
| Rubinyants | 2 | 2025-01-02 | 2025-01-04 | 2025-08-07 | 105 | 53 |
| Rubinyants | 3 | 2025-08-06 | 2025-08-08 | 2025-11-21 | 158 | 53 |
| Arshakunyats | 1 | 2024-11-05 | 2024-11-07 | 2024-12-30 | 52 | 51 |
| Arshakunyats | 2 | 2024-12-29 | 2024-12-31 | 2025-07-17 | 103 | 51 |
| Arshakunyats | 3 | 2025-07-16 | 2025-07-18 | 2025-10-14 | 154 | 51 |

The training sample count increases from fold to fold. Calendar durations vary because only qualified rows enter. The exact label-end timestamps and first issue timestamps are retained in folds.csv and checked in the test suite.

A training-fold MAE describes a succession of smaller training sets. Validation MAE evaluates the complete training-period fit on a later block. A model can win the internal search yet lose validation to persistence. The procedure uses separate decisions for tuning a family and selecting an operational method.

<!-- page -->

<a name="page-23"></a>

# 9.3 Aram · Grid Search results

![The best tree candidate has mean fold MAE 13.99 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.](figures/Aram_search.png)

The best tree candidate has mean fold MAE 13.99 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.

| model | CV MAE | SD | CV RMSE | CV R² |
|---|---|---|---|---|
| Histogram gradient boosting | 20.09 | 10.67 | 27.30 | -0.17 |
| Random forest | 13.99 | 10.32 | 19.80 | 0.37 |

**Histogram gradient boosting.** {'l2_regularization': 1.0, 'learning_rate': 0.03, 'max_leaf_nodes': 7}

**Random forest.** {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2}

Each point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.

<!-- page -->

<a name="page-24"></a>

# 9.3 Rubinyants · Grid Search results

![The best tree candidate has mean fold MAE 11.16 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.](figures/Rubinyants_search.png)

The best tree candidate has mean fold MAE 11.16 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.

| model | CV MAE | SD | CV RMSE | CV R² |
|---|---|---|---|---|
| Histogram gradient boosting | 12.50 | 10.26 | 16.92 | 0.23 |
| Random forest | 11.16 | 8.62 | 15.41 | 0.39 |

**Histogram gradient boosting.** {'l2_regularization': 1.0, 'learning_rate': 0.03, 'max_leaf_nodes': 15}

**Random forest.** {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2}

Each point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.

<!-- page -->

<a name="page-25"></a>

# 9.3 Arshakunyats · Grid Search results

![The best tree candidate has mean fold MAE 15.53 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.](figures/Arshakunyats_search.png)

The best tree candidate has mean fold MAE 15.53 µg/m³. Vertical bars show variability across three successive periods; they are descriptive rather than confidence intervals.

| model | CV MAE | SD | CV RMSE | CV R² |
|---|---|---|---|---|
| Histogram gradient boosting | 17.92 | 15.87 | 23.10 | -0.09 |
| Random forest | 15.53 | 13.71 | 21.01 | 0.03 |

**Histogram gradient boosting.** {'l2_regularization': 0.0, 'learning_rate': 0.03, 'max_leaf_nodes': 7}

**Random forest.** {'max_depth': 5, 'max_features': 1.0, 'min_samples_leaf': 2}

Each point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.

<!-- page -->

<a name="page-26"></a>

# 10. Model evaluation

## Errors, residuals and explanatory importance

Define the signed residual $e_i=y_i-\hat y_i$. A positive residual is underprediction. MAE is $n^{-1}\sum_i |e_i|$, MSE is $n^{-1}\sum_i e_i^2$, and RMSE is $\sqrt{\mathrm{MSE}}$. With observations [10,20] and predictions [12,16], residuals are −2 and 4. MAE is 3 µg/m³, MSE is 10 (µg/m³)², and RMSE is about 3.16 µg/m³. One large miss contributes disproportionately to squared error. MAE keeps the primary selection criterion in the original units.

The coefficient of determination is $R^2=1-\sum_i e_i^2/\sum_i(y_i-\bar y)^2$. The same example gives $1-20/50=0.60$. The reference mean uses outcomes from the scored interval, so this reference is not an operational forecast. Negative scores are possible. A single observation or a constant observed series provides no informative R². Monthly and residual plots reveal errors that a single average hides; a signed mean near zero can conceal large offsets of opposite sign.

Errors have different units: MSE carries squared units while RMSE and MAE can be compared directly to a concentration. R² measures a relative fit and should not be averaged across different station samples without explaining the weights. Inspect signed residuals for systematic under- or overprediction.

<!-- page -->

<a name="page-27"></a>

# 10.1 Aram · dated residuals

![Mean signed residual is 1.21 µg/m³. The largest absolute miss is 24.57 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.](figures/Aram_errors.png)

Mean signed residual is 1.21 µg/m³. The largest absolute miss is 24.57 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.

![Validation selects Linear regression. Its historical test MAE is 3.76 versus 3.11 µg/m³ for persistence. The lowest test MAE belongs to Random forest; test rank did not determine selection.](figures/Aram_performance.png)

Validation selects Linear regression. Its historical test MAE is 3.76 versus 3.11 µg/m³ for persistence. The lowest test MAE belongs to Random forest; test rank did not determine selection.

| model | n | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| Persistence | 28 | 3.11 | 33.00 | 5.74 | 0.63 |
| Linear regression | 28 | 3.76 | 34.98 | 5.91 | 0.61 |
| Random forest | 28 | 2.99 | 25.08 | 5.01 | 0.72 |
| Histogram gradient boosting | 28 | 3.07 | 26.05 | 5.10 | 0.71 |

A scatter point below the equality line indicates a forecast below its associated observation. The time series preserves gaps so a line does not imply daily observations across a long outage.

<!-- page -->

<a name="page-28"></a>

# 10.1 Rubinyants · dated residuals

![Mean signed residual is 0.31 µg/m³. The largest absolute miss is 31.89 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.](figures/Rubinyants_errors.png)

Mean signed residual is 0.31 µg/m³. The largest absolute miss is 31.89 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.

![Validation selects Random forest. Its historical test MAE is 3.28 versus 3.39 µg/m³ for persistence. The lowest test MAE belongs to Random forest; test rank did not determine selection.](figures/Rubinyants_performance.png)

Validation selects Random forest. Its historical test MAE is 3.28 versus 3.39 µg/m³ for persistence. The lowest test MAE belongs to Random forest; test rank did not determine selection.

| model | n | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| Persistence | 46 | 3.39 | 27.78 | 5.27 | 0.75 |
| Linear regression | 46 | 4.29 | 36.20 | 6.02 | 0.67 |
| Random forest | 46 | 3.28 | 34.36 | 5.86 | 0.69 |
| Histogram gradient boosting | 46 | 3.74 | 52.89 | 7.27 | 0.52 |

A scatter point below the equality line indicates a forecast below its associated observation. The time series preserves gaps so a line does not imply daily observations across a long outage.

<!-- page -->

<a name="page-29"></a>

# 10.1 Arshakunyats · dated residuals

![Mean signed residual is 1.83 µg/m³. The largest absolute miss is 77.77 on 2026-02-03. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.](figures/Arshakunyats_errors.png)

Mean signed residual is 1.83 µg/m³. The largest absolute miss is 77.77 on 2026-02-03. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.

![Validation selects Persistence. Its historical test MAE is 10.85 versus 10.85 µg/m³ for persistence. The lowest test MAE belongs to Persistence; test rank did not determine selection.](figures/Arshakunyats_performance.png)

Validation selects Persistence. Its historical test MAE is 10.85 versus 10.85 µg/m³ for persistence. The lowest test MAE belongs to Persistence; test rank did not determine selection.

| model | n | mae | mse | rmse | r2 |
|---|---|---|---|---|---|
| Persistence | 45 | 10.85 | 437.50 | 20.92 | 0.86 |
| Linear regression | 45 | 10.88 | 518.25 | 22.77 | 0.83 |
| Random forest | 45 | 16.41 | 1651.71 | 40.64 | 0.46 |
| Histogram gradient boosting | 45 | 17.66 | 1812.09 | 42.57 | 0.41 |

A scatter point below the equality line indicates a forecast below its associated observation. The time series preserves gaps so a line does not imply daily observations across a long outage.

<!-- page -->

<a name="page-30"></a>

# 11. Model comparison

| street | model | old_mae | new_mae | old_rmse | new_rmse |
|---|---|---|---|---|---|
| Aram | Persistence | 3.11 | 3.11 | 5.74 | 5.74 |
| Aram | Linear regression | 3.76 | 3.76 | 5.91 | 5.91 |
| Aram | Random forest | 2.84 | 2.99 | 5.03 | 5.01 |
| Aram | Histogram gradient boosting | 3.32 | 3.07 | 4.99 | 5.10 |
| Rubinyants | Persistence | 3.39 | 3.39 | 5.27 | 5.27 |
| Rubinyants | Linear regression | 4.29 | 4.29 | 6.02 | 6.02 |
| Rubinyants | Random forest | 3.28 | 3.28 | 5.75 | 5.86 |
| Rubinyants | Histogram gradient boosting | 3.73 | 3.74 | 7.30 | 7.27 |
| Arshakunyats | Persistence | 10.85 | 10.85 | 20.92 | 20.92 |
| Arshakunyats | Linear regression | 10.88 | 10.88 | 22.77 | 22.77 |
| Arshakunyats | Random forest | 15.44 | 16.41 | 37.34 | 40.64 |
| Arshakunyats | Histogram gradient boosting | 18.02 | 17.66 | 43.75 | 42.57 |

The historical column comes from the originally saved reports. The current column uses the same dates per station and the newly selected parameterization for each family. Changes are descriptive because the historical test sets were inspected before this revision. No historical test score entered the grid or validation selection. All 12 comparisons, including losing models, are retained.

<!-- page -->

<a name="page-31"></a>

# 11.1 Paired evidence for the baseline

The sum of per-date absolute error differences isolates the days behind the original method’s advantage or loss. A positive difference means the original validation winner had a larger absolute error than persistence.

| street | date | measured | original_forecast | persistence | original_minus_baseline_abs_error | sum_original_minus_baseline |
|---|---|---|---|---|---|---|
| Aram | 2026-09-27 | 21.02 | 17.52 | 21.14 | 3.38 | 5.95 |
| Rubinyants | 2026-11-28 | 80.10 | 49.35 | 56.33 | 6.99 | -5.27 |
| Arshakunyats | 2026-02-02 | 281.76 | 102.26 | 212.31 | 110.04 | 206.50 |

At Aram the excess loss was spread across dates. On its highest observed historical test day the original boosting model actually reduced the baseline error. At Arshakunyats the original forest substantially underestimated the 2 February 2026 peak. One date accounts for over half of its cumulative excess error. A forest averages leaf values; rare high outcomes can be damped. This mechanism is consistent with the forecasts, but neither a local pollution source nor a particular weather event is established.

<!-- page -->

<a name="page-32"></a>

# 12. Best model selection

| street | selected | train_mae | cv_mae | valid_mae | historical_mae | persistence_mae |
|---|---|---|---|---|---|---|
| Aram | Linear regression | 8.37 | 16.68 | 21.10 | 3.76 | 3.11 |
| Rubinyants | Random forest | 4.21 | 11.16 | 15.36 | 3.28 | 3.39 |
| Arshakunyats | Persistence | 8.29 | 9.51 | 23.82 | 10.85 | 10.85 |

Aram’s linear model was chosen on validation although its historical test MAE is worse than persistence. Rubinyants’ forest retains a small historical MAE advantage over persistence; read that difference against only 46 eligible dates. Arshakunyats’ more complex candidates failed to beat persistence on the selection block, so the deployed archive method simply repeats the observed cutoff mean.

Computation is a secondary consideration. Persistence requires one number, OLS one matrix–vector calculation, and tree ensembles multiple traversals. Selection remained entirely metric-based. CV values shown here average the selected configuration’s training-fold errors; for tuned configurations those folds participated in parameter selection.

<!-- page -->

<a name="page-33"></a>

# 12.1 Reserved later evaluation

| street | model | n | mae | rmse | r2 |
|---|---|---|---|---|---|
| Aram | Persistence | 3 | 51.26 | 59.48 | -2.12 |
| Aram | Linear regression | 3 | 47.93 | 53.39 | -1.51 |
| Aram | Random forest | 3 | 40.58 | 46.73 | -0.92 |
| Aram | Histogram gradient boosting | 3 | 53.38 | 56.03 | -1.77 |
| Rubinyants | Persistence | 3 | 26.81 | 27.78 | 0.56 |
| Rubinyants | Linear regression | 3 | 25.19 | 26.23 | 0.60 |
| Rubinyants | Random forest | 3 | 17.99 | 21.62 | 0.73 |
| Rubinyants | Histogram gradient boosting | 3 | 20.39 | 24.40 | 0.66 |
| Arshakunyats | Persistence | 1 | 70.15 | 70.15 | — |
| Arshakunyats | Linear regression | 1 | 67.68 | 67.68 | — |
| Arshakunyats | Random forest | 1 | 69.79 | 69.79 | — |
| Arshakunyats | Histogram gradient boosting | 1 | 57.79 | 57.79 | — |

These dates come after the original archive endpoint. The predeclared coverage rule sharply reduces their number. A single Arshakunyats example yields an absolute error but no meaningful R². The large errors challenge extrapolation from the earlier test results. They cannot identify which method will win over a future season.

<!-- page -->

<a name="page-34"></a>

# 13. Aram · interpretation

![The largest observed increase is 12.22 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.](figures/Aram_importance.png)

The largest observed increase is 12.22 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.

![Monthly groups contain 1–15 scored days. The forest search took 2.40 s on this machine. Differences in monthly error may reflect changing coverage.](figures/Aram_monthly_cost.png)

Monthly groups contain 1–15 scored days. The forest search took 2.40 s on this machine. Differences in monthly error may reflect changing coverage.

Largest absolute OLS coefficients on their original feature scales

| feature | value |
|---|---|
| target_season_cos | 6.33 |
| missingindicator_pm25_past_7d_mean | -4.17 |
| missingindicator_pm25_lag_1d | -2.22 |
| missingindicator_pm25_lag_7d | -1.67 |

Impurity weights and missingness-indicator coefficients appear in model_weights.csv. The permutation score uses later validation examples. Neither a large coefficient nor a large permutation effect identifies the emissions source.

<!-- page -->

<a name="page-35"></a>

# 13. Rubinyants · interpretation

![The largest observed increase is 15.64 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.](figures/Rubinyants_importance.png)

The largest observed increase is 15.64 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.

![Monthly groups contain 1–18 scored days. The forest search took 2.32 s on this machine. Differences in monthly error may reflect changing coverage.](figures/Rubinyants_monthly_cost.png)

Monthly groups contain 1–18 scored days. The forest search took 2.32 s on this machine. Differences in monthly error may reflect changing coverage.

Largest absolute OLS coefficients on their original feature scales

| feature | value |
|---|---|
| target_season_cos | 7.47 |
| missingindicator_pm25_lag_1d | -2.35 |
| missingindicator_pm25_past_7d_mean | -2.07 |
| missingindicator_pm25_lag_7d | 1.53 |

Impurity weights and missingness-indicator coefficients appear in model_weights.csv. The permutation score uses later validation examples. Neither a large coefficient nor a large permutation effect identifies the emissions source.

<!-- page -->

<a name="page-36"></a>

# 13. Arshakunyats · interpretation

![The largest observed increase is 18.07 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.](figures/Arshakunyats_importance.png)

The largest observed increase is 18.07 µg/m³ when persistence_ug_m3 is shuffled for Random forest. Shared information between predictors limits causal interpretation.

![Monthly groups contain 1–14 scored days. The forest search took 2.33 s on this machine. Differences in monthly error may reflect changing coverage.](figures/Arshakunyats_monthly_cost.png)

Monthly groups contain 1–14 scored days. The forest search took 2.33 s on this machine. Differences in monthly error may reflect changing coverage.

Largest absolute OLS coefficients on their original feature scales

| feature | value |
|---|---|
| target_season_cos | 6.65 |
| target_is_weekend | -2.46 |
| missingindicator_pm25_lag_2d | -1.79 |
| missingindicator_pm25_lag_1d | -1.51 |

Impurity weights and missingness-indicator coefficients appear in model_weights.csv. The permutation score uses later validation examples. Neither a large coefficient nor a large permutation effect identifies the emissions source.

<!-- page -->

<a name="page-37"></a>

# 13.1 System architecture and assistant

The Flask controller resolves a whitelisted station ID to its report, estimator and observations. The station ID and sensor identity are checked when loading current results and making a live prediction. A shared calendar feature function serves the research and live paths.

On AWS EC2, Nginx serves the Flask dashboard over HTTPS. A separate updater checks OpenAQ hourly and stores observations in SQLite. Gemma 3n E2B runs through a private Ollama service. AirScope supplies station-specific evidence and checks generated answers. The dashboard remains available if the assistant is offline.

![Local dashboard capture for Aram Street. Historical comparisons remain available without an API key.](figures/site-2960639.png)

Local dashboard capture for Aram Street. Historical comparisons remain available without an API key.

<!-- page -->

<a name="page-38"></a>

# 14. Conclusions

A chronological evaluation changes the question from how closely a model fits observed history to how well it estimates a later covered date. In this sample, forecasts from the selected Aram linear model were less accurate on original test MAE than persistence. The Rubinyants forest had a small advantage. At Arshakunyats, persistence was the validation-selected method. These outcomes support station-specific comparison and routine reporting of negative results.

The data audit reconstructed hourly and daily coverage before selecting examples. It found substantial incomplete-day losses despite a continuous extraction calendar. An apparent abundance of raw readings did not imply a large independent test set. The application communicates the model, observation, date and historical evaluation separately.

| street | original | original_mae | selected | historical_mae | later_n | later_mae |
|---|---|---|---|---|---|---|
| Aram | Histogram gradient boosting | 3.32 | Linear regression | 3.76 | 3 | 47.93 |
| Rubinyants | Random forest | 3.28 | Random forest | 3.28 | 3 | 17.99 |
| Arshakunyats | Random forest | 15.44 | Persistence | 10.85 | 1 | 70.15 |

<!-- page -->

<a name="page-39"></a>

# 15. Limitations

The archive identifies measurement periods. It does not identify the first time each value was available through OpenAQ. The historical study is consequently an issue-time reconstruction. A live forecast requires a verified pre-cutoff snapshot. The scheduler can miss a snapshot when the API is unavailable or a station reports too few hours.

A daily mean accepts 18 of 24 hourly intervals. The missing six can be systematically different. Removing unobserved targets avoids invented ground truth, but it makes accuracy conditional on coverage. The three instruments sample particular streets. Outdoor concentrations at one location cannot establish an individual’s exposure, the cause of an episode or citywide conditions.

The original historical tests were inspected before this study. Re-evaluation on those dates supports paired comparison, with limited independence. The subsequently reserved interval has only three eligible dates at Aram, three at Rubinyants and one at Arshakunyats. They are too few for a stable ranking or a calibrated interval. Missing coverage and season changes can confound apparent shifts. Three expanding folds also provide a coarse estimate of score variability.

Validation permutation importance and regression coefficients describe fitted associations. Different correlated features can substitute for each other. Selected linear and tree methods have different extrapolation behavior. No aligned historical issue-time meteorological forecasts entered the evaluation. A future study could pre-register incremental features and add weather forecasts archived with their release times.

Gemma is an explanation interface. It has no independent pollution sensor or calibrated forecast distribution. Numeric results should be traced to the server’s records. The EC2 dashboard was verified over HTTPS on 17 December 2026. It used the delayed OpenAQ archive. Live next-day forecasts require an API key and sufficient observations received before the cutoff.

OpenAQ explains that its daily archive objects are published after the measurement day and may be patched. The frozen ZIP checksums identify the precise source version used here. Requests made after 23:00 cannot certify what the API had returned earlier that night. No authenticated live OpenAQ request was exercised in the final verification environment.

<!-- page -->

<a name="page-40"></a>

# 16. Future work

The first priority is a prospective archive: collect each station response before cutoff, log the forecast with its model version, and score it once a quality-qualified outcome arrives. Keep unsuccessful forecast attempts so coverage can be measured jointly with accuracy.

Next pre-register a longer later evaluation window before choosing any new model. Report the count of eligible forecasts, the fraction of attempted forecasts, both error metrics and paired date-level differences relative to persistence. A longer sample could support season-specific reliability or a calibrated interval with a distinct calibration block.

Finally test archived weather forecasts with provider issue timestamps. Compare the same station/date rows with and without meteorological features. Evaluate additional rolling dispersion and trend features using the same purged training folds before future lock-in. A pooled model with station indicators is another candidate, provided training and validation preserve time across stations.

The deployed updater checks the delayed archive hourly. A prospective study should monitor missed issue times, API delays, sensor outages and forecast accuracy across seasons.

<!-- page -->

<a name="page-41"></a>

# 17. References

1. Clarity via OpenAQ. Yerevan monitoring locations and sensor metadata. [Aram](https://explore.openaq.org/locations/2960639), [Rubinyants](https://explore.openaq.org/locations/2960665), [Arshakunyats](https://explore.openaq.org/locations/2960645). Dataset attribution in the snapshot is CC0 1.0.
2. OpenAQ. Source time intervals, measurements and archive layout. [Measurements](https://docs.openaq.org/resources/measurements) and [Open Data on AWS](https://docs.openaq.org/aws/about).
3. Hyndman, R. J. and Athanasopoulos, G. Forecasting: Principles and Practice, third edition. Rolling-origin evaluation and point forecast accuracy. [Chapter 5](https://otexts.com/fpp3/toolbox.html).
4. Breiman, L. (2001). Random Forests. Machine Learning 45, 5–32. [Author’s paper](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf).
5. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics 29, 1189–1232. [Paper](https://doi.org/10.1214/aos/1013203451).
6. Scikit-learn developers. [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html), [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) and [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html).
7. Avetisyan, V. UFAR course notebook, UFAR_ML_3_Varazdat_Avetisyan.ipynb, EXAM section (cell index 398 in the supplied local version). The seven criteria and point allocations were verified directly. The report structure follows the student’s project brief.
8. US Environmental Protection Agency. General educational context used by the website’s assistant. [Health and environmental effects of particulate matter](https://www.epa.gov/pm-pollution/health-and-environmental-effects-particulate-matter-pm).

<!-- page -->

<a name="page-42"></a>

# Appendix A · Reproducibility

Use the AirScope repository root as the working directory. The reference run used the existing Python 3.14 environment on Linux. Dependencies for the notebook workflow are pinned in requirements.txt. Inside a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 main.ipynb
python -m unittest discover -s tests -v
```

Keep source set to archive in main.ipynb. The controller runs 01–09 with fresh kernels. The Aram SQLite snapshot is used by default; refresh_data=True rebuilds it from the packaged archive. Step 07 reads the two other ZIP mirrors. Step 03 uses raw historical members from all three. Step 08 freezes station winners before scoring any later rows. Step 09 exports evaluation plots and builds the report material. No key or internet connection is required to replay the data after dependencies are installed. Ollama is optional for the notebook explanation because notebook 06 has a verified fallback. Runtime and timestamps may vary. The seed is 42, and model training uses one worker. Compare numerical values at sensible floating-point precision.

Use tables/folds.csv, grid_search.csv, parameters.csv, periods.csv, scores.csv, predictions.csv and selection.csv to reconstruct scores and decisions. Correlations and EDA concern the historical window only. The original reports and fitted models are in historical/<location_id>/ beside initial-state.json. Each data/raw/<id>.zip contains compressed daily source files from the public archive; the manifest records checksums. Keep the ZIPs unchanged when updating the live API. Credentials belong in the environment. The academic protocol is tied to the packaged archive; authenticated API mode runs the operational notebooks separately.



The AWS MVP runs the web app, updater and private Ollama service in Docker. Notebook 10 optionally refreshes the dashboard separately from the experiment. Colab runs in a temporary session.

<!-- page -->

<a name="page-43"></a>

# Appendix B · Evidence directory

The study can be audited from per-date records rather than rounded slides. Start with selection.csv, find the selected station and split in predictions.csv, and recalculate absolute and squared differences from measured_ug_m3. Compare those values with scores.csv. Follow folds.csv back to forecast_features for the chronology.

- best_grid.csv
- correlations.csv
- daily_gaps.csv
- data_dictionary.csv
- eda_figures.csv
- evaluation_figures.csv
- extreme_cases.csv
- feature_dictionary.csv
- feature_sensitivity.csv
- figure_index.csv
- folds.csv
- grid_search.csv
- historical_daily.csv
- hourly_profiles.csv
- model_weights.csv
- monthly_errors.csv
- original_vs_tuned.csv
- parameters.csv
- periods.csv
- permutation.csv
- predictions.csv
- quality.csv
- scores.csv
- selection.csv
- shared_daily.csv
- source_samples.csv
- station_statistics.csv

The full figure index, feature dictionary, mathematical worked examples and 48 oral-defense questions accompany this report. Original snapshots and raw archives have separate identities.
