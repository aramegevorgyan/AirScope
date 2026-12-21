<a name="page-1"></a>

# AirScope: Explainable Next-Day PM₂.₅ Forecasting in Yerevan

Arame Gevorgyan

Faculty of IMA, French University in Armenia

Algorithms and Programming Systems (Machine Learning)

Varazdat Avetisyan

December 21, 2026

<!-- page -->

<a name="page-2"></a>

# Abstract

Can recent particulate matter measurements improve next-day forecasts over simply repeating the latest available mean? AirScope compares four forecasting methods at three Clarity stations in Yerevan using hourly observations from OpenAQ. The historical experiment reconstructs a 23:00 local forecast using at least 17 hours observed through 22:00. The next day qualifies for evaluation if at least 18 hours are measured. Three expanding training folds guided tuning of random forest and histogram gradient boosting. These models competed with linear regression and persistence on a separate chronological validation block. The lowest validation mean absolute error selected linear regression at Aram, random forest at Rubinyants and persistence at Arshakunyats. On 28, 46 and 45 historical test dates, respectively, the selected methods recorded mean absolute errors of 3.76, 3.28 and 10.85 µg/m³. Only the Rubinyants forest improved on persistence, by 0.11 µg/m³. Seven further station–date pairs qualified in a later evaluation. This small sample and incomplete sensor coverage limit conclusions about future performance. The results support retaining a station-specific baseline and reporting how often a forecast can be evaluated.

<!-- page -->

<a name="page-3"></a>

# Contents

- [Abstract](#page-2)
- [Introduction](#page-4)
- [Problem Statement](#page-5)
- [Objectives](#page-6)
- [Data Sources](#page-7)
- [Dataset Description](#page-8)
- [Data Preprocessing](#page-9)
- [Feature Construction](#page-10)
- [Training-Fold Feature Sensitivity](#page-11)
- [Exploratory Data Analysis](#page-12)
- [Aram · Concentration and Coverage](#page-13)
- [Aram · Temporal Structure](#page-14)
- [Rubinyants · Concentration and Coverage](#page-15)
- [Rubinyants · Temporal Structure](#page-16)
- [Arshakunyats · Concentration and Coverage](#page-17)
- [Arshakunyats · Temporal Structure](#page-18)
- [Machine Learning Methodology](#page-19)
- [Chronological Validation](#page-20)
- [Model Families](#page-21)
- [Boosting and Generalization](#page-22)
- [Model Development](#page-23)
- [Hyperparameter Search](#page-24)
- [Validation Chronology](#page-25)
- [Aram · Grid Search Results](#page-26)
- [Rubinyants · Grid Search Results](#page-27)
- [Arshakunyats · Grid Search Results](#page-28)
- [Model Evaluation](#page-29)
- [Aram · Dated Residuals](#page-30)
- [Rubinyants · Dated Residuals](#page-31)
- [Arshakunyats · Dated Residuals](#page-32)
- [Model Comparison](#page-33)
- [Paired Evidence for the Baseline](#page-34)
- [Aram · Performance and Cost](#page-35)
- [Rubinyants · Performance and Cost](#page-36)
- [Arshakunyats · Performance and Cost](#page-37)
- [Best Model Selection](#page-38)
- [Reserved Later Evaluation](#page-39)
- [Model Interpretation](#page-40)
- [Aram · Linear Regression](#page-41)
- [Rubinyants · Random Forest](#page-42)
- [Arshakunyats · Persistence](#page-43)
- [System Architecture and Assistant](#page-44)
- [Conclusions](#page-45)
- [Limitations](#page-46)
- [Future Work](#page-47)
- [References](#page-48)
- [Appendix A · Reproducibility](#page-49)
- [Appendix B · Evidence Directory](#page-50)

<!-- page -->

<a name="page-4"></a>

# Introduction

AirScope forecasts the next day’s average PM₂.₅ concentration at three Clarity monitoring stations in Yerevan. At 23:00 local time the task is to issue one point forecast per eligible station. The prediction target requires at least 18 measured hours. The research question is whether earlier pollution measurements and deterministic calendar features improve on repeating the current-day mean. The selected forecasting method produces the estimate. Gemma explains the results using saved evidence.

This individual Year 3 study follows the course project criteria (Avetisyan, n.d.). The station-level design pairs each forecast with one instrument’s next-day measurement. A citywide average could hide large local misses.

Figure 1 shows how observations become scored examples. The dashboard presents saved results, and Gemma explains them without creating measurements or predictions.

**Figure 1**

*Raw-to-Evaluation Workflow*

![An archived interval tells us when the instrument measured pollution. Only a saved response can establish when the data reached the application.](figures/pipeline.png)

An archived interval tells us when the instrument measured pollution. Only a saved response can establish when the data reached the application.

<!-- page -->

<a name="page-5"></a>

# Problem Statement

Let t denote the local issue date. The task is to estimate the observed daily mean on date t+1, in µg/m³, for the same station. Forecast eligibility depends on coverage at issue time. Evaluation eligibility also requires a later measured outcome. No region-wide exposure or individual health outcome is modeled.

<!-- page -->

<a name="page-6"></a>

# Objectives

Establish source identity and coverage, construct issue-time features, compare four methods against persistence, select and explain a station-specific winner, and reproduce the experiment from local files. The website must distinguish live and historical states.

**Success criteria.** Every training label must finish before the next validation forecast cutoff. Each method in a station comparison must use the same dates. An improvement must be quantified against a named baseline on a named split. A missing target cannot become a synthetic observation.

**Figure 2**

*Application and Inference Services*

![Figure 2 separates the forecasting service from the local explanation service.](figures/architecture.png)

Figure 2 separates the forecasting service from the local explanation service.

<!-- page -->

<a name="page-7"></a>

# Data Sources

Clarity (n.d.-a, n.d.-b, n.d.-c) supplied the PM₂.₅ records for 27/3 Arshakunyats Street, 27/16 Rubinyants Street and 32 Aram Street. OpenAQ distributes these measurements under parameter ID 2. The station metadata record a CC0 1.0 license (OpenAQ, n.d.-a, n.d.-b). The archive contains compressed daily files. AirScope preserves their original names and checksums for each station archive.

**Table 1**

*OpenAQ Identifiers and Local Measurement Windows*

| Street | Location ID | Sensor ID | First hour | Last hour |
|---|---|---|---|---|
| Aram | 2960639 | 10141051 | 2024-07-31 00:00:00+04:00 | 2026-11-28 22:00:00+04:00 |
| Rubinyants | 2960665 | 10141046 | 2024-07-31 00:00:00+04:00 | 2026-11-28 23:00:00+04:00 |
| Arshakunyats | 2960645 | 10141068 | 2024-07-31 00:00:00+04:00 | 2026-11-28 23:00:00+04:00 |

Table 1 reports the first and last measured hours in Yerevan time. The calendar starts two days before the first readings on July 31, 2024. Later source files were kept under a separate evaluation protocol. Authenticated v3 can supply precomputed hourly values. Those values and archive source records involve different aggregation stages. The two paths have separate modes and are not silently pooled.

The public archive supplies measurement periods. A recorded interval end is evidence about when pollution was measured. Actual arrival time in the API is unavailable for retrospective records. The live path therefore uses a timestamped snapshot received before issue.

<!-- page -->

<a name="page-8"></a>

# Dataset Description

From July 29, 2024, through November 28, 2026, each instrument had 20,472 possible hourly intervals over 853 days. Hourly coverage ranged from 70.4% to 70.6%. Table 2 separates qualifying days (at least 18 hours), partial days (1–17 hours) and empty days. A model example is an issue-date/target-date pair. Multiple source readings can form a single hourly mean, multiple hours can form one daily outcome, and a qualifying daily target can still be ineligible if the previous day lacks the partial-day input.

**Table 2**

*Record Counts and Daily Coverage*

| Street | Matched rows | Valid hours | Qualified days | Partial days | Empty days |
|---|---|---|---|---|---|
| Aram | 45557 | 14453 | 443 | 408 | 2 |
| Rubinyants | 45373 | 14419 | 451 | 398 | 4 |
| Arshakunyats | 45119 | 14418 | 452 | 398 | 3 |

Table 3 shows one source row from each instrument. Offset-bearing timestamps are converted to the same local calendar before aggregation.

**Table 3**

*One Raw Observation per Station*

| Street | Timestamp | Units | Value |
|---|---|---|---|
| Aram | 2024-07-31T00:55:02+04:00 | µg/m³ | 7.42 |
| Rubinyants | 2024-07-31T01:02:02+04:00 | µg/m³ | 6.16 |
| Arshakunyats | 2024-07-31T01:01:35+04:00 | µg/m³ | 7.74 |

Temporal fields identify the hour, issue day and target day. Categorical fields identify sensor, station and split. Numerical fields describe concentrations, coverage and encoded calendar phase. All SQL columns, declared types and table dimensions appear in the machine-readable data dictionary.

<!-- page -->

<a name="page-9"></a>

# Data Preprocessing

Read a source timestamp as offset-aware and reject invalid timestamps. Group strictly within the instrument and unit. Parse finite concentrations, reject negative values and collapse identical timestamp/value records. If valid values disagree at one timestamp, exclude that timestamp. A conflict provides no defensible value to retain. Equal-valued readings at different times remain distinct.

**Table 4**

*Quality Checks on Matched Sensor Records*

| Street | Invalid times | Unit errors | Negative | Nonfinite | Duplicates | Conflicts | Retained |
|---|---|---|---|---|---|---|---|
| Aram | 0 | 0 | 0 | 0 | 0 | 0 | 45557 |
| Rubinyants | 0 | 0 | 0 | 0 | 0 | 0 | 45373 |
| Arshakunyats | 0 | 0 | 0 | 0 | 0 | 0 | 45119 |

Table 4 shows no invalid or conflicting records among the matched rows. Incomplete coverage was the main data quality problem. A threshold flags unusual levels for inspection, with valid high values retained. Hourly coverage is aggregated before daily averages so densely sampled hours have equal weight. An interval ending exactly at midnight belongs to the previous day.

Filling a target would turn an assumption into the grading reference. Retain missing targets and exclude them from scoring. Median imputation of optional model inputs occurs inside the training pipeline. Missingness indicators retain evidence of gaps. Histogram boosting handles missing inputs internally.

<!-- page -->

<a name="page-10"></a>

# Feature Construction

**Table 5**

*Predictors Available at the Forecast Cutoff*

| Predictor | Definition | Availability |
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

The issue-day mean in Table 5 supplies the persistence baseline. The seven-day mean requires at least three qualifying days. Calendar terms require no external forecast. Fitting separate stations eliminates the need to encode station labels. No distance-based algorithm or coefficient penalty is used, so standardization is unnecessary here. Linear coefficients must be read in their original units.

Seven-day extrema, dispersion and change can encode episode dynamics but are sensitive to sparse windows and correlated with the weekly mean. The main comparison retains the ten prespecified predictors. A separately labeled training-fold sensitivity comparison addresses extra rolling features without changing the frozen selection rule.

<!-- page -->

<a name="page-11"></a>

# Training-Fold Feature Sensitivity

The experiment used ordinary least squares (OLS) and kept the same dates, imputation policy and target. The extended version adds the standard deviation, minimum and maximum of qualified daily means in the preceding seven calendar days (at least three measured days), and the change from two days ago to yesterday. These quantities can be computed before issue time.

**Table 6**

*Mean Training-Fold MAE With and Without Additional Features*

| Street | Extra rolling and trend | Original | Extended minus original |
|---|---|---|---|
| Aram | 18.37 | 16.68 | 1.69 |
| Arshakunyats | 25.33 | 27.14 | -1.80 |
| Rubinyants | 14.67 | 14.70 | -0.03 |

Table 6 reports mean MAE over three purged training folds. The extra predictors reduced MAE by 1.80 µg/m³ at Arshakunyats and 0.03 at Rubinyants but increased it by 1.69 at Aram. Overlapping summaries can amplify noise or collinearity in short windows. The mixed results support testing the additions on future dates before changing the ten inputs.

<!-- page -->

<a name="page-12"></a>

# Exploratory Data Analysis

**Table 7**

*Distribution of Qualifying Daily Means*

| Street | n | Mean | Median | SD | Q1 | Q3 | Skew | Tukey flags |
|---|---|---|---|---|---|---|---|---|
| Aram | 443 | 34.73 | 20.50 | 33.24 | 14.48 | 43.57 | 2.44 | 37 |
| Rubinyants | 451 | 29.56 | 16.95 | 27.72 | 13.06 | 37.06 | 2.49 | 37 |
| Arshakunyats | 452 | 37.54 | 20.35 | 38.35 | 14.37 | 49.47 | 2.41 | 37 |

**Figure 3**

*Aram, Rubinyants and Arshakunyats · Matched Measurements*

![All three have qualifying observations on 372 common dates. Shared-date medians (µg/m³): Aram 21.19, Rubinyants 17.57, Arshakunyats 21.65. A difference in concentrations does not measure forecast error.](figures/shared_dates.png)

All three have qualifying observations on 372 common dates. Shared-date medians (µg/m³): Aram 21.19, Rubinyants 17.57, Arshakunyats 21.65. A difference in concentrations does not measure forecast error.

Figure 3 compares the same dates across streets. Table 7 uses each street’s own qualifying days. Both summaries are informative but answer different questions. A station’s pollution variability is distinct from its model accuracy.

<!-- page -->

<a name="page-13"></a>

# Aram · Concentration and Coverage

**Figure 4**

*Aram · Distribution of Qualifying Daily Means*

![The median is 20.50 µg/m³ and the mean is 34.73. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Aram_distribution.png)

The median is 20.50 µg/m³ and the mean is 34.73. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses (Figure 4).

**Figure 5**

*Aram · Pollution and Data Availability*

![443 of 853 calendar days qualify. The largest daily mean was 227.95 µg/m³ on 2026-02-01. The blank intervals restrict both training and evaluation.](figures/Aram_coverage.png)

443 of 853 calendar days qualify. The largest daily mean was 227.95 µg/m³ on 2026-02-01. The blank intervals restrict both training and evaluation (Figure 5).

The sample variance is 1104.57 (µg/m³)², the interquartile range is 29.08 µg/m³ and the full observed range is 6.87–227.95 µg/m³. These statistics concern qualifying daily means.

<!-- page -->

<a name="page-14"></a>

# Aram · Temporal Structure

**Figure 6**

*Aram · Time-of-Day and Calendar Profiles*

![The largest hourly average occurs at 21:00 local time. The monthly means range from 13.06 to 78.49 µg/m³. Calendar patterns depend on coverage.](figures/Aram_calendar.png)

The largest hourly average occurs at 21:00 local time. The monthly means range from 13.06 to 78.49 µg/m³. Calendar patterns depend on coverage (Figure 6).

**Figure 7**

*Aram · Feature Dependence and Autocorrelation*

![At a one-day calendar displacement the measured series has autocorrelation 0.88. The cutoff mean and target have r=0.85. This motivates testing persistence alongside the learned models.](figures/Aram_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.88. The cutoff mean and target have r=0.85. This motivates testing persistence alongside the learned models (Figure 7).

Coverage varies across dates and can affect both profiles.

<!-- page -->

<a name="page-15"></a>

# Rubinyants · Concentration and Coverage

**Figure 8**

*Rubinyants · Distribution of Qualifying Daily Means*

![The median is 16.95 µg/m³ and the mean is 29.56. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Rubinyants_distribution.png)

The median is 16.95 µg/m³ and the mean is 29.56. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses (Figure 8).

**Figure 9**

*Rubinyants · Pollution and Data Availability*

![451 of 853 calendar days qualify. The largest daily mean was 202.79 µg/m³ on 2026-01-31. The blank intervals restrict both training and evaluation.](figures/Rubinyants_coverage.png)

451 of 853 calendar days qualify. The largest daily mean was 202.79 µg/m³ on 2026-01-31. The blank intervals restrict both training and evaluation (Figure 9).

The sample variance is 768.34 (µg/m³)², the interquartile range is 24.00 µg/m³ and the full observed range is 5.11–202.79 µg/m³. These statistics concern qualifying daily means.

<!-- page -->

<a name="page-16"></a>

# Rubinyants · Temporal Structure

**Figure 10**

*Rubinyants · Time-of-Day and Calendar Profiles*

![The largest hourly average occurs at 19:00 local time. The monthly means range from 11.05 to 60.57 µg/m³. Calendar patterns depend on coverage.](figures/Rubinyants_calendar.png)

The largest hourly average occurs at 19:00 local time. The monthly means range from 11.05 to 60.57 µg/m³. Calendar patterns depend on coverage (Figure 10).

**Figure 11**

*Rubinyants · Feature Dependence and Autocorrelation*

![At a one-day calendar displacement the measured series has autocorrelation 0.87. The cutoff mean and target have r=0.86. This motivates testing persistence alongside the learned models.](figures/Rubinyants_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.87. The cutoff mean and target have r=0.86. This motivates testing persistence alongside the learned models (Figure 11).

Coverage varies across dates and can affect both profiles.

<!-- page -->

<a name="page-17"></a>

# Arshakunyats · Concentration and Coverage

**Figure 12**

*Arshakunyats · Distribution of Qualifying Daily Means*

![The median is 20.35 µg/m³ and the mean is 37.54. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Arshakunyats_distribution.png)

The median is 20.35 µg/m³ and the mean is 37.54. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses (Figure 12).

**Figure 13**

*Arshakunyats · Pollution and Data Availability*

![452 of 853 calendar days qualify. The largest daily mean was 281.76 µg/m³ on 2026-02-02. The blank intervals restrict both training and evaluation.](figures/Arshakunyats_coverage.png)

452 of 853 calendar days qualify. The largest daily mean was 281.76 µg/m³ on 2026-02-02. The blank intervals restrict both training and evaluation (Figure 13).

The sample variance is 1471.07 (µg/m³)², the interquartile range is 35.11 µg/m³ and the full observed range is 6.08–281.76 µg/m³. These statistics concern qualifying daily means.

<!-- page -->

<a name="page-18"></a>

# Arshakunyats · Temporal Structure

**Figure 14**

*Arshakunyats · Time-of-Day and Calendar Profiles*

![The largest hourly average occurs at 21:00 local time. The monthly means range from 11.85 to 83.06 µg/m³. Calendar patterns depend on coverage.](figures/Arshakunyats_calendar.png)

The largest hourly average occurs at 21:00 local time. The monthly means range from 11.85 to 83.06 µg/m³. Calendar patterns depend on coverage (Figure 14).

**Figure 15**

*Arshakunyats · Feature Dependence and Autocorrelation*

![At a one-day calendar displacement the measured series has autocorrelation 0.90. The cutoff mean and target have r=0.89. This motivates testing persistence alongside the learned models.](figures/Arshakunyats_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.90. The cutoff mean and target have r=0.89. This motivates testing persistence alongside the learned models (Figure 15).

Coverage varies across dates and can affect both profiles.

<!-- page -->

<a name="page-19"></a>

# Machine Learning Methodology

The evaluation follows rolling-origin forecasting principles (Hyndman & Athanasopoulos, 2021). The numerical examples in this section illustrate the calculations. They use hypothetical observations.

## Supervision, Regression and Time Series

A supervised example pairs inputs with a known outcome, $(x_t,y_{t+1})$. A regression function $f$ estimates a continuous number, $\hat y_{t+1}=f(x_t)$. The index matters: two days with identical averages but different recent histories may have different next-day outcomes. A classifier would discard differences within a pollution category. A continuous prediction preserves the units, while a point estimate cannot convey the entire distribution of possibilities. Notebook 04 builds the pairs. Notebook 05 fits the mapping.

For station $s$ and local date $d$, let $H_{s,d}$ be the set of measured hourly intervals. The target is $y_{s,d}=\sum_{h\in H_{s,d}}p_{s,d,h}/|H_{s,d}|$ when $|H_{s,d}|\geq18$. Otherwise it is missing. Each observed hour receives the same weight even if one hour contains more source records than another. If nine hours average 10 and nine average 30, the target is 20. Seventeen measured hours do not qualify. The target may still differ from the unobservable true 24-hour mean.

At issue time 23:00 on date $t$, use observed intervals starting before 22:00. Let $c_t$ be their mean if at least 17 qualify. The persistence estimate is $\hat y_{t+1}=c_t$. If the cutoff mean is 24, this predicts 24. It has no parameters, costs little and is competitive when concentrations change slowly. A rapid reversal creates a large error. In Python the prediction is the persistence_ug_m3 column.


<!-- page -->

<a name="page-20"></a>

# Chronological Validation

A lag feature is $L_k(t)=y_{t-k}$. A rolling mean is $R_t=\sum_{j\in J_t}y_{t-j}/|J_t|$, with $J_t$ the measured days among offsets 1–7 and a minimum of three. If only 10, 20 and 30 are present, $R_t=20$ and coverage is three. Missing days retain their dates. Shifting the previous row in a compressed table would confuse elapsed time with row position. Season is represented by sine and cosine of the target-day angle. On a calendar circle the end of December lies near early January. Component values alone do not identify a local pollution source.

In an expanding fold, the training set grows as the forecast origin advances. Retain a training pair only when its target period end precedes or equals the next fold’s first issue time. For example, the daily label for 10 May ends at midnight on 11 May. At 23:00 on 10 May it is unfinished and cannot train a forecast issued then. Random splitting could reward a model for seeing later conditions. A last-period holdout imitates deployment but can be unstable in a short season. Notebook 08 supplies timestamp-purged TimeSeriesSplit indices to GridSearchCV.


The model sees the calendar date and observations from earlier intervals. It cannot use the realized next-day weather, the complete issue-day mean or a target whose measurement window has yet to close. The same restrictions apply to all four candidates.

<!-- page -->

<a name="page-21"></a>

# Model Families

Ordinary least squares (OLS) estimates a single additive relationship. A random forest averages predictions from many randomized trees (Breiman, 2001).

## Linear Regression and Ordinary Least Squares

The linear predictor is $\hat y=\beta_0+\sum_j x_j\beta_j$. OLS chooses coefficients minimizing $\sum_i(y_i-\hat y_i)^2$. In a simple regression the slope is centered cross-product divided by centered sum of squares. For inputs 1, 2, 3 and outcomes 3, 5, 7, the means are 2 and 5, the cross-product is 4 and the denominator is 2. Hence slope 2 and intercept 1 predict 9 at input 4. Scikit-learn LinearRegression fits a least-squares solution. A fitted slope is conditional on other inputs and depends on the feature’s unit. Correlated lags can make individual coefficients unstable. The model is inexpensive and interpretable. Additive terms can miss nonlinear behavior. Published predictions are floored at zero to respect the target domain.


## Regression Trees and Random Forests

A squared-error regression tree chooses splits reducing within-leaf squared deviations. A leaf predicts its sample mean. With sorted inputs 1, 2, 8, 9 and outcomes 10, 12, 30, 32, one leaf predicts 21 and has summed squared error 404. Splitting between inputs 2 and 8 gives leaf means 11 and 31, and total squared error 4. This captures a threshold without specifying a slope. A deep tree can memorize small groups and cannot extrapolate beyond its leaf values.

A random forest averages trees, $\hat f(x)=B^{-1}\sum_{b=1}^B T_b(x)$. Bootstrap row samples and random candidate features can decorrelate tree errors. Three predictions 18, 24 and 21 yield 21. Averaging reduces instability, but strongly correlated trees retain shared error and averaging can dampen extremes. AirScope uses RandomForestRegressor, fixes the seed, and searches depth, minimum leaf size and the feature fraction. Its impurity weights describe split usage and can favour predictors with many potential split points.


<!-- page -->

<a name="page-22"></a>

# Boosting and Generalization

Gradient boosting builds an ensemble by fitting successive corrections to a loss function (Friedman, 2001).

## Gradient Boosting and Histogram Bins

Boosting adds small fitted corrections: $F_m(x)=F_{m-1}(x)+\eta h_m(x)$. For squared loss, the negative gradient is proportional to the residual $y-F_{m-1}(x)$. If the initial estimate is 20 and a fitted leaf proposes a correction of 8, a learning rate of 0.1 gives 20.8 after one step. Boosting can learn nonlinear interactions. Excess iterations or large leaves can fit noise.

Histogram gradient boosting groups continuous values into bins and evaluates splits on bin statistics. For candidate bins with outputs [9,11] and [30,32], their means are 10 and 31. A boundary between bins expresses a strong difference without testing every distinct input. Binning trades fine resolution for efficiency. HistGradientBoostingRegressor accepts missing features, uses shrinkage and L2 regularization, and runs with early stopping disabled so no random internal validation split enters the time-series experiment.


## Complexity, Bias and Variance

For squared loss under the usual random-training-sample thought experiment, expected prediction error decomposes into squared bias, variance and irreducible noise. A rigid constant model may underfit a genuinely varying signal. A flexible tree can have low training error yet high validation error. For illustration, equal-probability fitted estimates of 18 and 22 at a true conditional mean of 21 have mean 20, squared bias 1 and variance 4, hence expected squared discrepancy 5 before observation noise. This is an educational calculation. A train/validation gap in AirScope may also reflect a change of season or coverage. It does not directly estimate that decomposition.


<!-- page -->

<a name="page-23"></a>

# Model Development

The four methods use the same dates within each station. Cross-validation (CV) takes place inside training. The revised experiment permits independent tuning of both tree families while including the inexpensive persistence and OLS alternatives at final validation. Complexity is justified only by predictive performance. Negative predictions from learned regressors are floored at zero at scoring and inference.

**Table 8**

*Chronological Splits by Target Date*

| Street | Split | n | First | Last | Features |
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

Table 8 uses fixed calendar boundaries for Aram. For the additional streets the original chronological sample boundaries are near 70% and 85% of eligible rows. The study preserves these assignments for a paired historical comparison. Dates immediately affected by unfinished labels are purged. Unequal coverage determines actual scored counts.

<!-- page -->

<a name="page-24"></a>

# Hyperparameter Search

Tree depth, leaf size and learning rate are hyperparameters set before a fit. GridSearchCV evaluates each combination on the same expanding folds (Scikit-learn developers, n.d.-a). Each fold has equal weight in the mean absolute error (MAE). The implementation maximizes negative MAE, so the reported errors reverse its sign.

The forest uses 200 trees. The search crosses depths of 3 and 5, minimum leaf sizes of 2 and 8, and feature fractions of 0.5 and 1.0. Histogram boosting uses 150 iterations, a minimum of 15 samples per leaf and no early stopping. The search crosses learning rates of 0.03 and 0.05, leaf limits of 7 and 15, and L2 penalties of 0 and 1. Each family therefore requires 8 configurations × 3 folds, or 24 fits per station. The random seed is 42.

The best configuration in each family is fitted on the training block. Persistence and OLS enter validation without tuning. The lowest validation MAE determines the station winner, with ties resolved in favor of the earlier, simpler candidate. The fitted winner stays fixed for both test periods. Neither test block enters tuning, imputation or selection.

<!-- page -->

<a name="page-25"></a>

# Validation Chronology

**Table 9**

*Expanding Folds After Removing Unfinished Labels*

| Street | Fold | Train end | Score start | Score end | Train n | Score n |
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

Table 9 shows how the training sample grows across folds. Calendar durations vary because only qualified rows enter. The exact label-end timestamps and first issue timestamps are retained in folds.csv and checked in the test suite.

A training-fold MAE describes a succession of smaller training sets. Validation MAE evaluates the complete training-period fit on a later block. A model can win the internal search yet lose validation to persistence. The procedure uses separate decisions for tuning a family and selecting an operational method.

<!-- page -->

<a name="page-26"></a>

# Aram · Grid Search Results

**Figure 16**

*Aram · Sensitivity Across Temporal Folds*

![The best tree candidate has mean fold MAE 13.99 µg/m³. Vertical bars show variability across three successive periods. They are descriptive rather than confidence intervals.](figures/Aram_search.png)

The best tree candidate has mean fold MAE 13.99 µg/m³. Vertical bars show variability across three successive periods. They are descriptive rather than confidence intervals (Figure 16).

**Table 10**

*Best Training-Fold Scores by Tree Family at Aram*

| Model | CV MAE | SD | CV RMSE | CV R² |
|---|---|---|---|---|
| Histogram gradient boosting | 20.09 | 10.67 | 27.30 | -0.17 |
| Random forest | 13.99 | 10.32 | 19.80 | 0.37 |

**Histogram gradient boosting.** L2 penalty 1.0, learning rate 0.03, maximum leaves 7.

**Random forest.** maximum depth 5, feature fraction 1.0, minimum leaf size 2.

Table 10 reports the best scores. Each point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.

<!-- page -->

<a name="page-27"></a>

# Rubinyants · Grid Search Results

**Figure 17**

*Rubinyants · Sensitivity Across Temporal Folds*

![The best tree candidate has mean fold MAE 11.16 µg/m³. Vertical bars show variability across three successive periods. They are descriptive rather than confidence intervals.](figures/Rubinyants_search.png)

The best tree candidate has mean fold MAE 11.16 µg/m³. Vertical bars show variability across three successive periods. They are descriptive rather than confidence intervals (Figure 17).

**Table 11**

*Best Training-Fold Scores by Tree Family at Rubinyants*

| Model | CV MAE | SD | CV RMSE | CV R² |
|---|---|---|---|---|
| Histogram gradient boosting | 12.50 | 10.26 | 16.92 | 0.23 |
| Random forest | 11.16 | 8.62 | 15.41 | 0.39 |

**Histogram gradient boosting.** L2 penalty 1.0, learning rate 0.03, maximum leaves 15.

**Random forest.** maximum depth 5, feature fraction 1.0, minimum leaf size 2.

Table 11 reports the best scores. Each point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.

<!-- page -->

<a name="page-28"></a>

# Arshakunyats · Grid Search Results

**Figure 18**

*Arshakunyats · Sensitivity Across Temporal Folds*

![The best tree candidate has mean fold MAE 15.53 µg/m³. Vertical bars show variability across three successive periods. They are descriptive rather than confidence intervals.](figures/Arshakunyats_search.png)

The best tree candidate has mean fold MAE 15.53 µg/m³. Vertical bars show variability across three successive periods. They are descriptive rather than confidence intervals (Figure 18).

**Table 12**

*Best Training-Fold Scores by Tree Family at Arshakunyats*

| Model | CV MAE | SD | CV RMSE | CV R² |
|---|---|---|---|---|
| Histogram gradient boosting | 17.92 | 15.87 | 23.10 | -0.09 |
| Random forest | 15.53 | 13.71 | 21.01 | 0.03 |

**Histogram gradient boosting.** L2 penalty 0.0, learning rate 0.03, maximum leaves 7.

**Random forest.** maximum depth 5, feature fraction 1.0, minimum leaf size 2.

Table 12 reports the best scores. Each point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.

<!-- page -->

<a name="page-29"></a>

# Model Evaluation

Mean absolute error measures typical error magnitude in concentration units. Root mean squared error (RMSE) gives greater weight to large misses (Hyndman & Athanasopoulos, 2021). The example below uses hypothetical values.

## Errors, Residuals and Explanatory Importance

Define the signed residual $e_i=y_i-\hat y_i$. A positive residual is underprediction. MAE is $n^{-1}\sum_i |e_i|$, MSE is $n^{-1}\sum_i e_i^2$, and RMSE is $\sqrt{\mathrm{MSE}}$. With observations [10,20] and predictions [12,16], residuals are −2 and 4. MAE is 3 µg/m³, MSE is 10 (µg/m³)², and RMSE is about 3.16 µg/m³. One large miss contributes disproportionately to squared error. MAE keeps the primary selection criterion in the original units.

The coefficient of determination is $R^2=1-\sum_i e_i^2/\sum_i(y_i-\bar y)^2$. The same example gives $1-20/50=0.60$. The reference mean uses outcomes from the scored interval, so this reference is not an operational forecast. Negative scores are possible. A single observation or a constant observed series provides no informative R². Monthly and residual plots reveal errors that a single average hides. A signed mean near zero can conceal large offsets of opposite sign.

Errors have different units: MSE carries squared units while RMSE and MAE can be compared directly to a concentration. R² measures a relative fit and should not be averaged across different station samples without explaining the weights. Inspect signed residuals for systematic under- or overprediction.

<!-- page -->

<a name="page-30"></a>

# Aram · Dated Residuals

**Figure 19**

*Aram · Validation-Selected Model Diagnostics*

![Mean signed residual is 1.21 µg/m³. The largest absolute miss is 24.57 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.](figures/Aram_errors.png)

Mean signed residual is 1.21 µg/m³. The largest absolute miss is 24.57 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases (Figure 19).

**Table 13**

*Validation MAE and Historical Test Metrics at Aram*

| Model | Validation MAE | n | MAE | MSE | RMSE | R² |
|---|---|---|---|---|---|---|
| Persistence | 21.43 | 28 | 3.11 | 33.00 | 5.74 | 0.63 |
| Linear regression | 21.10 | 28 | 3.76 | 34.98 | 5.91 | 0.61 |
| Random forest | 23.05 | 28 | 2.99 | 25.08 | 5.01 | 0.72 |
| Histogram gradient boosting | 21.95 | 28 | 3.07 | 26.05 | 5.10 | 0.71 |

Only the validation MAE column of Table 13 determines selection. All other columns describe the historical test. MSE uses squared concentration units. A point below the equality line indicates underprediction.

<!-- page -->

<a name="page-31"></a>

# Rubinyants · Dated Residuals

**Figure 20**

*Rubinyants · Validation-Selected Model Diagnostics*

![Mean signed residual is 0.31 µg/m³. The largest absolute miss is 31.89 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.](figures/Rubinyants_errors.png)

Mean signed residual is 0.31 µg/m³. The largest absolute miss is 31.89 on 2026-11-28. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases (Figure 20).

**Table 14**

*Validation MAE and Historical Test Metrics at Rubinyants*

| Model | Validation MAE | n | MAE | MSE | RMSE | R² |
|---|---|---|---|---|---|---|
| Persistence | 17.31 | 46 | 3.39 | 27.78 | 5.27 | 0.75 |
| Linear regression | 16.47 | 46 | 4.29 | 36.20 | 6.02 | 0.67 |
| Random forest | 15.36 | 46 | 3.28 | 34.36 | 5.86 | 0.69 |
| Histogram gradient boosting | 15.46 | 46 | 3.74 | 52.89 | 7.27 | 0.52 |

Only the validation MAE column of Table 14 determines selection. All other columns describe the historical test. MSE uses squared concentration units. A point below the equality line indicates underprediction.

<!-- page -->

<a name="page-32"></a>

# Arshakunyats · Dated Residuals

**Figure 21**

*Arshakunyats · Validation-Selected Model Diagnostics*

![Mean signed residual is 1.83 µg/m³. The largest absolute miss is 77.77 on 2026-02-03. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases.](figures/Arshakunyats_errors.png)

Mean signed residual is 1.83 µg/m³. The largest absolute miss is 77.77 on 2026-02-03. Gaps in the line denote unscored dates. A large miss motivates reporting RMSE and individual cases (Figure 21).

**Table 15**

*Validation MAE and Historical Test Metrics at Arshakunyats*

| Model | Validation MAE | n | MAE | MSE | RMSE | R² |
|---|---|---|---|---|---|---|
| Persistence | 23.82 | 45 | 10.85 | 437.50 | 20.92 | 0.86 |
| Linear regression | 27.81 | 45 | 10.88 | 518.25 | 22.77 | 0.83 |
| Random forest | 24.53 | 45 | 16.41 | 1651.71 | 40.64 | 0.46 |
| Histogram gradient boosting | 27.67 | 45 | 17.66 | 1812.09 | 42.57 | 0.41 |

Only the validation MAE column of Table 15 determines selection. All other columns describe the historical test. MSE uses squared concentration units. A point below the equality line indicates underprediction.

<!-- page -->

<a name="page-33"></a>

# Model Comparison

**Table 16**

*Original and Revised Historical Errors on Matched Dates*

| Street | Model | Old MAE | New MAE | Old RMSE | New RMSE |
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

Table 16 compares the original and revised models on identical dates within each station. The old columns report the saved results. The new columns use the revised settings. Changes are descriptive because the historical test sets were inspected before this revision. No historical test score entered the grid or validation selection. All 12 comparisons, including losing models, are retained.

<!-- page -->

<a name="page-34"></a>

# Paired Evidence for the Baseline

The sum of per-date absolute error differences isolates the days behind the original method’s advantage or loss. In Table 17, a positive difference means the original validation winner had a larger absolute error than persistence.

**Table 17**

*Largest Daily Loss Relative to Persistence for Each Original Winner*

| Street | Date | Measured | Original estimate | Persistence | Extra error | Total excess |
|---|---|---|---|---|---|---|
| Aram | 2026-09-27 | 21.02 | 17.52 | 21.14 | 3.38 | 5.95 |
| Rubinyants | 2026-11-28 | 80.10 | 49.35 | 56.33 | 6.99 | -5.27 |
| Arshakunyats | 2026-02-02 | 281.76 | 102.26 | 212.31 | 110.04 | 206.50 |

At Aram the excess loss was spread across dates. On its highest observed historical test day the original boosting model actually reduced the baseline error. At Arshakunyats the original forest substantially underestimated the 2 February 2026 peak. One date accounts for over half of its cumulative excess error. A forest averages leaf values. Rare high outcomes can be damped. This mechanism is consistent with the forecasts, but neither a local pollution source nor a particular weather event is established.

<!-- page -->

<a name="page-35"></a>

# Aram · Performance and Cost

**Figure 22**

*Aram · Original and Current Models*

![Validation selects linear regression. Its historical test MAE is 3.76 versus 3.11 µg/m³ for persistence. The lowest test MAE belongs to the random forest. Test rank did not determine selection.](figures/Aram_performance.png)

Validation selects linear regression. Its historical test MAE is 3.76 versus 3.11 µg/m³ for persistence. The lowest test MAE belongs to the random forest. Test rank did not determine selection (Figure 22).

**Figure 23**

*Aram · Monthly Error and Computational Cost*

![The largest monthly MAE was 24.57 µg/m³ in 2026-11 on 1 scored date. The sample ranges from 1 to 15 dates per month, so monthly differences may reflect coverage.](figures/Aram_monthly_cost.png)

The largest monthly MAE was 24.57 µg/m³ in 2026-11 on 1 scored date. The sample ranges from 1 to 15 dates per month, so monthly differences may reflect coverage (Figure 23).

<!-- page -->

<a name="page-36"></a>

# Rubinyants · Performance and Cost

**Figure 24**

*Rubinyants · Original and Current Models*

![Validation selects random forest. Its historical test MAE is 3.28 versus 3.39 µg/m³ for persistence. The lowest test MAE belongs to the random forest. Test rank did not determine selection.](figures/Rubinyants_performance.png)

Validation selects random forest. Its historical test MAE is 3.28 versus 3.39 µg/m³ for persistence. The lowest test MAE belongs to the random forest. Test rank did not determine selection (Figure 24).

**Figure 25**

*Rubinyants · Monthly Error and Computational Cost*

![The largest monthly MAE was 31.89 µg/m³ in 2026-11 on 1 scored date. The sample ranges from 1 to 18 dates per month, so monthly differences may reflect coverage.](figures/Rubinyants_monthly_cost.png)

The largest monthly MAE was 31.89 µg/m³ in 2026-11 on 1 scored date. The sample ranges from 1 to 18 dates per month, so monthly differences may reflect coverage (Figure 25).

<!-- page -->

<a name="page-37"></a>

# Arshakunyats · Performance and Cost

**Figure 26**

*Arshakunyats · Original and Current Models*

![Persistence had the lowest validation and test MAE at Arshakunyats. The learned models struggled on peak days.](figures/Arshakunyats_performance.png)

Persistence had the lowest validation and test MAE at Arshakunyats. The learned models struggled on peak days (Figure 26).

**Figure 27**

*Arshakunyats · Monthly Error and Computational Cost*

![The largest monthly MAE was 32.57 µg/m³ in 2026-02 on 10 scored dates. The sample ranges from 1 to 14 dates per month, so monthly differences may reflect coverage.](figures/Arshakunyats_monthly_cost.png)

The largest monthly MAE was 32.57 µg/m³ in 2026-02 on 10 scored dates. The sample ranges from 1 to 14 dates per month, so monthly differences may reflect coverage (Figure 27).

<!-- page -->

<a name="page-38"></a>

# Best Model Selection

**Table 18**

*Validation Winners and Historical Baseline Comparison*

| Street | Selected model | Train MAE | CV MAE | Validation MAE | Test MAE | Baseline MAE |
|---|---|---|---|---|---|---|
| Aram | Linear regression | 8.37 | 16.68 | 21.10 | 3.76 | 3.11 |
| Rubinyants | Random forest | 4.21 | 11.16 | 15.36 | 3.28 | 3.39 |
| Arshakunyats | Persistence | 8.29 | 9.51 | 23.82 | 10.85 | 10.85 |

Table 18 shows why the Aram linear model was selected even though its historical test MAE is worse than persistence. Rubinyants’ forest retains a small historical MAE advantage over persistence. Read that difference against only 46 eligible dates. Arshakunyats’ more complex candidates failed to beat persistence on the selection block, so the deployed archive method simply repeats the observed cutoff mean.

Computation is a secondary consideration. Persistence requires one number, OLS one matrix–vector calculation, and tree ensembles multiple traversals. Selection remained entirely metric-based. CV values shown here average the selected configuration’s training-fold errors. For tuned configurations those folds participated in parameter selection.

<!-- page -->

<a name="page-39"></a>

# Reserved Later Evaluation

**Table 19**

*Performance on the Reserved Later Dates*

| Street | Model | n | MAE | RMSE | R² |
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

The evaluation in Table 19 reserved November 29 through December 8, 2026. These dates follow the original archive endpoint. The predeclared coverage rule sharply reduces their number. A single Arshakunyats example yields an absolute error but no meaningful R². The large errors challenge extrapolation from the earlier test results. They cannot identify which method will win over a future season.

<!-- page -->

<a name="page-40"></a>

# Model Interpretation

Each station requires a different explanation. A linear coefficient describes a conditional change in a prediction. Permutation importance estimates how much a fitted model relies on an input. Persistence can be explained directly from the cutoff measurement.

For the two tree models, the analysis shuffles each predictor eight times on validation rows and records the average increase in MAE (Scikit-learn developers, n.d.-b). Correlated inputs can substitute for one another. A shuffled combination may also be rare in the real data. These scores describe prediction behavior and cannot identify a pollution source.

Tables 20–22 show the four largest absolute OLS coefficients on their original scales. A one-unit change has a different meaning for a concentration, an hour count and a calendar indicator. Magnitudes across these scales cannot establish a universal feature ranking. The forest and boosting charts serve as comparisons where another method won.

<!-- page -->

<a name="page-41"></a>

# Aram · Linear Regression

With the other inputs fixed, a 10 µg/m³ rise in the cutoff mean increases the linear estimate by 9.34 µg/m³ before the zero floor. A 10 µg/m³ rise in the preceding day’s mean changes it by -2.91 µg/m³. The negative lag coefficient is conditional on the current mean and correlated history. The adjustment lost to persistence by 0.65 µg/m³ on historical test MAE.

**Table 20**

*Largest Absolute Linear Regression Coefficients at Aram*

| Predictor | Value |
|---|---|
| target_season_cos | 6.33 |
| missingindicator_pm25_past_7d_mean | -4.17 |
| missingindicator_pm25_lag_1d | -2.22 |
| missingindicator_pm25_lag_7d | -1.67 |

**Figure 28**

*Aram · Validation Permutation Importance*

![The largest observed increase is 12.22 µg/m³ when the cutoff mean is shuffled for the random forest. Shared information between predictors limits causal interpretation.](figures/Aram_importance.png)

The largest observed increase is 12.22 µg/m³ when the cutoff mean is shuffled for the random forest. Shared information between predictors limits causal interpretation (Figure 28).

<!-- page -->

<a name="page-42"></a>

# Rubinyants · Random Forest

Shuffling the cutoff mean increased the selected forest’s validation MAE by 15.64 µg/m³ on average (SD = 2.56). The forest therefore relies heavily on the same information used by persistence. Its historical advantage of 0.11 µg/m³ over persistence measures the much smaller gain from using the fitted ensemble on 46 test dates.

**Table 21**

*Largest Absolute Linear Regression Coefficients at Rubinyants*

| Predictor | Value |
|---|---|
| target_season_cos | 7.47 |
| missingindicator_pm25_lag_1d | -2.35 |
| missingindicator_pm25_past_7d_mean | -2.07 |
| missingindicator_pm25_lag_7d | 1.53 |

**Figure 29**

*Rubinyants · Validation Permutation Importance*

![The largest observed increase is 15.64 µg/m³ when the cutoff mean is shuffled for the random forest. Shared information between predictors limits causal interpretation.](figures/Rubinyants_importance.png)

The largest observed increase is 15.64 µg/m³ when the cutoff mean is shuffled for the random forest. Shared information between predictors limits causal interpretation (Figure 29).

<!-- page -->

<a name="page-43"></a>

# Arshakunyats · Persistence

Persistence copies the cutoff mean without fitting weights. On 2026-02-02, it predicted 212.31 µg/m³ against a measured 281.76 µg/m³, an underestimate of 69.45 µg/m³. The rule follows the latest level but cannot anticipate a sudden increase. Its historical RMSE of 20.92 µg/m³ reflects the influence of large misses.

**Table 22**

*Largest Absolute Linear Regression Coefficients at Arshakunyats*

| Predictor | Value |
|---|---|
| target_season_cos | 6.65 |
| target_is_weekend | -2.46 |
| missingindicator_pm25_lag_2d | -1.79 |
| missingindicator_pm25_lag_1d | -1.51 |

**Figure 30**

*Arshakunyats · Validation Permutation Importance*

![The largest observed increase is 18.07 µg/m³ when the cutoff mean is shuffled for the random forest. Shared information between predictors limits causal interpretation.](figures/Arshakunyats_importance.png)

The largest observed increase is 18.07 µg/m³ when the cutoff mean is shuffled for the random forest. Shared information between predictors limits causal interpretation (Figure 30).

<!-- page -->

<a name="page-44"></a>

# System Architecture and Assistant

The Flask controller resolves a whitelisted station ID to its report, estimator and observations. The station ID and sensor identity are checked when loading current results and making a live prediction. A shared calendar feature function serves the research and live paths.

On AWS EC2, Nginx serves the Flask dashboard over HTTPS. A separate updater checks OpenAQ hourly and stores observations in SQLite. Gemma 3n E2B runs through a private Ollama service. AirScope supplies station-specific evidence and checks generated answers. The dashboard remains available if the assistant is offline. General educational material on particulates comes from the U.S. Environmental Protection Agency (2026). Station forecasts cannot determine individual health effects.

**Figure 31**

*Aram Dashboard*

![Local dashboard capture for Aram Street. Historical comparisons remain available without an API key.](figures/site-2960639.png)

Local dashboard capture for Aram Street. Historical comparisons remain available without an API key (Figure 31).

<!-- page -->

<a name="page-45"></a>

# Conclusions

A chronological evaluation changes the question from how closely a model fits observed history to how well it estimates a later covered date. In this sample, forecasts from the selected Aram linear model were less accurate on original test MAE than persistence. The Rubinyants forest had a small advantage. At Arshakunyats, persistence was the validation-selected method. These outcomes support station-specific comparison and routine reporting of negative results.

Table 23 compares the original winners with the revised selections. The data audit reconstructed hourly and daily coverage before selecting examples. It found substantial incomplete-day losses despite a continuous extraction calendar. An apparent abundance of raw readings did not imply a large independent test set. The application communicates the model, observation, date and historical evaluation separately.

**Table 23**

*Original and Revised Winners With Historical and Later MAE*

| Street | Original | Original MAE | Selected model | Test MAE | Later n | Later MAE |
|---|---|---|---|---|---|---|
| Aram | Histogram gradient boosting | 3.32 | Linear regression | 3.76 | 3 | 47.93 |
| Rubinyants | Random forest | 3.28 | Random forest | 3.28 | 3 | 17.99 |
| Arshakunyats | Random forest | 15.44 | Persistence | 10.85 | 1 | 70.15 |

<!-- page -->

<a name="page-46"></a>

# Limitations

The archive identifies measurement periods. It does not identify the first time each value was available through OpenAQ. The historical study is consequently an issue-time reconstruction. A live forecast requires a verified pre-cutoff snapshot. The scheduler can miss a snapshot when the API is unavailable or a station reports too few hours.

A daily mean accepts 18 of 24 hourly intervals. The missing six can be systematically different. Removing unobserved targets avoids invented ground truth, but it makes accuracy conditional on coverage. The three instruments sample particular streets. Outdoor concentrations at one location cannot establish an individual’s exposure, the cause of an episode or citywide conditions.

The original historical tests were inspected before this study. Re-evaluation on those dates supports paired comparison, with limited independence. The subsequently reserved interval has only three eligible dates at Aram, three at Rubinyants and one at Arshakunyats. They are too few for a stable ranking or a calibrated interval. Missing coverage and season changes can confound apparent shifts. Three expanding folds also provide a coarse estimate of score variability.

Validation permutation importance and regression coefficients describe fitted associations. Different correlated features can substitute for each other. Selected linear and tree methods have different extrapolation behavior. No aligned historical issue-time meteorological forecasts entered the evaluation. A future study could pre-register incremental features and add weather forecasts archived with their release times.

Gemma is an explanation interface. It has no independent pollution sensor or calibrated forecast distribution. Numeric results should be traced to the server’s records. The EC2 dashboard was verified over HTTPS on 17 December 2026. It used the delayed OpenAQ archive. Live next-day forecasts require an API key and sufficient observations received before the cutoff.

OpenAQ (n.d.-a) may revise archive files after publication. Checksums identify the versions used here.

<!-- page -->

<a name="page-47"></a>

# Future Work

The first priority is a prospective archive: collect each station response before cutoff, log the forecast with its model version, and score it once a quality-qualified outcome arrives. Keep unsuccessful forecast attempts so coverage can be measured jointly with accuracy.

Next pre-register a longer later evaluation window before choosing any new model. Report the count of eligible forecasts, the fraction of attempted forecasts, both error metrics and paired date-level differences relative to persistence. A longer sample could support season-specific reliability or a calibrated interval with a distinct calibration block.

Finally test archived weather forecasts with provider issue timestamps. Compare the same station/date rows with and without meteorological features. Evaluate additional rolling dispersion and trend features using the same purged training folds before future lock-in. A pooled model with station indicators is another candidate, provided training and validation preserve time across stations.

The deployed updater checks the delayed archive hourly. A prospective study should monitor missed issue times, API delays, sensor outages and forecast accuracy across seasons.

<!-- page -->

<a name="page-48"></a>

# References

Avetisyan, V. (n.d.). *Algorithms and programming systems (machine learning)* [Course syllabus]. French University in Armenia. [https://docs.google.com/document/d/1CzyezFicBBHlFNHlYIwbHiEbsxnAF-sL2TN5iO2_VK8/edit](https://docs.google.com/document/d/1CzyezFicBBHlFNHlYIwbHiEbsxnAF-sL2TN5iO2_VK8/edit)

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)

Clarity. (n.d.-a). *27/3 Arshakunyats Street, Yerevan* [Data set]. OpenAQ. Retrieved December 9, 2026, from [https://explore.openaq.org/locations/2960645](https://explore.openaq.org/locations/2960645)

Clarity. (n.d.-b). *27/16 Rubinyants Street, Yerevan* [Data set]. OpenAQ. Retrieved December 9, 2026, from [https://explore.openaq.org/locations/2960665](https://explore.openaq.org/locations/2960665)

Clarity. (n.d.-c). *32 Aram Street, Yerevan* [Data set]. OpenAQ. Retrieved December 9, 2026, from [https://explore.openaq.org/locations/2960639](https://explore.openaq.org/locations/2960639)

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. [https://doi.org/10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. [https://otexts.com/fpp3/](https://otexts.com/fpp3/)

OpenAQ. (n.d.-a). *About Open Data on AWS*. [https://docs.openaq.org/aws/about](https://docs.openaq.org/aws/about)

OpenAQ. (n.d.-b). *Measurements*. [https://docs.openaq.org/resources/measurements](https://docs.openaq.org/resources/measurements)

Scikit-learn developers. (n.d.-a). *GridSearchCV*. [https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)

Scikit-learn developers. (n.d.-b). *Permutation feature importance*. [https://scikit-learn.org/stable/modules/permutation_importance.html](https://scikit-learn.org/stable/modules/permutation_importance.html)

U.S. Environmental Protection Agency. (2026, December 17). *Health and environmental effects of particulate matter (PM)*. [https://www.epa.gov/pm-pollution/health-and-environmental-effects-particulate-matter-pm](https://www.epa.gov/pm-pollution/health-and-environmental-effects-particulate-matter-pm)

<!-- page -->

<a name="page-49"></a>

# Appendix A · Reproducibility

[Open the MVP](https://51.21.135.235/) · [Google Colab](https://colab.research.google.com/drive/1WpW6nMddNU3F8nd_4choV0iU65GH6FY_) · [Colab ZIP](https://github.com/aramegevorgyan/AirScope/raw/refs/heads/app/colab/AirScope_project.zip) · [Source code](https://github.com/aramegevorgyan/AirScope/tree/app)

The demonstration requires a running EC2 instance. To reproduce the study in Colab, download the ZIP, open the notebook, choose **Runtime → Run all** and upload the ZIP unchanged. Enable **retrain** for the full experiment. The default shows saved results.

Use the AirScope repository root as the working directory. The reference run used the existing Python 3.14 environment on Linux. Dependencies for the notebook workflow are pinned in requirements.txt. Inside a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 main.ipynb
python -m unittest discover -s tests -v
```


Use archive mode in main.ipynb. The controller runs notebooks 01–09 in fresh kernels. Set refresh_data=True to rebuild the Aram database. The other two streets use their own archive files. Notebook 08 selects each winner before later scoring. Notebook 09 exports tables and plots. Model training uses seed 42 and one worker. Ollama is optional for the analysis.

Run `python docs/academic_report/build_report.py --pdf` after the exports to typeset the report with Chromium and Poppler’s pdfinfo. The EC2 web app, updater and private Ollama service run separately in Docker.

<!-- page -->

<a name="page-50"></a>

# Appendix B · Evidence Directory

Arame Gevorgyan · 202405007 · UFAR IMA Year 3 · 2026–2027

The per-date records allow an independent audit. Start with selection.csv, find the selected station and split in predictions.csv, and recalculate absolute and squared differences from measured_ug_m3. Compare those values with scores.csv. Follow folds.csv back to forecast_features for the chronology.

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
