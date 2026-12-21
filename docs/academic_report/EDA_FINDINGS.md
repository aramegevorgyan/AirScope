# Exploratory findings

![The median is 20.50 µg/m³ and the mean is 34.73. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Aram_distribution.png)

The median is 20.50 µg/m³ and the mean is 34.73. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

![443 of 853 calendar days qualify. The largest daily mean was 227.95 µg/m³ on 2026-02-01. The blank intervals restrict both training and evaluation.](figures/Aram_coverage.png)

443 of 853 calendar days qualify. The largest daily mean was 227.95 µg/m³ on 2026-02-01. The blank intervals restrict both training and evaluation.

![The largest hourly average occurs at 21:00 local time. The monthly means range from 13.06 to 78.49 µg/m³. Calendar patterns depend on coverage.](figures/Aram_calendar.png)

The largest hourly average occurs at 21:00 local time. The monthly means range from 13.06 to 78.49 µg/m³. Calendar patterns depend on coverage.

![Pearson correlation with the target is 0.71 for the one-day issue-relative lag and 0.42 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.](figures/Aram_lags.png)

Pearson correlation with the target is 0.71 for the one-day issue-relative lag and 0.42 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.

![At a one-day calendar displacement the measured series has autocorrelation 0.88. The cutoff mean and target have r=0.85. This motivates testing persistence alongside the learned models.](figures/Aram_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.88. The cutoff mean and target have r=0.85. This motivates testing persistence alongside the learned models.

![The median is 16.95 µg/m³ and the mean is 29.56. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Rubinyants_distribution.png)

The median is 16.95 µg/m³ and the mean is 29.56. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

![451 of 853 calendar days qualify. The largest daily mean was 202.79 µg/m³ on 2026-01-31. The blank intervals restrict both training and evaluation.](figures/Rubinyants_coverage.png)

451 of 853 calendar days qualify. The largest daily mean was 202.79 µg/m³ on 2026-01-31. The blank intervals restrict both training and evaluation.

![The largest hourly average occurs at 19:00 local time. The monthly means range from 11.05 to 60.57 µg/m³. Calendar patterns depend on coverage.](figures/Rubinyants_calendar.png)

The largest hourly average occurs at 19:00 local time. The monthly means range from 11.05 to 60.57 µg/m³. Calendar patterns depend on coverage.

![Pearson correlation with the target is 0.71 for the one-day issue-relative lag and 0.35 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.](figures/Rubinyants_lags.png)

Pearson correlation with the target is 0.71 for the one-day issue-relative lag and 0.35 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.

![At a one-day calendar displacement the measured series has autocorrelation 0.87. The cutoff mean and target have r=0.86. This motivates testing persistence alongside the learned models.](figures/Rubinyants_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.87. The cutoff mean and target have r=0.86. This motivates testing persistence alongside the learned models.

![The median is 20.35 µg/m³ and the mean is 37.54. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.](figures/Arshakunyats_distribution.png)

The median is 20.35 µg/m³ and the mean is 37.54. 37 days cross a Tukey fence. Retaining those measured days makes RMSE informative about large misses.

![452 of 853 calendar days qualify. The largest daily mean was 281.76 µg/m³ on 2026-02-02. The blank intervals restrict both training and evaluation.](figures/Arshakunyats_coverage.png)

452 of 853 calendar days qualify. The largest daily mean was 281.76 µg/m³ on 2026-02-02. The blank intervals restrict both training and evaluation.

![The largest hourly average occurs at 21:00 local time. The monthly means range from 11.85 to 83.06 µg/m³. Calendar patterns depend on coverage.](figures/Arshakunyats_calendar.png)

The largest hourly average occurs at 21:00 local time. The monthly means range from 11.85 to 83.06 µg/m³. Calendar patterns depend on coverage.

![Pearson correlation with the target is 0.76 for the one-day issue-relative lag and 0.50 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.](figures/Arshakunyats_lags.png)

Pearson correlation with the target is 0.76 for the one-day issue-relative lag and 0.50 for the seven-day lag. Correlations use complete pairs; the nearest input is the partial issue day.

![At a one-day calendar displacement the measured series has autocorrelation 0.90. The cutoff mean and target have r=0.89. This motivates testing persistence alongside the learned models.](figures/Arshakunyats_correlations.png)

At a one-day calendar displacement the measured series has autocorrelation 0.90. The cutoff mean and target have r=0.89. This motivates testing persistence alongside the learned models.

![All three have qualifying observations on 372 common dates. Shared-date medians (µg/m³): Aram 21.19, Rubinyants 17.57, Arshakunyats 21.65. A difference in concentrations does not measure forecast error.](figures/shared_dates.png)

All three have qualifying observations on 372 common dates. Shared-date medians (µg/m³): Aram 21.19, Rubinyants 17.57, Arshakunyats 21.65. A difference in concentrations does not measure forecast error.
