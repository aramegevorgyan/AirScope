# Limitations

The archive identifies measurement periods. It does not identify the first time each value was available through OpenAQ. The historical study is consequently an issue-time reconstruction. A live forecast requires a verified pre-cutoff snapshot. The scheduler can miss a snapshot when the API is unavailable or a station reports too few hours.

A daily mean accepts 18 of 24 hourly intervals. The missing six can be systematically different. Removing unobserved targets avoids invented ground truth, but it makes accuracy conditional on coverage. The three instruments sample particular streets. Outdoor concentrations at one location cannot establish an individual’s exposure, the cause of an episode or citywide conditions.

The original historical tests were inspected before this study. Re-evaluation on those dates supports paired comparison, with limited independence. The subsequently reserved interval has only three eligible dates at Aram, three at Rubinyants and one at Arshakunyats. They are too few for a stable ranking or a calibrated interval. Missing coverage and season changes can confound apparent shifts. Three expanding folds also provide a coarse estimate of score variability.

Validation permutation importance and regression coefficients describe fitted associations. Different correlated features can substitute for each other. Selected linear and tree methods have different extrapolation behavior. No aligned historical issue-time meteorological forecasts entered the evaluation. A future study could pre-register incremental features and add weather forecasts archived with their release times.

Gemma is an explanation interface. It has no independent pollution sensor or calibrated forecast distribution. Numeric results should be traced to the server’s records. The EC2 dashboard was verified over HTTPS on 17 December 2026. It used the delayed OpenAQ archive. Live next-day forecasts require an API key and sufficient observations received before the cutoff.

OpenAQ explains that its daily archive objects are published after the measurement day and may be patched. The frozen ZIP checksums identify the precise source version used here. Requests made after 23:00 cannot certify what the API had returned earlier that night. No authenticated live OpenAQ request was exercised in the final verification environment.
