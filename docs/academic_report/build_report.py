"""Assemble the academic report from executed notebook exports. Run from any directory."""
import argparse
from pathlib import Path
import hashlib
import html
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from contextlib import closing
import pandas as pd
import mistune

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
TABLES = ROOT / "tables"
FIG = ROOT / "figures"


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def markdown(frame, columns=None):
    rows = frame if columns is None else frame[columns]
    def cell(v):
        if pd.isna(v):
            return "—"
        return (f"{v:.2f}" if isinstance(v, float) else str(v)).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, rows.columns)) + " |", "|" + "---|"*len(rows.columns)]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows.itertuples(index=False,name=None))
    return "\n".join(lines)


def write(name, content):
    (ROOT / (name+".md")).write_text(content.strip()+"\n",encoding="utf-8")


def source(name):
    return (ROOT/(name+".md")).read_text().strip()


def image(code, caption=""):
    return f"![{caption or code}](figures/{code}.png)\n\n{caption}"


def dictionaries():
    meanings = {
        "location_id":"OpenAQ location ID, categorical identifier","sensor_id":"OpenAQ instrument parameter stream, categorical ID",
        "parameter_id":"OpenAQ PM₂.₅ parameter ID (2)","station":"Human-readable station name","timezone":"IANA time zone",
        "units":"Measurement unit (µg/m³)","provider":"Measurement attribution","license":"Recorded data license",
        "source_url":"OpenAQ source locator","start_local_date":"First included local calendar day","end_local_date_inclusive":"Last included day",
        "imported_at_utc":"Import timestamp, UTC","snapshot_kind":"Source mode","period_end_utc":"Exclusive end of source period",
        "value":"Source concentration before numeric validation","source_file":"Original source member name",
        "hour_start_utc":"Start of aggregated hour in UTC","local_date":"Yerevan calendar date","local_hour":"Hour beginning, 0–23",
        "pm25_ug_m3":"Mean of retained records in an hourly bin","supporting_records":"Source records in hourly bin",
        "valid_hours":"Count of measured hourly bins","pm25_daily_ug_m3":"Daily mean if ≥18 measured hours",
        "valid_hours_through_22":"Measured hours starting before 22:00","pm25_through_22_ug_m3":"Cutoff mean if ≥17 eligible hours",
        "issue_date":"Local issue day t","issue_time":"23:00 local on issue date","target_date":"Next local calendar day",
        "target_period_end":"Midnight after the target day","split":"Chronological train, validation or historical test role",
        "target_pm25_ug_m3":"Continuous measured mean for t+1","predictor":"Ordered feature name"}
    features=[
        ("persistence_ug_m3","Mean of eligible issue-day hours","Clarity hourly","Intervals ended by 22:00; ≥17 hours","Current level and baseline","Coverage can omit high hours"),
        ("hours_through_22","Count of observed eligible hours","Clarity hourly","At snapshot","Input completeness","Count does not reveal which hours are absent"),
        *[(f"pm25_lag_{k}d",f"Daily mean on t−{k}","Clarity daily","Prior midnight","Recent history","Null below 18 hours") for k in (1,2,7)],
        ("pm25_past_7d_mean","Mean of available daily means on t−7 through t−1","Clarity daily","Prior midnight; ≥3 valid days","Smooth background","Unequal contributing dates"),
        ("valid_days_past_7d","Number of qualifying dates among t−7,…,t−1","Clarity daily","Prior midnight","Window support","Coverage may change seasonally"),
        ("target_season_sin","sin(2π(j−1)/N), target ordinal j, year length N","Calendar","Known at issue","Annual periodicity","Smooth fixed annual cycle"),
        ("target_season_cos","cos(2π(j−1)/N)","Calendar","Known at issue","Complementary phase","Phase is not weather"),
        ("target_is_weekend","1 if target weekday is Saturday/Sunday, else 0","Calendar","Known at issue","Day type","No holiday/event calendar")]
    feature=pd.DataFrame(features,columns=["name","definition","source","availability","purpose","limitation"])
    feature.to_csv(TABLES/"feature_dictionary.csv",index=False)
    meanings.update(dict(feature[["name","definition"]].to_numpy()))
    rows=[]
    for path in sorted((REPO/"data").rglob("*.sqlite3")):
        with closing(sqlite3.connect(f"file:{path}?mode=ro",uri=True)) as db:
            for name, in db.execute("select name from sqlite_master where type='table'"):
                count=db.execute(f"select count(*) from {name}").fetchone()[0]
                for _,column,kind,*_ in db.execute(f"pragma table_info({name})"):
                    rows.append([str(path.relative_to(REPO)),name,count,column,kind,meanings[column]])
    fields={"location_id":"Station OpenAQ ID","sensors_id":"Sensor OpenAQ ID","sensor_id":"Alternate source spelling of sensor ID",
            "location":"Provider station label","datetime":"Offset-bearing source period end","lat":"Latitude in degrees",
            "lon":"Longitude in degrees","parameter":"Parameter short name; pm25 retained","units":"Provider unit","value":"Concentration before validation"}
    for k,v in fields.items():
        rows.append(["data/raw/<id>.zip","CSV member",None,k,"CSV text",v])
    schema=pd.DataFrame(rows,columns=["file","table","rows","column","storage_type","meaning"])
    schema.to_csv(TABLES/"data_dictionary.csv",index=False)
    return feature,schema


def build():
    feature,schema=dictionaries()
    q=table("quality"); desc=table("station_statistics");sel=table("selection");sc=table("scores")
    periods=table("periods");folds=table("folds");grid=table("grid_search")
    comparison=table("original_vs_tuned");cases=table("extreme_cases");perm=table("permutation")
    preds=table("predictions");weights=table("model_weights")
    fi=pd.concat([table("eda_figures"),table("evaluation_figures")],ignore_index=True)
    figures=fi.set_index("figure")
    def chart(code):
        return image(code,figures.loc[code,"interpretation"])
    extra=[("pipeline","Raw-to-evaluation workflow","Graphviz","Arrows follow dependencies and target availability."),
           ("architecture","Application and inference services","Graphviz","Flask routes station requests to saved artifacts or Ollama.")]
    for sid,st in ((2960639,"Aram"),(2960665,"Rubinyants"),(2960645,"Arshakunyats")):
        if (FIG/f"site-{sid}.png").exists():extra.append((f"site-{sid}",f"{st} dashboard","Local Chromium","Rendered from Flask with the indicated street selected."))
    all_fig=pd.concat([fi,pd.DataFrame(extra,columns=fi.columns)],ignore_index=True)
    all_fig.to_csv(TABLES/"figure_index.csv",index=False)
    write("FIGURE_INDEX","# Figure index\n\n"+"\n\n".join(f"- [{r.title}](figures/{r.figure}.png) · {r.notebook}. {r.interpretation}" for r in all_fig.itertuples()))
    gridbest=grid.sort_values(["street","model","rank_test_mae"],kind="stable").groupby(["street","model"],as_index=False).head(1).copy()
    gridbest["CV MAE"]=-gridbest.mean_test_mae
    gridbest["settings"]=gridbest.params.str.replace("randomforestregressor__","",regex=False)
    gridbest["SD"]=gridbest.std_test_mae
    gridbest["CV RMSE"]=-gridbest.mean_test_rmse
    gridbest["CV R²"]=gridbest.mean_test_r2
    gridbest[["street","model","settings","CV MAE","SD","CV RMSE","CV R²"]].to_csv(TABLES/"best_grid.csv",index=False)
    credit = ("**Individual machine learning project** · French University in Armenia (UFAR)\n\n"
              "Faculty of IMA · Year 3 · Academic year 2026–2027\n\n"
              "**Student** Arame Gevorgyan · 202405007 · **Supervisor** Varazdat Avetisyan")
    resources = ("[Open the MVP](https://51.21.135.235/) · "
                 "[Google Colab](https://colab.research.google.com/drive/1WpW6nMddNU3F8nd_4choV0iU65GH6FY_) · "
                 "[Colab ZIP](https://github.com/aramegevorgyan/AirScope/raw/refs/heads/app/colab/AirScope_project.zip) · "
                 "[Source code](https://github.com/aramegevorgyan/AirScope/tree/app)")
    project=("AirScope forecasts the next day’s average PM₂.₅ concentration at three Clarity monitoring stations in Yerevan. "
        "At 23:00 local time the task is to issue one point forecast per eligible station. The prediction target requires at least 18 measured hours. "
        "The research question is whether earlier pollution measurements and deterministic calendar features improve on repeating the current-day mean. "
        "The selected forecasting method produces the estimate. Gemma explains the results using saved evidence.")
    write("PROJECT_DESCRIPTION","# AirScope\n\n"+credit+"\n\n"+resources+"\n\n"+project)
    write("DATASET_STATISTICS","# Dataset statistics\n\nHistorical window, 29 July 2024 through 28 November 2026; units µg/m³. Variance is in squared units.\n\n"+markdown(desc)+"\n\n"+markdown(q)+
        "\n\nRaw examples before filtering\n\n"+markdown(table("source_samples"))+"\n\n## Storage and predictors\n\n"+markdown(feature)+
        "\n\n[Full column definitions, declared SQL types, table dimensions and raw fields](tables/data_dictionary.csv). Daily gaps are enumerated in [daily_gaps.csv](tables/daily_gaps.csv). Temporal fields are dates or instants, identifiers and split roles are categorical, the outcome and concentrations are numeric.")
    write("EDA_FINDINGS","# Exploratory findings\n\n"+"\n\n".join(chart(r.figure) for r in table("eda_figures").itertuples()))
    write("GRID_SEARCH_RESULTS","# Temporal Grid Search\n\n"+source("PROTOCOL")+"\n\n"+markdown(gridbest[["street","model","settings","CV MAE","SD","CV RMSE","CV R²"]])+
        "\n\n## Expanding folds\n\n"+markdown(folds)+"\n\nThe score columns in grid_search.csv use scikit-learn’s maximization convention. Negate the MAE and RMSE columns for error units. Equal fold weights give each scored period one vote. For irregular dates, equal row counts span different calendar durations. The CV metrics for tuned winners reuse the search folds and are subject to selection optimism.")
    write("MODEL_COMPARISON","# Forecasting results\n\n"+markdown(sel)+"\n\n## Matched historical comparisons\n\n"+markdown(comparison)+
        "\n\nNegative new_minus_baseline indicates lower historical MAE than persistence. All four candidates at a station share evaluation dates. [All splits, errors and R²](tables/scores.csv).\n\n## Event evidence\n\n"+markdown(cases))
    pages=[]
    def add(title,content):
        pages.append((title,content))
    def block(frame,cols):
        return markdown(frame[cols])
    add("AirScope", "**Explainable next-day PM₂.₅ forecasting in Yerevan**\n\n"+credit+
        "\n\n"+resources+"\n\n### Abstract\n\n"+project+
        "\n\nWe compared four methods using three expanding training folds and a separate chronological validation period. "
        "Validation MAE selected linear regression at Aram, random forest at Rubinyants and persistence at Arshakunyats. "
        "Their mean absolute errors on the original test dates were 3.76, 3.28 and 10.85 µg/m³, respectively. "
        "Only the Rubinyants forest improved on persistence in the historical test. "
        "The later evaluation had just seven eligible station-date observations, too few to establish a reliable ranking."
        "\n\n### Reproduce the study\n\nDownload the Colab ZIP above, open Google Colab, choose **Runtime → Run all** and upload the compressed file when prompted. "
        "Enable **retrain** to repeat the study. The default run displays the saved results.")
    add("Contents","")
    add("1. Introduction",project+"\n\nA street-level average is useful because it can be paired with a named instrument and a subsequent outcome. A model can therefore be challenged with a concrete question: how far was its estimate from the measured mean on each eligible date? A citywide label would pool different instruments and could hide local failures.\n\nThe forecasting study, the dashboard and the explanatory assistant have different roles. The study determines which method to use. The dashboard serves its saved evidence. Gemma helps a user interpret a result or a comparison. Measurement, prediction and explanation remain traceable to different sources.\n\n"+image("pipeline","The daily target is constructed before chronological evaluation; actual availability at issue time is a separate operational constraint."))
    add("2. Problem statement and 3. Objectives","Let t denote the local issue date. The task is to estimate the observed daily mean on date t+1, in µg/m³, for the same station. Forecast eligibility depends on coverage at issue time; evaluation eligibility also requires a later measured outcome. No region-wide exposure or individual health outcome is modeled.\n\n**Objectives.** Establish source identity and coverage, construct issue-time features, compare four methods against persistence, select and explain a station-specific winner, and reproduce the experiment from local files. The website must distinguish live and historical states.\n\n**Success criteria.** Every training label must finish before the next validation forecast cutoff. Each method in a station comparison must use the same dates. An improvement must be quantified against a named baseline on a named split. A missing target cannot become a synthetic observation.\n\n"+image("architecture","The fitted forecasting estimator is independent of the local explanation service."))
    add("4. Data sources","Clarity supplied PM₂.₅ records distributed by OpenAQ. The original archive was the source for the fixed historical comparison. The new raw ZIP mirrors preserve daily CSV.gz members and their source names independently of derived databases. All analyses identify both location and sensor; a street label alone is insufficient provenance.\n\n"+block(desc,["street","location_id","sensor_id","first_hour","last_hour"])+
        "\n\nThe displayed first and last hours describe the historical extraction window. Later source files were kept under a separate evaluation protocol. Authenticated v3 can supply precomputed hourly values. Those values and archive source records involve different aggregation stages. The two paths have separate modes and are not silently pooled.\n\nThe public archive supplies measurement periods. A recorded interval end is evidence about when pollution was measured. Actual arrival time in the API is unavailable for retrospective records. The live path therefore uses a timestamped snapshot received before issue.")
    add("5. Dataset description","The raw unit of observation is one source record for a pollutant stream. A model example is an issue-date/target-date pair. Multiple source readings can form a single hourly mean, multiple hours can form one daily outcome, and a qualifying daily target can still be ineligible if the previous day lacks the partial-day input.\n\n"+block(q,["street","matched_rows","valid_hours","complete_days","incomplete_days","zero_days"])+
        "\n\n**Observed source examples.** These are actual archive rows. Offset-bearing timestamps are converted to the same local calendar before aggregation.\n\n"+block(table("source_samples").groupby("street").head(1),["street","timestamp","units","value"])+
        "\n\nTemporal fields identify the hour, issue day and target day. Categorical fields identify sensor, station and split. Numerical fields describe concentrations, coverage and encoded calendar phase. All SQL columns, declared types and table dimensions appear in the machine-readable data dictionary.")
    add("6. Data preprocessing","Read a source timestamp as offset-aware and reject invalid timestamps. Group strictly within the instrument and unit. Parse finite concentrations, reject negative values and collapse identical timestamp/value records. If valid values disagree at one timestamp, exclude that timestamp. A conflict provides no defensible value to retain. Equal-valued readings at different times remain distinct.\n\n"+block(q,["street","invalid_timestamps","wrong_units","negative","nonfinite","exact_duplicates","conflict_rows","retained_records"])+
        "\n\nThe historical extraction has no detected violations in these fields among matched sensor records. Its principal defect is incomplete coverage. A threshold flags unusual levels for inspection, with valid high values retained. Hourly coverage is aggregated before daily averages so densely sampled hours have equal weight. An interval ending exactly at midnight belongs to the previous day.\n\nFilling a target would turn an assumption into the grading reference. Retain missing targets and exclude them from scoring. Median imputation of optional model inputs occurs inside the training pipeline; missingness indicators retain evidence of gaps. Histogram boosting handles missing inputs internally.")
    add("6.1 Feature construction",block(feature,["name","definition","availability"])+
        "\n\nThe full dictionary adds source, purpose and limitations. Calendar terms require no external forecast. Fitting separate stations eliminates the need to encode station labels. No distance-based algorithm or coefficient penalty is used, so standardization is unnecessary here. Linear coefficients must be read in their original units.\n\nSeven-day extrema, dispersion and change can encode episode dynamics but are sensitive to sparse windows and correlated with the weekly mean. The confirmatory comparison retains the ten prespecified predictors. A separately labeled training-fold sensitivity comparison addresses extra rolling features without changing the frozen selection rule.")
    add("7. Exploratory data analysis",block(desc,["street","n","mean","median","std","q1","q3","skew","tukey_flags"])+
        "\n\n"+chart("shared_dates")+"\n\nA joint-date comparison controls the calendar support; the marginal descriptive table uses each street’s own qualifying days. Both summaries are informative but answer different questions. A station’s pollution variability is distinct from its model accuracy.")
    for street in sel.street:
        row=desc[desc.street==street].iloc[0]
        add(f"7.1 {street} · concentration and coverage",chart(street+"_distribution")+"\n\n"+chart(street+"_coverage")+
            f"\n\nThe sample variance is {row.variance:.2f} (µg/m³)², the interquartile range is {row.iqr:.2f} µg/m³ and the full observed range is {row.minimum:.2f}–{row.maximum:.2f} µg/m³. These statistics concern qualifying daily means.")
        add(f"7.2 {street} · temporal structure",chart(street+"_calendar")+"\n\n"+chart(street+"_correlations")+
            "\n\nThe weekday profile groups measured daily means; the hour profile groups measured hourly bins. A change in which dates had coverage can change both. Spearman correlations in the companion table measure monotone rather than strictly linear association.")
    mathparts=source("MATHEMATICAL_FOUNDATIONS").split("\n## ")[1:]
    add("8. Machine-learning methodology","## "+mathparts[0]+"\n\n## "+mathparts[1])
    add("8.1 Model families","## "+mathparts[2]+"\n\n## "+mathparts[3])
    add("8.2 Boosting and generalization","## "+mathparts[4]+"\n\n## "+mathparts[5])
    add("9. Model development","The original four-method comparison is preserved. The revised experiment permits independent tuning of both tree families while including the inexpensive persistence and OLS alternatives at final validation. Complexity is justified only by predictive performance. Negative predictions from learned regressors are floored at zero at scoring and inference.\n\n"+block(periods[periods.split!="later"],["street","split","n","first","last","features"])+
        "\n\nAram uses fixed calendar boundaries. For the additional streets the original chronological sample boundaries are near 70% and 85% of eligible rows. The study preserves these assignments for a paired historical comparison. Dates immediately affected by unfinished labels are purged. Unequal coverage determines actual scored counts.")
    add("9.1 Hyperparameter search","## "+mathparts[6]+"\n\n"+source("PROTOCOL").split("\n\n",1)[1]+"\n\nThe random forest explores depth, leaf sample size and available-feature fraction at 200 trees. Boosting explores learning rate, leaf count and L2 at 150 iterations. A small grid is adequate for demonstrating fold sensitivity on a few hundred examples. More candidates increase compute and selection uncertainty.")
    add("9.2 Validation chronology",block(folds,["street","fold","train_last","score_first","score_last","train_n","score_n"])+
        "\n\nThe training sample count increases from fold to fold. Calendar durations vary because only qualified rows enter. The exact label-end timestamps and first issue timestamps are retained in folds.csv and checked in the test suite.\n\nA training-fold MAE describes a succession of smaller training sets. Validation MAE evaluates the complete training-period fit on a later block. A model can win the internal search yet lose validation to persistence. The procedure uses separate decisions for tuning a family and selecting an operational method.")
    for street in sel.street:
        g=gridbest[gridbest.street==street]
        add(f"9.3 {street} · Grid Search results",chart(street+"_search")+"\n\n"+block(g,["model","CV MAE","SD","CV RMSE","CV R²"])+
            "\n\n"+"\n\n".join(f"**{r.model}.** {r.settings}" for r in g.itertuples())+
            "\n\nEach point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.")
    add("10. Model evaluation","## "+mathparts[7].split("\n\nPermutation importance")[0]+"\n\nErrors have different units: MSE carries squared units while RMSE and MAE can be compared directly to a concentration. R² measures a relative fit and should not be averaged across different station samples without explaining the weights. Inspect signed residuals for systematic under- or overprediction.")
    for street in sel.street:
        a=sc.query("street==@street and split=='test'")
        add(f"10.1 {street} · dated residuals",chart(street+"_errors")+"\n\n"+chart(street+"_performance")+"\n\n"+block(a,["model","n","mae","mse","rmse","r2"])+
            "\n\nA scatter point below the equality line indicates a forecast below its associated observation. The time series preserves gaps so a line does not imply daily observations across a long outage.")
    add("11. Model comparison",block(comparison,["street","model","old_mae","new_mae","old_rmse","new_rmse"])+
        "\n\nThe historical column comes from the originally saved reports. The current column uses the same dates per station and the newly selected parameterization for each family. Changes are descriptive because the historical test sets were inspected before this revision. No historical test score entered the grid or validation selection. All 12 comparisons, including losing models, are retained.")
    add("11.1 Paired evidence for the baseline","The sum of per-date absolute error differences isolates the days behind the original method’s advantage or loss. A positive difference means the original validation winner had a larger absolute error than persistence.\n\n"+
        block(cases[cases["case"]=="largest original disadvantage"],["street","date","measured","original_forecast","persistence","original_minus_baseline_abs_error","sum_original_minus_baseline"])+
        "\n\nAt Aram the excess loss was spread across dates. On its highest observed historical test day the original boosting model actually reduced the baseline error. At Arshakunyats the original forest substantially underestimated the 2 February 2026 peak. One date accounts for over half of its cumulative excess error. A forest averages leaf values; rare high outcomes can be damped. This mechanism is consistent with the forecasts, but neither a local pollution source nor a particular weather event is established.")
    add("12. Best model selection",block(sel,["street","selected","train_mae","cv_mae","valid_mae","historical_mae","persistence_mae"])+
        "\n\nAram’s linear model was chosen on validation although its historical test MAE is worse than persistence. Rubinyants’ forest retains a small historical MAE advantage over persistence; read that difference against only 46 eligible dates. Arshakunyats’ more complex candidates failed to beat persistence on the selection block, so the deployed archive method simply repeats the observed cutoff mean.\n\nComputation is a secondary consideration. Persistence requires one number, OLS one matrix–vector calculation, and tree ensembles multiple traversals. Selection remained entirely metric-based. CV values shown here average the selected configuration’s training-fold errors; for tuned configurations those folds participated in parameter selection.")
    add("12.1 Reserved later evaluation",block(sc[sc.split=="later"],["street","model","n","mae","rmse","r2"])+
        "\n\nThese dates come after the original archive endpoint. The predeclared coverage rule sharply reduces their number. A single Arshakunyats example yields an absolute error but no meaningful R². The large errors challenge extrapolation from the earlier test results. They cannot identify which method will win over a future season.")
    for street in sel.street:
        w=weights.query("street==@street and model=='Linear regression'").copy()
        w["magnitude"]=w.value.abs()
        add(f"13. {street} · interpretation",chart(street+"_importance")+"\n\n"+chart(street+"_monthly_cost")+"\n\nLargest absolute OLS coefficients on their original feature scales\n\n"+block(w.nlargest(4,"magnitude"),["feature","value"])+
            "\n\nImpurity weights and missingness-indicator coefficients appear in model_weights.csv. The permutation score uses later validation examples. Neither a large coefficient nor a large permutation effect identifies the emissions source.")
    add("13.1 System architecture and assistant","The Flask controller resolves a whitelisted station ID to its report, estimator and observations. The station ID and sensor identity are checked when loading current results and making a live prediction. A shared calendar feature function serves the research and live paths.\n\nOn AWS EC2, Nginx serves the Flask dashboard over HTTPS. A separate updater checks OpenAQ hourly and stores observations in SQLite. Gemma 3n E2B runs through a private Ollama service. AirScope supplies station-specific evidence and checks generated answers. The dashboard remains available if the assistant is offline.\n\n"+
        (image("site-2960639","Local dashboard capture for Aram Street. Historical comparisons remain available without an API key.") if (FIG/"site-2960639.png").exists() else image("architecture","Web, forecasting and explanation components.")))
    add("14. Conclusions","A chronological evaluation changes the question from how closely a model fits observed history to how well it estimates a later covered date. In this sample, forecasts from the selected Aram linear model were less accurate on original test MAE than persistence. The Rubinyants forest had a small advantage. At Arshakunyats, persistence was the validation-selected method. These outcomes support station-specific comparison and routine reporting of negative results.\n\nThe data audit reconstructed hourly and daily coverage before selecting examples. It found substantial incomplete-day losses despite a continuous extraction calendar. An apparent abundance of raw readings did not imply a large independent test set. The application communicates the model, observation, date and historical evaluation separately.\n\n"+block(sel,["street","original","original_mae","selected","historical_mae","later_n","later_mae"]))
    add("15. Limitations",source("LIMITATIONS").split("\n\n",1)[1])
    add("16. Future work","The first priority is a prospective archive: collect each station response before cutoff, log the forecast with its model version, and score it once a quality-qualified outcome arrives. Keep unsuccessful forecast attempts so coverage can be measured jointly with accuracy.\n\nNext pre-register a longer later evaluation window before choosing any new model. Report the count of eligible forecasts, the fraction of attempted forecasts, both error metrics and paired date-level differences relative to persistence. A longer sample could support season-specific reliability or a calibrated interval with a distinct calibration block.\n\nFinally test archived weather forecasts with provider issue timestamps. Compare the same station/date rows with and without meteorological features. Evaluate additional rolling dispersion and trend features using the same purged training folds before future lock-in. A pooled model with station indicators is another candidate, provided training and validation preserve time across stations.\n\nThe deployed updater checks the delayed archive hourly. A prospective study should monitor missed issue times, API delays, sensor outages and forecast accuracy across seasons.")
    add("17. References",source("REFERENCES").split("\n\n",1)[1])
    add("Appendix A · Reproducibility",source("REPRODUCIBILITY").split("To start the local site")[0].split("\n\n",1)[1]+
        "\n\nThe AWS MVP runs the web app, updater and private Ollama service in Docker. Notebook 10 optionally refreshes the dashboard separately from the experiment. Colab runs in a temporary session.")
    add("Appendix B · Evidence directory","The study can be audited from per-date records rather than rounded slides. Start with selection.csv, find the selected station and split in predictions.csv, and recalculate absolute and squared differences from measured_ug_m3. Compare those values with scores.csv. Follow folds.csv back to forecast_features for the chronology.\n\n"+
        "\n".join("- "+f.name for f in sorted(TABLES.glob("*.csv")))+"\n\nThe full figure index, feature dictionary, mathematical worked examples and 48 oral-defense questions accompany this report. Original snapshots and raw archives have separate identities.")
    sensitivity = table("feature_sensitivity").groupby(["street","variant"]).mae.mean().unstack()
    sensitivity["extended minus original"] = sensitivity["extra rolling and trend"] - sensitivity["original"]
    pages.insert(8, ("6.2 Training-fold feature sensitivity",
        "The experiment held OLS, date assignments, imputation policy and outcome constant. The extended version adds the standard deviation, minimum and maximum of qualified daily means in the preceding seven calendar days (at least three measured days), and the change from two days ago to yesterday. These quantities can be computed before issue time.\n\n"
        +markdown(sensitivity.reset_index())+
        "\n\nThe comparison reports mean MAE over the same three purged training folds. A negative difference favours the extended design. These overlapping summaries can amplify noise or collinearity in short windows. This exploratory check motivates a prospectively locked feature study; the ten-input operational protocol remains fixed."))
    # Assign destinations after every insertion so that repeated section numbers
    # for different streets still resolve to distinct pages.
    contents = "\n".join(f"- [{title} · p. {i}](#page-{i})"
                         for i, (title, _) in enumerate(pages[2:], 3))
    pages[1] = ("Contents", contents)
    assembled = "\n\n<!-- page -->\n\n".join(
        f'<a name="page-{i}"></a>\n\n# {title}\n\n{body}'
        for i, (title, body) in enumerate(pages, 1)
    )
    write("ACADEMIC_REPORT",assembled)
    return pages


def render(pages,pdf=False):
    md=mistune.create_markdown(plugins=["table"])
    def typeset(text):
        from matplotlib.mathtext import math_to_image
        import base64
        equations=[]
        def formula(m):
            buf=io.BytesIO()
            math_to_image(m[0],buf,format="svg",dpi=110)
            encoded=base64.b64encode(buf.getvalue()).decode()
            equations.append(f'<img class="formula" alt="{html.escape(m[0])}" src="data:image/svg+xml;base64,{encoded}">')
            return f"FORMULAKEY{len(equations)-1}END"
        formatted=md(re.sub(r"\$[^$\n]+\$",formula,text))
        for i,e in enumerate(equations):
            formatted=formatted.replace(f"FORMULAKEY{i}END",e)
        return formatted
    css="""@page{size:A4;margin:15mm 17mm}body{font:11.4pt/1.5 Georgia,serif;color:#172a2b;margin:0}section{break-after:page}section:last-child{break-after:auto}h1,h2,h3,footer{font-family:Arial,sans-serif}h1{font-size:21pt;color:#195b58;margin:0 0 8mm}h2{font-size:14pt}h3{font-size:12pt}img:not(.formula){display:block;max-width:100%;max-height:75mm;margin:auto}img[src*="_monthly_cost."],img[src*="_importance."]{max-height:59mm}.formula{height:1.4em;vertical-align:middle}table{border-collapse:collapse;width:100%;font:8.7pt/1.35 Arial,sans-serif}td,th{padding:4px;border-bottom:1px solid #bbc9c7;text-align:left;overflow-wrap:anywhere}th{background:#e5eeeb}p{margin:.7em 0}li{margin:.16em 0}footer{color:#426766;font-size:8pt;margin:0 0 5mm;border-bottom:1px solid #c8d5d0}pre{white-space:pre-wrap;font-size:9pt}a{color:#155c58}"""
    css += """
    footer a{float:right;font-weight:bold}
    #page-2 h1{margin-bottom:3mm}
    nav a{display:flex;align-items:baseline;gap:7px;line-height:15pt;
          font-family:Arial,sans-serif;font-size:10.5pt;font-weight:bold;text-decoration:none}
    nav a.sub{padding-left:5mm;font-weight:normal;color:#304d4e;font-size:10pt}
    nav a:hover,nav a:focus{background:#e5eeeb;text-decoration:underline}
    nav .leader{flex:1;border-bottom:1px dotted #afc9c6}
    nav .number{font-variant-numeric:tabular-nums}
    """

    def contents_html():
        links = []
        for i, (title, _) in enumerate(pages[2:], 3):
            level = "sub" if re.match(r"^\d+\.\d", title) else "main"
            links.append(f'<a class="{level}" href="#page-{i}">{html.escape(title)}'
                         f'<span class="leader"></span><span class="number">{i}</span></a>')
        return '<nav aria-label="Contents">' + "".join(links) + '</nav>'

    def section(i, title, text):
        back = '<a href="#page-2">Back to contents</a>' if i > 2 else ""
        content = contents_html() if i == 2 else typeset(text)
        return (f'<section id="page-{i}"><footer>{back}UFAR · AIRSCOPE · ARAME GEVORGYAN'
                f' &nbsp; | &nbsp; {i:02d}</footer><h1>{html.escape(title)}</h1>{content}</section>')

    body = "".join(section(i, title, text) for i, (title, text) in enumerate(pages, 1))
    dest=ROOT/"ACADEMIC_REPORT.html"
    dest.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>AirScope · UFAR academic report</title><style>{css}</style><body>{body}</body></html>')
    if pdf:
        chrome=os.environ.get("CHROMIUM") or shutil.which("chromium") or next(iter(sorted(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"))),None)
        if not chrome: raise RuntimeError("Set CHROMIUM to a local Chromium executable")
        with tempfile.TemporaryDirectory() as profile:
            subprocess.run([str(chrome),"--headless","--no-sandbox","--disable-gpu","--disable-dev-shm-usage",
                "--user-data-dir="+profile,"--no-pdf-header-footer","--print-to-pdf="+str(ROOT/"ACADEMIC_REPORT.pdf"),dest.as_uri()],check=True,timeout=90)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pdf",action="store_true")
    args=parser.parse_args()
    render(build(),args.pdf)
