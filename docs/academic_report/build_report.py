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
        description=figures.loc[code,"interpretation"].replace("persistence_ug_m3","the cutoff mean")
        if code.endswith("_monthly_cost"):
            name=code.split("_")[0]
            monthly=table("monthly_errors").query("street == @name")
            worst=monthly.nlargest(1,"mae").iloc[0]
            days="date" if worst.n==1 else "dates"
            description=(f"The largest monthly MAE was {worst.mae:.2f} µg/m³ in {worst.month} "
                         f"on {worst.n} scored {days}. The sample ranges from {monthly.n.min()} to "
                         f"{monthly.n.max()} dates per month, so monthly differences may reflect coverage.")
        if code=="Arshakunyats_performance":
            description="Persistence had the lowest validation and test MAE at Arshakunyats. The learned models struggled on peak days."
        description=description.replace("Unequal coverage limits seasonal interpretation; cyclical calendar terms can capture periodic associations.","Calendar patterns depend on coverage.")
        description=description.replace("for Random forest","for the random forest").replace("selects Linear","selects linear").replace("selects Random","selects random").replace("belongs to Random","belongs to the random")
        return image(code,description)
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
    add("AirScope: Explainable Next-Day PM₂.₅ Forecasting in Yerevan",
        "Arame Gevorgyan\n\nFaculty of IMA, French University in Armenia\n\n"
        "Algorithms and Programming Systems (Machine Learning)\n\n"
        "Varazdat Avetisyan\n\nDecember 21, 2026")
    add("Abstract",
        "Can recent particulate matter measurements improve next-day forecasts over simply repeating the latest available mean? "
        "AirScope compares four forecasting methods at three Clarity stations in Yerevan using hourly observations from OpenAQ. "
        "The historical experiment reconstructs a 23:00 local forecast using at least 17 hours observed through 22:00. "
        "The next day qualifies for evaluation if at least 18 hours are measured. "
        "Three expanding training folds guided tuning of random forest and histogram gradient boosting. "
        "These models competed with linear regression and persistence on a separate chronological validation block. "
        "The lowest validation mean absolute error selected linear regression at Aram, random forest at Rubinyants and persistence at Arshakunyats. "
        "On 28, 46 and 45 historical test dates, respectively, the selected methods recorded mean absolute errors of 3.76, 3.28 and 10.85 µg/m³. "
        "Only the Rubinyants forest improved on persistence, by 0.11 µg/m³. "
        "Seven further station–date pairs qualified in a later evaluation. This small sample and incomplete sensor coverage limit conclusions about future performance. "
        "The results support retaining a station-specific baseline and reporting how often a forecast can be evaluated.")
    add("Contents","")
    add("1. Introduction",project+"\n\nThis individual Year 3 study follows the course project criteria (Avetisyan, n.d.). The station-level design pairs each forecast with one instrument’s next-day measurement. A citywide average could hide large local misses.\n\nFigure 1 shows how observations become scored examples. The dashboard presents saved results, and Gemma explains them without creating measurements or predictions.\n\n"+image("pipeline","An archived interval tells us when the instrument measured pollution. Only a saved response can establish when the data reached the application."))
    add("2. Problem statement","Let t denote the local issue date. The task is to estimate the observed daily mean on date t+1, in µg/m³, for the same station. Forecast eligibility depends on coverage at issue time; evaluation eligibility also requires a later measured outcome. No region-wide exposure or individual health outcome is modeled.")
    add("3. Objectives","Establish source identity and coverage, construct issue-time features, compare four methods against persistence, select and explain a station-specific winner, and reproduce the experiment from local files. The website must distinguish live and historical states.\n\n**Success criteria.** Every training label must finish before the next validation forecast cutoff. Each method in a station comparison must use the same dates. An improvement must be quantified against a named baseline on a named split. A missing target cannot become a synthetic observation.\n\n"+image("architecture","Figure 2 separates the forecasting service from the local explanation service."))
    add("4. Data sources","Clarity (n.d.-a, n.d.-b, n.d.-c) supplied the PM₂.₅ records for 27/3 Arshakunyats Street, 27/16 Rubinyants Street and 32 Aram Street. OpenAQ distributes these measurements under parameter ID 2. The station metadata record a CC0 1.0 license (OpenAQ, n.d.-a, n.d.-b). The archive contains compressed daily files. AirScope preserves their original names and checksums for each station archive.\n\n"+block(desc,["street","location_id","sensor_id","first_hour","last_hour"])+
        "\n\nTable 1 reports the first and last measured hours in Yerevan time. The calendar starts two days before the first readings on July 31, 2024. Later source files were kept under a separate evaluation protocol. Authenticated v3 can supply precomputed hourly values. Those values and archive source records involve different aggregation stages. The two paths have separate modes and are not silently pooled.\n\nThe public archive supplies measurement periods. A recorded interval end is evidence about when pollution was measured. Actual arrival time in the API is unavailable for retrospective records. The live path therefore uses a timestamped snapshot received before issue.")
    add("5. Dataset description","From July 29, 2024, through November 28, 2026, each instrument had 20,472 possible hourly intervals over 853 days. Hourly coverage ranged from 70.4% to 70.6%. Table 2 separates qualifying days (at least 18 hours), partial days (1–17 hours) and empty days. A model example is an issue-date/target-date pair. Multiple source readings can form a single hourly mean, multiple hours can form one daily outcome, and a qualifying daily target can still be ineligible if the previous day lacks the partial-day input.\n\n"+block(q,["street","matched_rows","valid_hours","complete_days","incomplete_days","zero_days"])+
        "\n\nTable 3 shows one source row from each instrument. Offset-bearing timestamps are converted to the same local calendar before aggregation.\n\n"+block(table("source_samples").groupby("street").head(1),["street","timestamp","units","value"])+
        "\n\nTemporal fields identify the hour, issue day and target day. Categorical fields identify sensor, station and split. Numerical fields describe concentrations, coverage and encoded calendar phase. All SQL columns, declared types and table dimensions appear in the machine-readable data dictionary.")
    add("6. Data preprocessing","Read a source timestamp as offset-aware and reject invalid timestamps. Group strictly within the instrument and unit. Parse finite concentrations, reject negative values and collapse identical timestamp/value records. If valid values disagree at one timestamp, exclude that timestamp. A conflict provides no defensible value to retain. Equal-valued readings at different times remain distinct.\n\n"+block(q,["street","invalid_timestamps","wrong_units","negative","nonfinite","exact_duplicates","conflict_rows","retained_records"])+
        "\n\nTable 4 shows no invalid or conflicting records among the matched rows. Incomplete coverage was the main data quality problem. A threshold flags unusual levels for inspection, with valid high values retained. Hourly coverage is aggregated before daily averages so densely sampled hours have equal weight. An interval ending exactly at midnight belongs to the previous day.\n\nFilling a target would turn an assumption into the grading reference. Retain missing targets and exclude them from scoring. Median imputation of optional model inputs occurs inside the training pipeline; missingness indicators retain evidence of gaps. Histogram boosting handles missing inputs internally.")
    add("6.1 Feature construction",block(feature,["name","definition","availability"])+
        "\n\nThe issue-day mean in Table 5 supplies the persistence baseline. The seven-day mean requires at least three qualifying days. Calendar terms require no external forecast. Fitting separate stations eliminates the need to encode station labels. No distance-based algorithm or coefficient penalty is used, so standardization is unnecessary here. Linear coefficients must be read in their original units.\n\nSeven-day extrema, dispersion and change can encode episode dynamics but are sensitive to sparse windows and correlated with the weekly mean. The main comparison retains the ten prespecified predictors. A separately labeled training-fold sensitivity comparison addresses extra rolling features without changing the frozen selection rule.")
    add("7. Exploratory data analysis",block(desc,["street","n","mean","median","std","q1","q3","skew","tukey_flags"])+
        "\n\n"+chart("shared_dates")+"\n\nFigure 3 compares the same dates across streets. Table 7 uses each street’s own qualifying days. Both summaries are informative but answer different questions. A station’s pollution variability is distinct from its model accuracy.")
    for street in sel.street:
        row=desc[desc.street==street].iloc[0]
        add(f"7.1 {street} · concentration and coverage",chart(street+"_distribution")+"\n\n"+chart(street+"_coverage")+
            f"\n\nThe sample variance is {row.variance:.2f} (µg/m³)², the interquartile range is {row.iqr:.2f} µg/m³ and the full observed range is {row.minimum:.2f}–{row.maximum:.2f} µg/m³. These statistics concern qualifying daily means.")
        add(f"7.2 {street} · temporal structure",chart(street+"_calendar")+"\n\n"+chart(street+"_correlations")+
            "\n\nCoverage varies across dates and can affect both profiles.")
    mathparts=source("MATHEMATICAL_FOUNDATIONS").split("\n## ")[1:]
    add("8. Machine Learning Methodology","The evaluation follows rolling-origin forecasting principles (Hyndman & Athanasopoulos, 2021). The numerical examples in this section illustrate the calculations. They use hypothetical observations.\n\n## "+mathparts[0])
    add("8.1 Chronological Validation",mathparts[1].split("\n\n",1)[1]+"\n\nThe model sees the calendar date and observations from earlier intervals. It cannot use the realized next-day weather, the complete issue-day mean or a target whose measurement window has yet to close. The same restrictions apply to all four candidates.")
    add("8.1 Model families","Ordinary least squares (OLS) estimates a single additive relationship. A random forest averages predictions from many randomized trees (Breiman, 2001).\n\n## "+mathparts[2]+"\n\n## "+mathparts[3])
    add("8.2 Boosting and generalization","Gradient boosting builds an ensemble by fitting successive corrections to a loss function (Friedman, 2001).\n\n## "+mathparts[4]+"\n\n## "+mathparts[5])
    add("9. Model development","The four methods use the same dates within each station. Cross-validation (CV) takes place inside training. The revised experiment permits independent tuning of both tree families while including the inexpensive persistence and OLS alternatives at final validation. Complexity is justified only by predictive performance. Negative predictions from learned regressors are floored at zero at scoring and inference.\n\n"+block(periods[periods.split!="later"],["street","split","n","first","last","features"])+
        "\n\nTable 8 uses fixed calendar boundaries for Aram. For the additional streets the original chronological sample boundaries are near 70% and 85% of eligible rows. The study preserves these assignments for a paired historical comparison. Dates immediately affected by unfinished labels are purged. Unequal coverage determines actual scored counts.")
    add("9.1 Hyperparameter search",
        "Tree depth, leaf size and learning rate are hyperparameters set before a fit. GridSearchCV evaluates each combination on the same expanding folds (Scikit-learn developers, n.d.-a). Each fold has equal weight in the mean absolute error (MAE). The implementation maximizes negative MAE, so the reported errors reverse its sign.\n\n"
        "The forest uses 200 trees. The search crosses depths of 3 and 5, minimum leaf sizes of 2 and 8, and feature fractions of 0.5 and 1.0. Histogram boosting uses 150 iterations, a minimum of 15 samples per leaf and no early stopping. The search crosses learning rates of 0.03 and 0.05, leaf limits of 7 and 15, and L2 penalties of 0 and 1. Each family therefore requires 8 configurations × 3 folds, or 24 fits per station. The random seed is 42.\n\n"
        "The best configuration in each family is fitted on the training block. Persistence and OLS enter validation without tuning. The lowest validation MAE determines the station winner, with ties resolved in favor of the earlier, simpler candidate. The fitted winner stays fixed for both test periods. Neither test block enters tuning, imputation or selection.")
    add("9.2 Validation chronology",block(folds,["street","fold","train_last","score_first","score_last","train_n","score_n"])+
        "\n\nTable 9 shows how the training sample grows across folds. Calendar durations vary because only qualified rows enter. The exact label-end timestamps and first issue timestamps are retained in folds.csv and checked in the test suite.\n\nA training-fold MAE describes a succession of smaller training sets. Validation MAE evaluates the complete training-period fit on a later block. A model can win the internal search yet lose validation to persistence. The procedure uses separate decisions for tuning a family and selecting an operational method.")
    def settings(row):
        from ast import literal_eval
        values=literal_eval(row.settings)
        labels={"l2_regularization":"L2 penalty","learning_rate":"learning rate","max_leaf_nodes":"maximum leaves",
                "max_depth":"maximum depth","max_features":"feature fraction","min_samples_leaf":"minimum leaf size"}
        return f"**{row.model}.** "+", ".join(f"{labels[k]} {v}" for k,v in values.items())+"."
    for street in sel.street:
        g=gridbest[gridbest.street==street]
        add(f"9.3 {street} · Grid Search results",chart(street+"_search")+"\n\n"+block(g,["model","CV MAE","SD","CV RMSE","CV R²"])+
            "\n\n"+"\n\n".join(settings(r) for r in g.itertuples())+
            "\n\nEach point averages three later fold blocks. Training-fold spread can exceed differences between adjacent configurations. The full CSV includes the split-specific scores, fit times, mean and standard deviation for every candidate.")
    add("10. Model evaluation","Mean absolute error measures typical error magnitude in concentration units. Root mean squared error (RMSE) gives greater weight to large misses (Hyndman & Athanasopoulos, 2021). The example below uses hypothetical values.\n\n## "+mathparts[7].split("\n\nPermutation importance")[0]+"\n\nErrors have different units: MSE carries squared units while RMSE and MAE can be compared directly to a concentration. R² measures a relative fit and should not be averaged across different station samples without explaining the weights. Inspect signed residuals for systematic under- or overprediction.")
    for street in sel.street:
        a=sc.query("street==@street and split=='test'").copy()
        a["valid_mae"]=a.model.map(sc.query("street==@street and split=='validation'").set_index("model").mae)
        add(f"10.1 {street} · dated residuals",chart(street+"_errors")+"\n\n"+block(a,["model","valid_mae","n","mae","mse","rmse","r2"])+
            "\n\nOnly the validation MAE column determines selection. All other columns describe the historical test. MSE uses squared concentration units. A point below the equality line indicates underprediction.")
    add("11. Model comparison",block(comparison,["street","model","old_mae","new_mae","old_rmse","new_rmse"])+
        "\n\nTable 16 compares the original and revised models on identical dates within each station. The old columns report the saved results. The new columns use the revised settings. Changes are descriptive because the historical test sets were inspected before this revision. No historical test score entered the grid or validation selection. All 12 comparisons, including losing models, are retained.")
    add("11.1 Paired evidence for the baseline","The sum of per-date absolute error differences isolates the days behind the original method’s advantage or loss. In Table 17, a positive difference means the original validation winner had a larger absolute error than persistence.\n\n"+
        block(cases[cases["case"]=="largest original disadvantage"],["street","date","measured","original_forecast","persistence","original_minus_baseline_abs_error","sum_original_minus_baseline"])+
        "\n\nAt Aram the excess loss was spread across dates. On its highest observed historical test day the original boosting model actually reduced the baseline error. At Arshakunyats the original forest substantially underestimated the 2 February 2026 peak. One date accounts for over half of its cumulative excess error. A forest averages leaf values; rare high outcomes can be damped. This mechanism is consistent with the forecasts, but neither a local pollution source nor a particular weather event is established.")
    for street in sel.street:
        add(f"11.2 {street} · Performance and Cost",chart(street+"_performance")+"\n\n"+chart(street+"_monthly_cost"))
    add("12. Best model selection",block(sel,["street","selected","train_mae","cv_mae","valid_mae","historical_mae","persistence_mae"])+
        "\n\nTable 18 shows why the Aram linear model was selected even though its historical test MAE is worse than persistence. Rubinyants’ forest retains a small historical MAE advantage over persistence; read that difference against only 46 eligible dates. Arshakunyats’ more complex candidates failed to beat persistence on the selection block, so the deployed archive method simply repeats the observed cutoff mean.\n\nComputation is a secondary consideration. Persistence requires one number, OLS one matrix–vector calculation, and tree ensembles multiple traversals. Selection remained entirely metric-based. CV values shown here average the selected configuration’s training-fold errors; for tuned configurations those folds participated in parameter selection.")
    add("12.1 Reserved later evaluation",block(sc[sc.split=="later"],["street","model","n","mae","rmse","r2"])+
        "\n\nThe evaluation in Table 19 reserved November 29 through December 8, 2026. These dates follow the original archive endpoint. The predeclared coverage rule sharply reduces their number. A single Arshakunyats example yields an absolute error but no meaningful R². The large errors challenge extrapolation from the earlier test results. They cannot identify which method will win over a future season.")
    add("13. Model Interpretation",
        "Each station requires a different explanation. A linear coefficient describes a conditional change in a prediction. Permutation importance estimates how much a fitted model relies on an input. Persistence can be explained directly from the cutoff measurement.\n\n"
        "For the two tree models, the analysis shuffles each predictor eight times on validation rows and records the average increase in MAE (Scikit-learn developers, n.d.-b). Correlated inputs can substitute for one another. A shuffled combination may also be rare in the real data. These scores describe prediction behavior and cannot identify a pollution source.\n\n"
        "Tables 20–22 show the four largest absolute OLS coefficients on their original scales. A one-unit change has a different meaning for a concentration, an hour count and a calendar indicator. Magnitudes across these scales cannot establish a universal feature ranking. The forest and boosting charts serve as comparisons where another method won.")
    aram=weights.query("street=='Aram' and model=='Linear regression'").set_index("feature").value
    rub=perm.query("street=='Rubinyants' and model=='Random forest' and feature=='persistence_ug_m3'").iloc[0]
    peak=preds.query("street=='Arshakunyats' and split=='test'").nlargest(1,"measured_ug_m3").iloc[0]
    interpretations={
        "Aram":f"With the other inputs fixed, a 10 µg/m³ rise in the cutoff mean increases the linear estimate by {10*aram.persistence_ug_m3:.2f} µg/m³ before the zero floor. A 10 µg/m³ rise in the preceding day’s mean changes it by {10*aram.pm25_lag_1d:.2f} µg/m³. The negative lag coefficient is conditional on the current mean and correlated history. The adjustment lost to persistence by 0.65 µg/m³ on historical test MAE.",
        "Rubinyants":f"Shuffling the cutoff mean increased the selected forest’s validation MAE by {rub.mae_increase:.2f} µg/m³ on average (SD = {rub.sd:.2f}). The forest therefore relies heavily on the same information used by persistence. Its historical advantage of 0.11 µg/m³ over persistence measures the much smaller gain from using the fitted ensemble on 46 test dates.",
        "Arshakunyats":f"Persistence copies the cutoff mean without fitting weights. On {peak.target_date}, it predicted {peak.prediction_Persistence:.2f} µg/m³ against a measured {peak.measured_ug_m3:.2f} µg/m³, an underestimate of {peak.measured_ug_m3-peak.prediction_Persistence:.2f} µg/m³. The rule follows the latest level but cannot anticipate a sudden increase. Its historical RMSE of 20.92 µg/m³ reflects the influence of large misses."}
    for street in sel.street:
        w=weights.query("street==@street and model=='Linear regression'").copy()
        w["magnitude"]=w.value.abs()
        winner=sel.set_index("street").loc[street,"selected"]
        add(f"13.1 {street} · {winner}",interpretations[street]+"\n\n"+block(w.nlargest(4,"magnitude"),["feature","value"])+
            "\n\n"+chart(street+"_importance"))
    add("13.1 System architecture and assistant","The Flask controller resolves a whitelisted station ID to its report, estimator and observations. The station ID and sensor identity are checked when loading current results and making a live prediction. A shared calendar feature function serves the research and live paths.\n\nOn AWS EC2, Nginx serves the Flask dashboard over HTTPS. A separate updater checks OpenAQ hourly and stores observations in SQLite. Gemma 3n E2B runs through a private Ollama service. AirScope supplies station-specific evidence and checks generated answers. The dashboard remains available if the assistant is offline. General educational material on particulates comes from the U.S. Environmental Protection Agency (2026). Station forecasts cannot determine individual health effects.\n\n"+
        (image("site-2960639","Local dashboard capture for Aram Street. Historical comparisons remain available without an API key.") if (FIG/"site-2960639.png").exists() else image("architecture","Web, forecasting and explanation components.")))
    add("14. Conclusions","A chronological evaluation changes the question from how closely a model fits observed history to how well it estimates a later covered date. In this sample, forecasts from the selected Aram linear model were less accurate on original test MAE than persistence. The Rubinyants forest had a small advantage. At Arshakunyats, persistence was the validation-selected method. These outcomes support station-specific comparison and routine reporting of negative results.\n\nTable 23 compares the original winners with the revised selections. The data audit reconstructed hourly and daily coverage before selecting examples. It found substantial incomplete-day losses despite a continuous extraction calendar. An apparent abundance of raw readings did not imply a large independent test set. The application communicates the model, observation, date and historical evaluation separately.\n\n"+block(sel,["street","original","original_mae","selected","historical_mae","later_n","later_mae"]))
    add("15. Limitations",source("LIMITATIONS").split("\n\n",1)[1].split("\n\nOpenAQ explains")[0]+"\n\nOpenAQ (n.d.-a) may revise archive files after publication. Checksums identify the versions used here.")
    add("16. Future work","The first priority is a prospective archive: collect each station response before cutoff, log the forecast with its model version, and score it once a quality-qualified outcome arrives. Keep unsuccessful forecast attempts so coverage can be measured jointly with accuracy.\n\nNext pre-register a longer later evaluation window before choosing any new model. Report the count of eligible forecasts, the fraction of attempted forecasts, both error metrics and paired date-level differences relative to persistence. A longer sample could support season-specific reliability or a calibrated interval with a distinct calibration block.\n\nFinally test archived weather forecasts with provider issue timestamps. Compare the same station/date rows with and without meteorological features. Evaluate additional rolling dispersion and trend features using the same purged training folds before future lock-in. A pooled model with station indicators is another candidate, provided training and validation preserve time across stations.\n\nThe deployed updater checks the delayed archive hourly. A prospective study should monitor missed issue times, API delays, sensor outages and forecast accuracy across seasons.")
    add("17. References",source("REFERENCES").split("\n\n",1)[1])
    add("Appendix A · Reproducibility",resources+"\n\nThe demonstration requires a running EC2 instance. To reproduce the study in Colab, download the ZIP, open the notebook, choose **Runtime → Run all** and upload the ZIP unchanged. Enable **retrain** for the full experiment. The default shows saved results.\n\n"+source("REPRODUCIBILITY").split("Keep source set")[0].split("\n\n",1)[1]+
        "\nUse archive mode in main.ipynb. The controller runs notebooks 01–09 in fresh kernels. Set refresh_data=True to rebuild the Aram database. The other two streets use their own archive files. Notebook 08 selects each winner before later scoring. Notebook 09 exports tables and plots. Model training uses seed 42 and one worker. Ollama is optional for the analysis.\n\n"
        "Run `python docs/academic_report/build_report.py --pdf` after the exports to typeset the report with Chromium and Poppler’s pdfinfo. The EC2 web app, updater and private Ollama service run separately in Docker.")
    add("Appendix B · Evidence directory","Arame Gevorgyan · 202405007 · UFAR IMA Year 3 · 2026–2027\n\nThe per-date records allow an independent audit. Start with selection.csv, find the selected station and split in predictions.csv, and recalculate absolute and squared differences from measured_ug_m3. Compare those values with scores.csv. Follow folds.csv back to forecast_features for the chronology.\n\n"+
        "\n".join("- "+f.name for f in sorted(TABLES.glob("*.csv")))+"\n\nThe full figure index, feature dictionary, mathematical worked examples and 48 oral-defense questions accompany this report. Original snapshots and raw archives have separate identities.")
    sensitivity = table("feature_sensitivity").groupby(["street","variant"]).mae.mean().unstack()
    sensitivity["extended minus original"] = sensitivity["extra rolling and trend"] - sensitivity["original"]
    pages.insert(next(i for i, (title, _) in enumerate(pages) if title.startswith("7. ")), ("6.2 Training-fold feature sensitivity",
        "The experiment used ordinary least squares (OLS) and kept the same dates, imputation policy and target. The extended version adds the standard deviation, minimum and maximum of qualified daily means in the preceding seven calendar days (at least three measured days), and the change from two days ago to yesterday. These quantities can be computed before issue time.\n\n"
        +markdown(sensitivity.reset_index())+
        "\n\nTable 6 reports mean MAE over three purged training folds. The extra predictors reduced MAE by 1.80 µg/m³ at Arshakunyats and 0.03 at Rubinyants but increased it by 1.69 at Aram. Overlapping summaries can amplify noise or collinearity in short windows. The mixed results support testing the additions on future dates before changing the ten inputs."))
    pages = format_sections(pages, all_fig)
    pages[2] = ("Contents", "\n".join(f"- [{title}](#page-{i})"
                                for i, (title, _) in enumerate(pages, 1) if i not in (1, 3)))
    assembled = "\n\n<!-- page -->\n\n".join(
        f'<a name="page-{i}"></a>\n\n# {title}\n\n{body}'
        for i, (title, body) in enumerate(pages, 1)
    )
    write("ACADEMIC_REPORT",assembled)
    return pages


def title_case(label):
    small = {"and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to"}
    return " ".join(w if i and w in small else "-".join(a if a in small else a[:1].upper()+a[1:] for a in w.split("-"))
                    for i, w in enumerate(label.split()))


def format_sections(pages, figures):
    """Label exhibits once in reading order, before exporting either format."""
    figure_names = figures.set_index("figure").title.to_dict()
    table_titles = {
        "location_id":"OpenAQ Identifiers and Local Measurement Windows",
        "matched_rows":"Record Counts and Daily Coverage",
        "timestamp":"One Raw Observation per Station",
        "invalid_timestamps":"Quality Checks on Matched Sensor Records",
        "definition":"Predictors Available at the Forecast Cutoff",
        "extended minus original":"Mean Training-Fold MAE With and Without Additional Features",
        "tukey_flags":"Distribution of Qualifying Daily Means",
        "features":"Chronological Splits by Target Date",
        "train_last":"Expanding Folds After Removing Unfinished Labels",
        "CV R²":"Best Training-Fold Scores by Tree Family",
        "mse":"Validation MAE and Historical Test Metrics",
        "old_mae":"Original and Revised Historical Errors on Matched Dates",
        "sum_original_minus_baseline":"Largest Daily Loss Relative to Persistence for Each Original Winner",
        "train_mae":"Validation Winners and Historical Baseline Comparison",
        "rmse":"Performance on the Reserved Later Dates",
        "feature":"Largest Absolute Linear Regression Coefficients",
        "later_n":"Original and Revised Winners With Historical and Later MAE",
    }
    labels = {"location_id":"Location ID", "sensor_id":"Sensor ID","first_hour":"First hour","last_hour":"Last hour",
              "complete_days":"Qualified days","incomplete_days":"Partial days","zero_days":"Empty days",
              "invalid_timestamps":"Invalid times","exact_duplicates":"Duplicates","nonfinite":"Nonfinite",
              "conflict_rows":"Conflicts","retained_records":"Retained","wrong_units":"Unit errors",
              "tukey_flags":"Tukey flags","q1":"Q1","q3":"Q3","std":"SD", "train_last":"Train end",
              "score_first":"Score start","score_last":"Score end", "valid_mae":"Validation MAE",
              "original_minus_baseline_abs_error":"Extra error","sum_original_minus_baseline":"Total excess",
              "original_forecast":"Original estimate","persistence_mae":"Baseline MAE","historical_mae":"Test MAE",
              "n":"n","r2":"R²","name":"Predictor","selected":"Selected model","feature":"Predictor"}
    numbered = []
    nt = nf = 0
    for i, (title, body) in enumerate(pages):
        if i < 3:
            numbered.append((title, body))
            continue
        title=title_case(re.sub(r"^\d+\.\d* ","",title))
        street=title.split(" · ")[0]
        body=re.sub(r"; ([a-z])",lambda m:". "+m[1].upper(),body)
        body=re.sub(r"^## (.+)$",lambda m:"## "+title_case(m[1]),body,flags=re.M)
        def caption_table(match):
            nonlocal nt
            nt+=1
            header, rows=match[0].split("\n",1)
            keys=[col.strip() for col in header.strip("|").split("|")]
            kind=next((key for key in table_titles if key in keys), None)
            if not kind: raise ValueError(keys)
            caption=table_titles[kind]
            if kind in ("CV R²","mse","feature"):
                caption+=" at "+street
            def label(key):
                default=key.replace("_"," ")
                default=default[0].upper()+default[1:]
                return labels.get(key,re.sub("mae|rmse|mse|cv",lambda m:m[0].upper(),default,flags=re.I))
            header="| "+" | ".join(map(label,keys))+" |"
            return f"**Table {nt}**\n\n*{caption}*\n\n{header}\n{rows}"
        def caption_figure(match):
            nonlocal nf
            nf+=1
            label=title_case(figure_names[match[2]])
            return f"**Figure {nf}**\n\n*{label}*\n\n{match[0]}"
        body=re.sub(r"^\|[^\n]+(?:\n\|[^\n]+)+",caption_table,body,flags=re.M)
        body=re.sub(r"^!\[(.*?)\]\(figures/([^)]+)\.png\)",caption_figure,body,flags=re.M)
        # Refer to each exhibit in its accompanying discussion.
        def cite_figure(match):
            prefix,num,discussion=match.groups()
            if num in ("1","2","3"):
                return match[0]
            return prefix+discussion.rstrip(".")+f" (Figure {num})."
        body=re.sub(r"(\*\*Figure (\d+)\*\*\n\n[^\n]+\n\n!\[[^\n]+\n\n)([^\n]+)",cite_figure,body)
        if title.endswith("Grid Search Results"):
            body=body.replace("Each point averages",f"Table {nt} reports the best scores. Each point averages")
        if title.endswith("Dated Residuals"):
            body=body.replace("Only the validation MAE column",f"Only the validation MAE column of Table {nt}")
        numbered.append((title,body))
    return numbered


def subheading(title):
    return (" · " in title and not title.startswith("Appendix")) or title in {
        "Feature Construction", "Chronological Validation", "Training-Fold Feature Sensitivity", "Model Families",
        "Boosting and Generalization", "Hyperparameter Search", "Validation Chronology",
        "Paired Evidence for the Baseline", "Reserved Later Evaluation", "System Architecture and Assistant"}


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
    css="""
    @page{size:letter;margin:1in;@top-right{content:counter(page);font:12pt "Liberation Serif",serif}}
    body{font:12pt/24pt "Liberation Serif","Times New Roman",serif;color:#111;margin:0}
    h1,h2,h3,p,pre,ol,ul,figure{font-size:inherit;margin:0}
    h1,h2,h3{break-after:avoid} h1{text-align:center} h3{font-style:italic}
    p{text-indent:.5in;orphans:2;widows:2}
    a{color:#15476c;text-underline-offset:2px}
    section{break-before:page}
    .continued{break-before:auto}
    .exhibit img[src*="_calendar."],.exhibit img[src*="_correlations."]{max-height:2.05in}
    #page-1{text-align:center;padding-top:72pt}#page-1 h1{margin-bottom:24pt}
    #page-1 p,#page-2 p,.exhibit p{text-indent:0}
    .references p{padding-left:.5in;text-indent:-.5in;overflow-wrap:anywhere;break-inside:avoid}
    .back{display:block;text-align:right;font-size:10pt;line-height:15pt;break-before:avoid}
    nav a{display:flex;align-items:baseline;gap:5pt;line-height:12.6pt;
          font-size:11pt;font-weight:bold;text-decoration:none;color:#111}
    nav a.sub{padding-left:18pt;font-weight:normal}
    nav a:hover,nav a:focus{color:#15476c;text-decoration:underline}
    nav .leader{flex:1;border-bottom:1px dotted #999}
    nav .number{font-variant-numeric:tabular-nums}
    img:not(.formula){display:block;max-width:100%;max-height:2.65in;margin:auto}
    .formula{height:1.3em;vertical-align:middle;max-width:100%}
    .exhibit{break-inside:avoid}
    table{border-collapse:collapse;width:100%;font:10pt/1.22 "Liberation Sans",sans-serif;
          border-top:1pt solid;border-bottom:1pt solid}
    td,th{padding:3pt 2pt;text-align:left;overflow-wrap:break-word}
    th{border-bottom:.75pt solid;font-weight:normal}
    td:not(:first-child){font-variant-numeric:tabular-nums}
    pre{font:10pt/1.4 monospace;white-space:pre-wrap;overflow-wrap:anywhere;break-inside:avoid}
    ul{columns:2;font:10pt/16pt "Liberation Sans",sans-serif;padding-left:16pt}
    @media screen{body{max-width:6.5in;margin:auto;padding:2em}section{padding:1em 0}}
    """

    targets = {i for i in range(2,len(pages)+1) if i!=3}
    def section(i, title, text):
        if i==3:
            return '<section id="page-3"><h1>Contents</h1>__CONTENTS__</section>'
        content=typeset(text)
        if subheading(title):
            content=re.sub(r"<(/?)h2>",r"<\1h3>",content)
        content=re.sub(r'(<p><strong>(?:Table|Figure) \d+</strong></p>\s*<p><em>.*?</em></p>\s*(?:<table>.*?</table>|<p><img .*?</p>))',
                       r'<div class="exhibit">\1</div>',content,flags=re.S)
        level="h2" if subheading(title) else "h1"
        cls=' class="references"' if title=="References" else ""
        if title=="Objectives": cls=' class="continued"'
        heading=html.escape(title)
        if title.startswith("Appendix"):
            heading=heading.replace(" · ","<br>")
        back='<a class="back" href="#page-3">Back to contents</a>' if i>3 and title!="Problem Statement" else ""
        return f'<section id="page-{i}"{cls}><{level}>{heading}</{level}>{content}{back}</section>'

    body="".join(section(i,title,text) for i,(title,text) in enumerate(pages,1))
    dest=ROOT/"ACADEMIC_REPORT.html"
    def write_html(numbers):
        links=[]
        for i in sorted(targets):
            title=pages[i-1][0]
            level="sub" if subheading(title) else "main"
            links.append(f'<a class="{level}" href="#page-{i}">{html.escape(title)}'
                         f'<span class="leader"></span><span class="number">{numbers.get(i,"")}</span></a>')
        contents='<nav aria-label="Contents">'+"".join(links)+'</nav>'
        dest.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(pages[0][0])}</title>'
                        f'<meta name="author" content="Arame Gevorgyan"><style>{css}</style>'
                        f'<body>{body.replace("__CONTENTS__",contents)}</body></html>',encoding="utf-8")

    write_html({})
    if pdf:
        chrome=os.environ.get("CHROMIUM") or shutil.which("chromium") or next(iter(sorted(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"))),None)
        if not chrome: raise RuntimeError("Set CHROMIUM to a local Chromium executable")
        if not shutil.which("pdfinfo"): raise RuntimeError("Install Poppler pdfinfo to paginate the contents")
        with tempfile.TemporaryDirectory() as profile:
            output=Path(profile)/"report.pdf"
            def print_copy():
                subprocess.run([str(chrome),"--headless","--no-sandbox","--disable-gpu","--disable-dev-shm-usage",
                    "--user-data-dir="+profile,"--no-pdf-header-footer","--print-to-pdf="+str(output),dest.as_uri()],check=True,timeout=90)
                names=subprocess.check_output(["pdfinfo","-dests",str(output)],text=True)
                mapping={int(key):int(number) for number,key in re.findall(r'^\s*(\d+)\s+\[.*?\]\s+"page-(\d+)"',names,re.M)}
                if not targets.issubset(mapping): raise ValueError("Missing PDF section destinations")
                return mapping
            # Section IDs are stable. Printed page numbers depend on the local fonts and page flow.
            pages_by_id=print_copy()
            write_html(pages_by_id)
            if print_copy()!=pages_by_id: raise ValueError("Contents changed pagination")
            shutil.copyfile(output,ROOT/"ACADEMIC_REPORT.pdf")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pdf",action="store_true")
    args=parser.parse_args()
    render(build(),args.pdf)
