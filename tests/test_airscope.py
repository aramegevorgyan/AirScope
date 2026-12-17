"""Regression and evidence checks; named test fixtures are synthetic."""
import json
import os
import sqlite3
from contextlib import closing
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

import app as web
from forecast_data import (ZONE, STATIONS, TARGET, PREDICTORS, START, HIST_END, archive_rows,
                           clean_archive, daily_from_hours, features_from_daily, temporal_folds)

TAB = Path("docs/academic_report/tables")


class Preparation(unittest.TestCase):
    def test_invalid_and_duplicate_source_records(self):
        ts = "2025-01-01T20:00:00+00:00"  # midnight end belongs to preceding day in Yerevan
        later = "2025-01-01T21:00:00+00:00"
        fixture = [(ts,"µg/m³",9),(ts,"µg/m³",9),(later,"µg/m³",5),(later,"µg/m³",4),
                   (ts,"wrong",1),(ts,"µg/m³",-1),("invalid","µg/m³",9),(ts,"µg/m³","inf")]
        h,a=clean_archive(pd.DataFrame(fixture,columns=["timestamp","units","value"]))
        self.assertEqual(a["exact_duplicates"],1)
        self.assertEqual(a["conflict_timestamps"],1)
        self.assertEqual([a[k] for k in ("invalid_timestamps","wrong_units","negative","nonfinite")],[1]*4)
        self.assertEqual(h.index[0],pd.Timestamp("2025-01-01 23:00",tz=ZONE))
        self.assertEqual(h.tolist(),[9])

    def test_aggregation_and_cutoff(self):
        t=pd.date_range("2025-01-01",periods=24,freq="h",tz=ZONE)
        v=pd.Series([10.]*22+[100.,200.],index=t)
        d=daily_from_hours(v,t[0].date(),t[-1].date()).iloc[0]
        self.assertAlmostEqual(d.pm25_daily_ug_m3,v.mean())
        self.assertEqual(d.pm25_through_22_ug_m3,10)
        for count in (16,17,18):
            d=daily_from_hours(v.iloc[:count],"2025-01-01","2025-01-02")
            self.assertEqual(pd.notna(d.iloc[0].pm25_daily_ug_m3),count>=18)
            self.assertEqual(pd.notna(d.iloc[0].pm25_through_22_ug_m3),count>=17)
            self.assertTrue(pd.isna(d.iloc[1].pm25_daily_ug_m3))

    def test_calendar_alignment_and_future_perturbation(self):
        d=pd.DataFrame(dict(pm25_daily_ug_m3=np.arange(12.),valid_hours_through_22=22,
                           pm25_through_22_ug_m3=np.arange(12.)),index=pd.date_range("2025-01-01",periods=12))
        d=d.drop(d.index[3]); f=features_from_daily(d); row=f.iloc[4]
        self.assertTrue(pd.isna(row.pm25_lag_1d))
        self.assertEqual(row.pm25_lag_2d,2.)
        self.assertEqual(row[TARGET],5.)
        self.assertEqual(row.pm25_past_7d_mean,1.)
        self.assertEqual(row.issue_time.hour,23)
        self.assertNotIn(TARGET,PREDICTORS)
        d.loc["2025-01-06":,"pm25_daily_ug_m3"]=999
        pd.testing.assert_series_equal(row[PREDICTORS],features_from_daily(d).iloc[4][PREDICTORS])

    def test_raw_and_saved_feature_parity(self):
        for sid in STATIONS:
            h,_=clean_archive(archive_rows(sid))
            fr=features_from_daily(daily_from_hours(h,START,HIST_END))
            with closing(sqlite3.connect(f"file:{web.station_paths(sid)['features']}?mode=ro",uri=True)) as db:
                stored=pd.read_sql_query("select * from forecast_features order by issue_date",db)
            match=fr.loc[pd.to_datetime(stored.issue_date),PREDICTORS+[TARGET]]
            np.testing.assert_allclose(match,stored[PREDICTORS+[TARGET]],equal_nan=True,atol=1e-8)
            train=stored[stored.split=="train"]
            for a,b in temporal_folds(train):
                self.assertLessEqual(pd.to_datetime(train.iloc[a].target_period_end).max(),pd.to_datetime(train.iloc[b].issue_time).min())
            for left,right in (("train","validation"),("validation","test")):
                self.assertLessEqual(stored[stored.split==left].target_period_end.max(),stored[stored.split==right].issue_time.min())


class Evaluation(unittest.TestCase):
    def test_scores_and_model_serialization(self):
        for sid,(_,sensor) in STATIONS.items():
            rep=web.read_report(sid); art=joblib.load(web.station_paths(sid)["model"])
            self.assertEqual(art["sensor_id"],sensor)
            name=rep["selection"]["model"]
            self.assertEqual(name,min(rep["metrics"]["validation"],key=lambda r:r["mae"])["model"])
            with closing(sqlite3.connect(web.station_paths(sid)["features"])) as db:
                test=pd.read_sql_query("select * from forecast_features where split='test' order by target_date",db)
            saved=np.array([r["prediction_"+name] for r in rep["held_out_examples"]])
            pred=test.persistence_ug_m3 if name=="Persistence" else np.maximum(0,art["estimator"].predict(test[PREDICTORS]))
            np.testing.assert_allclose(saved,pred)
            for row in rep["metrics"]["test"]:
                pred=[r["prediction_"+row["model"]] for r in rep["held_out_examples"]]
                self.assertAlmostEqual(row["mae"],mean_absolute_error(test[TARGET],pred))
                self.assertAlmostEqual(row["rmse"],root_mean_squared_error(test[TARGET],pred))
                self.assertAlmostEqual(row["mse"],row["rmse"]**2)
    def test_fits_and_sealed_dates(self):
        grid=pd.read_csv(TAB/"grid_search.csv"); folds=pd.read_csv(TAB/"folds.csv");p=pd.read_csv(TAB/"predictions.csv")
        self.assertEqual(len(grid),48)
        self.assertEqual(len(folds),9)
        self.assertTrue((folds.label_end<=folds.first_issue).all())
        self.assertTrue(p[p.split=="later"].target_date.gt(HIST_END).all())
        self.assertFalse(p.duplicated(["street","target_date"]).any())


class Website(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        state = patch.dict(os.environ, AIRSCOPE_SNAPSHOT_DIR=folder.name)
        state.start()
        self.addCleanup(state.stop)
        self.client=web.app.test_client()
        self.key=patch.object(web,"OPENAQ_API_KEY","")
        self.key.start();self.addCleanup(self.key.stop)

    def test_routes_and_station_isolation(self):
        for sid,(street,sensor) in STATIONS.items():
            self.assertIn(street.encode(),self.client.get("/?station="+sid).data)
            j=self.client.get("/api/results?station="+sid).get_json()
            self.assertEqual(j["station_id"],sid)
            self.assertEqual(j["live_data"]["status"],"key_missing")
            self.assertEqual(j["selection"],web.read_report(sid)["selection"])
            self.assertIn(street,j["station"])
        self.assertEqual(self.client.get("/api/results?station=missing").status_code,404)
        with patch("app.requests.Session.get",side_effect=web.requests.ConnectionError):
            self.assertEqual(self.client.get("/health").status_code,200)

    def test_followup_and_shared_date(self):
        q="Compare Aram and Rubinyants on test MAE"
        history=[{"role":"user","content":q}]
        ids=web.comparison_stations("Which of those two had lower RMSE?",history,"2960645")
        self.assertEqual(set(ids),{"2960639","2960665"})
        for metric in ("MAE","RMSE"):
            facts,_=web.street_comparisons(ids,"Which had lower "+metric+"?",history)
            for sid in ids:
                report=web.read_report(sid)
                score=web.metric_lookup(report,"test")[report["selection"]["model"]]
                self.assertIn(f"{score[metric.lower()]:.2f}",facts[sid])
        rows,_=web.street_comparisons(ids,"Compare measured daily means",history)
        for sid in ids:self.assertIn("historical replay for 2026-11-28",rows[sid])

    def test_uncertainty_and_unavailable_live_data(self):
        report=web.read_report("2960639")
        facts=web.verified_facts(report)
        self.assertIn("no calibrated prediction interval",facts["uncertainty"])
        live,_=web.street_comparisons(list(STATIONS),"Compare current readings",[])
        self.assertTrue(all("unavailable" in live[sid].lower() for sid in STATIONS))
        missing,_=web.street_comparisons(list(STATIONS),"Compare readings on 2000-01-01",[])
        self.assertTrue(all("no scored replay" in missing[sid] for sid in STATIONS))

    def test_cited_numbers_cannot_be_swapped(self):
        draft={"answer":"The forecast was 41.00 and the measurement was 25.00.","facts":["replay"]}
        facts={"replay":"Historical forecast 25.00 µg/m³. Measured daily mean 41.00 µg/m³."}
        with patch.object(web,"ask_gemma",side_effect=[draft,{"supported":True}]):
            answer,_,source=web.explain_results(facts,"What did the station report?",[])
        self.assertEqual((answer,source),(facts["replay"],"dashboard"))

    def test_chat_rejects_invented_number(self):
        drafts=[{"answer":"The measured mean was 9999 µg/m³.","facts":["replay"]},{"supported":True}]
        with patch.object(web,"ask_gemma",side_effect=drafts):
            res=self.client.post("/api/chat",json={"question":"What was the historical replay?","station_id":"2960639"})
            self.assertEqual(res.status_code,200)
            self.assertNotIn("9999",res.json["answer"])
        self.assertEqual(self.client.post("/api/chat",json={"question":"hello","history":[{"role":"system","content":"x"}]}).status_code,400)

    def test_issue_time_availability_and_artifact_parity(self):
        day=pd.Timestamp("2026-11-27",tz=ZONE)
        sid="2960639";report=web.read_report(sid)
        hour,_=clean_archive(archive_rows(sid))
        rows=[dict(value=v,period_end=(t+pd.Timedelta(hours=1)).isoformat()) for t,v in hour.items()
              if day-pd.Timedelta(days=7)<=t<day+pd.Timedelta(hours=22)]
        fetched=(day+pd.Timedelta(hours=22,minutes=55)).to_pydatetime()
        with tempfile.TemporaryDirectory() as dest,patch.dict(os.environ,{"AIRSCOPE_SNAPSHOT_DIR":dest}),patch.object(web,"datetime",wraps=datetime) as clock:
            clock.now.return_value=(day+pd.Timedelta(hours=23,minutes=4)).to_pydatetime()
            state={"status":"available","hourly":[]}
            self.assertEqual(web.make_live_forecast(sid,report,state)["status"],"missing_cutoff_snapshot")
            web.save_cutoff_snapshot(sid,fetched,rows)
            result=web.make_live_forecast(sid,report,state)
            self.assertEqual(result["target_date"],"2026-11-28")
            expected=report["held_out_examples"][-1]["prediction_"+report["selection"]["model"]]
            self.assertAlmostEqual(result["predicted"],expected,places=6)

if __name__=="__main__": unittest.main()
