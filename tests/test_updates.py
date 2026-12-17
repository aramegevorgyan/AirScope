"""Offline scheduler, correction, isolation and failure tests with synthetic inputs."""
import gzip
import os
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

import requests

import app
import updates


class Refresh(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = patch.dict(os.environ, AIRSCOPE_SNAPSHOT_DIR=folder.name, AIRSCOPE_SCHEDULED="1")
        env.start()
        self.addCleanup(env.stop)
        no_key = patch.object(app, "OPENAQ_API_KEY", "")
        no_key.start()
        self.addCleanup(no_key.stop)
        self.sid = "2960639"
        self.sensor = 10141051
        self.now = datetime(2026, 12, 5, 9, 5, tzinfo=updates.ZONE)
        self.session = Mock()
        self.day = "2026-11-29"

    def update(self, tag, value=20, count=19, sensor=10141051):
        rows = ["location_id,sensors_id,datetime,parameter,units,value"]
        for h in range(count):
            rows.append(f"{self.sid},{sensor},{self.day}T{h:02}:15:00+04:00,pm25,µg/m³,{value}")
        self.session.get.return_value.content = gzip.compress("\n".join(rows).encode())
        with closing(updates.connect()) as db, patch.object(updates, "listing", return_value=[(self.day, "file", tag)]):
            return updates.refresh_archive(db, self.session, self.sid, self.sensor, self.now)

    def test_incremental_correction_and_isolation(self):
        self.update("first")
        self.update("first")
        self.assertEqual(self.session.get.call_count, 1)
        self.assertEqual(app.update_info(self.sid)["files_changed"], 0)
        self.update("second", value=24)
        self.assertEqual(app.read_latest_observation(self.sid)["value"], 24)
        self.assertIsNone(updates.load("2960645", "archive"))
        with self.assertRaises(ValueError):
            self.update("third", sensor=10141068)
        self.assertEqual(app.read_latest_observation(self.sid)["value"], 24)
        self.assertEqual(len(app.updated_history(self.sid)), 1)

    def test_partial_day_visible_but_excluded(self):
        self.update("short", count=17)
        self.assertIsNone(app.updated_history(self.sid)[-1]["value"])
        self.assertEqual(app.read_latest_observation(self.sid)["date"], "2026-11-28")
        client = app.app.test_client()
        response = client.get("/api/results?station=" + self.sid).json
        self.assertEqual(response["updates"]["latest_file"]["valid_hours"], 17)
        self.assertEqual(response["live_forecast"]["status"], "key_missing")
        self.assertIn(b"Daily mean withheld", client.get("/").data)

    def test_source_outage_retains_previous_success(self):
        self.update("initial")
        with patch.object(updates, "listing", side_effect=requests.Timeout), self.assertLogs(app.app.logger):
            failed = app.refresh_all()
        self.assertEqual(len(failed), 3)
        self.assertEqual(app.update_info(self.sid)["status"], "error")
        self.assertEqual(app.update_info(self.sid)["last_success"], self.now.isoformat())
        self.assertEqual(app.read_latest_observation(self.sid)["value"], 20)

    def test_schedule(self):
        for h, m, expected in [(9, 5, "10:05"), (22, 5, "22:50"), (22, 50, "23:00"),
                                (23, 0, "23:05"), (23, 5, "00:05")]:
            start = self.now.replace(hour=h, minute=m)
            due = updates.next_run(start)
            self.assertGreater(due, start)
            self.assertEqual(due.strftime("%H:%M"), expected)

    def test_scheduled_api_reads_persisted_state_only(self):
        with closing(updates.connect()) as db, db, patch.object(app, "OPENAQ_API_KEY", "test"):
            now = datetime.now(updates.ZONE)
            for age, expected in [(1, "available"), (3, "stale")]:
                with db:
                    updates.store(db, self.sid, "api", {"fetched_at": (now-timedelta(hours=age)).isoformat(),
                                                       "status": "available"})
                with patch.object(app, "_openaq_get", side_effect=AssertionError):
                    self.assertEqual(app.fetch_live_station_data(self.sid)["status"], expected)

    def test_comparison_uses_latest_shared_complete_date(self):
        self.update("first")
        with closing(updates.connect()) as db, db:
            updates.store(db, "2960665", "archive", {"history": [
                {"date": self.day, "value": 17, "valid_hours": 20},
                {"date": "2026-11-30", "value": 12, "valid_hours": 21}]})
        facts, _ = app.street_comparisons([self.sid, "2960665"], "Compare latest readings", [])
        self.assertTrue(all(self.day in item for item in facts.values()))
        self.assertIn("17.00", facts["2960665"])
        self.assertIn("20.00", facts[self.sid])
