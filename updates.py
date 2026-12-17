"""Scheduled OpenAQ imports. The experiment's data and fitted artifacts stay read-only."""
import csv
import gzip
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

ZONE = ZoneInfo("Asia/Yerevan")
BUCKET = "https://openaq-data-archive.s3.amazonaws.com/"


def db_path():
    return Path(os.environ.get("AIRSCOPE_SNAPSHOT_DIR", Path(__file__).parent / "instance")) / "updates.sqlite3"


def load(station, name):
    path = db_path()
    if not path.exists():
        return None
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='states'").fetchone():
            return None
        row = db.execute("SELECT payload FROM states WHERE station=? AND name=?", (station, name)).fetchone()
        return json.loads(row[0]) if row else None


def store(db, station, name, data):
    db.execute("INSERT OR REPLACE INTO states VALUES (?,?,?)",
               (station, name, json.dumps(data, allow_nan=False)))


def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS states(station TEXT, name TEXT, payload TEXT, PRIMARY KEY(station,name));
        CREATE TABLE IF NOT EXISTS files(station TEXT, day TEXT, etag TEXT, content BLOB, PRIMARY KEY(station,day));
    """)
    return db


def listing(session, station, start, end):
    """Only accept expected S3 keys within this station's monthly partition."""
    month = start.replace(day=1)
    while month <= end:
        prefix = f"records/csv.gz/locationid={station}/year={month:%Y}/month={month:%m}/"
        response = session.get(BUCKET, params={"list-type": 2, "prefix": prefix}, timeout=(5, 15))
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        if root.findtext("{*}IsTruncated") != "false":
            raise ValueError("Unexpected OpenAQ listing")
        for item in root.findall("{*}Contents"):
            key = item.findtext("{*}Key", "")
            match = re.fullmatch(re.escape(prefix) + rf"location-{station}-(\d{{8}})\.csv\.gz", key)
            if match:
                day = datetime.strptime(match[1], "%Y%m%d").date()
                if start <= day <= end:
                    yield day.isoformat(), key, item.findtext("{*}ETag")
        month = (month + timedelta(days=32)).replace(day=1)


def records(blob, station, sensor, day):
    with gzip.open(io.BytesIO(blob), "rt", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if (row["location_id"] == station and row["parameter"] == "pm25"
                    and (row.get("sensors_id") or row.get("sensor_id")) == str(sensor)):
                try:
                    stamp = datetime.fromisoformat(row["datetime"])
                except ValueError:
                    continue
                if stamp.tzinfo and stamp.astimezone(ZONE).date().isoformat() == day:
                    yield row["datetime"], row.get("units") or row.get("unit"), row["value"]


def refresh_archive(db, session, station, sensor, now):
    """Check for new files and corrections. Commit a complete station update atomically."""
    import pandas as pd
    from forecast_data import HIST_END, clean_archive, daily_from_hours, features_from_daily

    cutoff = date.fromisoformat(HIST_END)
    end = now.date() - timedelta(days=1)
    # Include the context required for a seven-day lag before the first replay.
    start = max(cutoff - timedelta(days=7), end - timedelta(days=99))
    cached = {d: (tag, blob) for d, tag, blob in db.execute(
        "SELECT day,etag,content FROM files WHERE station=? AND day>=?", (station, start.isoformat()))}
    changed = []
    found = False
    for day, key, etag in listing(session, station, start, end):
        found = True
        if not etag:
            raise ValueError("Missing archive version")
        if day in cached and cached[day][0] == etag:
            continue
        response = session.get(BUCKET + key, headers={"If-Match": etag}, timeout=(5, 15))
        response.raise_for_status()
        if not any(records(response.content, station, sensor, day)):
            raise ValueError("Archive file has no matching PM2.5 sensor rows")
        cached[day] = (etag, response.content)
        changed.append((station, day, etag, response.content))
    if not found or not cached:
        raise ValueError("No station files available")

    raw = pd.DataFrame((row for d, (_, blob) in sorted(cached.items())
                        for row in records(blob, station, sensor, d)),
                       columns=["timestamp", "units", "value"])
    if raw.empty:
        raise ValueError("No matching PM2.5 readings")
    last = date.fromisoformat(max(cached))
    hours, audit = clean_archive(raw, start.isoformat(), last.isoformat())
    daily = daily_from_hours(hours, start, last)
    usable = daily.loc[daily.index > pd.Timestamp(cutoff), "pm25_daily_ug_m3"].dropna()
    if hours.empty or hours.index.max().date() <= cutoff:
        raise ValueError("No valid post-study hours")
    history = [{"date": d.date().isoformat(), "valid_hours": int(row.valid_hours),
                "value": None if pd.isna(row.pm25_daily_ug_m3) else float(row.pm25_daily_ug_m3)}
               for d, row in daily.iterrows() if d.date() > cutoff]
    data = {"history": history, "sensor": sensor, "source": "OpenAQ archive",
            "latest_day": usable.index[-1].date().isoformat() if not usable.empty else None,
            "last_hour_end": (hours.index[-1] + pd.Timedelta(hours=1)).isoformat(),
            "last_hour_mean": float(hours.iloc[-1]), "audit": audit}
    with db:
        db.executemany("INSERT OR REPLACE INTO files VALUES (?,?,?,?)", changed)
        store(db, station, "archive", data)
        store(db, station, "check", {"status": "ok", "last_success": now.isoformat(),
                                     "last_attempt": now.isoformat(), "files_changed": len(changed)})
    return features_from_daily(daily)


def next_run(now):
    hourly = now.replace(minute=5, second=0, microsecond=0)
    if hourly <= now:
        hourly += timedelta(hours=1)
    candidates = [hourly, now.replace(hour=22, minute=50, second=0, microsecond=0),
                  now.replace(hour=23, minute=0, second=0, microsecond=0)]
    return min(t for t in candidates if t > now)


if __name__ == "__main__":
    # One lightweight scheduler per Compose project, independent of web visits/workers.
    while True:
        try:
            subprocess.run([sys.executable, "-m", "flask", "--app", "app", "refresh"],
                           check=True, timeout=600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(f"Refresh incomplete, retrying at the next scheduled check: {exc}", flush=True)
        now = datetime.now(ZONE)
        due = next_run(now)
        print("Next OpenAQ check", due.isoformat(), flush=True)
        time.sleep((due - now).total_seconds())
