# AirScope

**Individual machine learning project at the French University in Armenia (UFAR)**

Faculty of IMA · Year 3 · Academic year 2026–2027

**Student** Arame Gevorgyan &nbsp; · &nbsp; **Supervisor** Varazdat Avetisyan

[Open the MVP on AWS](https://51.21.135.235/) · [Open in Google Colab](https://colab.research.google.com/drive/1WpW6nMddNU3F8nd_4choV0iU65GH6FY_) · [Download the Colab ZIP](https://github.com/aramegevorgyan/AirScope/raw/refs/heads/app/colab/AirScope_project.zip) · [Read the academic report](docs/academic_report/ACADEMIC_REPORT.pdf)

AirScope forecasts the next day’s average PM₂.₅ at three monitoring stations in Yerevan. It compares persistence, linear regression, random forest and histogram gradient boosting using time-ordered data. Gemma 3n E2B explains verified results and compares streets.

**To run in Colab**, download `AirScope_project.zip` above, open the notebook, choose **Runtime → Run all** and upload the ZIP when prompted. Keep the file compressed. The default run uses the saved models. Enable `retrain` to rebuild them or `enable_gemma` for chat.

The MVP shows the measurement date and coverage for each street. The public OpenAQ archive is delayed. Historical replays use past observations and are labeled separately from live forecasts. The demo link depends on the EC2 instance being online.

## Run the project

Install the pinned Python dependencies in the project virtual environment and start the controller notebook, then run all cells:

```bash
python -m pip install -r requirements.txt
jupyter lab main.ipynb
```

The controller runs collection, cleaning, exploration, feature preparation, model evaluation, explanation, and the additional-station build in order. The dashboard includes trained Rubinyants and Arshakunyats snapshots from the OpenAQ public archive through November 28, 2026. Step 7 follows the configured source, using the packaged archive by default or authenticated v3 hourly data in API mode. For offline archive replay, set `AIRSCOPE_ARCHIVE_DIR` to a directory containing the daily CSV.gz files in a subdirectory named for each location ID. Set `source = "archive"` to use the saved Aram Street snapshot. Set `source = "api"` to use the authenticated OpenAQ import for Aram Street.

## Start the web app

Run the notebook pipeline through model evaluation first. Start Ollama and make sure `gemma3n:e2b` is installed. In another terminal:

```bash
ollama serve
ollama pull gemma3n:e2b
```

Then start the Flask app from the AirScope directory:

```bash
python app.py
```

Open `http://127.0.0.1:8000`. With Flask alone, run `python -m flask --app app refresh` to update the saved readings. Docker Compose runs updates automatically. Keep `OPENAQ_API_KEY` in the environment or a private, ignored `.env` file. Set `OLLAMA_URL` or `OLLAMA_MODEL` to configure Ollama.

## Automatic OpenAQ updates

Run `docker compose up -d --build` for the standard local stack. On the existing EC2 server, the deployed `compose.yaml` is the project's `compose.ec2.yaml`. It uses the server's preinstalled text-only Gemma tag. Keep the same Compose project directory so Docker reuses the model and data volumes.

- The updater checks all three stations on startup and at five minutes past every hour, including when nobody visits. It also runs at 22:50 and 23:00 in Asia/Yerevan for pre-issue collection and forecast generation. Check `docker compose logs --tail 20 updater` and `/health`. A failed check preserves the last successful archive and records an error. The dashboard shows an overdue warning after two hours.
- The [OpenAQ archive](https://docs.openaq.org/aws/about) publishes files about 72 hours after the end of each local day. The importer checks S3 object versions in a rolling 100-day window and only downloads new or revised files. It uses the same sensor IDs, unit, timestamp cleaning and hourly aggregation as the experiment. Source files and dashboard state persist in `/app/instance/updates.sqlite3` in the `cutoff-snapshots` volume. Keep that volume when updating containers.
- The dashboard shows the latest archived hour, the newest file's coverage and the last day with at least 18 valid hours. Open tabs recheck every five minutes and when they become visible. Chat uses the same saved data. Historical replays require 17 eligible hours before 22:00 the previous day and a measured outcome. These replays leave the original test metrics unchanged.
- An optional OpenAQ v3 key enables hourly API downloads. After setting it in the server environment, recreate both services with `docker compose up -d --no-deps --no-build --force-recreate web updater`. Without a timely 22:00–23:00 API snapshot the site withholds the next-day forecast. Archive data alone cannot establish what had arrived before the issue time.
- For Jupyter, run [10_dashboard_updates.ipynb](10_dashboard_updates.ipynb) or set `update_dashboard = True` in [main.ipynb](main.ipynb). The online step is optional to keep the academic workflow reproducible offline. The local notebook and EC2 each use their own database.

## Backend routes

- `GET /` serves the dashboard.
- `GET /api/results?station=<location_id>` returns the selected station's model evaluation, live API data state, and forecast when available.
- `POST /api/chat` accepts a question, selected station ID, and optional recent conversation. The chat remembers the last four exchanges while the station page stays open. Use **Compare streets** or name the stations in a question.
- `GET /health` reports evaluation artifacts, Ollama availability, and whether an OpenAQ key is configured.

Gemma can explain air quality and forecasting concepts in its own words. For station claims it cites evidence assembled by the server. Street comparisons use each selected model’s saved test scores, with potentially different test dates. For historical pollution comparisons the server finds the latest scored date shared by the requested stations and supplies both predictions and measurements. You can also ask about a specific date, or ask for current readings and forecasts when OpenAQ data and station coverage allow. The app checks the draft against its evidence before display. General health explanations use EPA material and link to the source.

## Station selection

The dashboard selector supports these OpenAQ locations. Selecting a street displays the saved measurements for that street’s own OpenAQ sensor. A station needs its own Jupyter-trained artifacts before AirScope can display its forecast and model comparison.

- 32 Aram Street (location `2960639`): the current local dataset and evaluation.
- 27/16 Rubinyants Street (location `2960665`).
- 27/3 Arshakunyats Street (location `2960645`).

Every street keeps the same dashboard layout. When a station has no local model artifacts yet, its live readings and grounded sensor Q&A remain in that layout while forecast and comparison values show as pending. It never reuses another street’s forecast or scores. Additional station artifacts belong under `data/stations/<location_id>/`.

## Container deployment files

`Dockerfile` runs the Flask app with Gunicorn. `docker-compose.yml` defines the private Ollama service, persistent model storage, and the web service. The web image includes the local `data/` snapshot used by the dashboard. `.env` files are excluded from the image and repository; only non-secret configuration belongs in `.env.example`. The current archive artifacts are required at image build time for the dashboard to report healthy.

## AWS EC2

The app is prepared to run as a container behind an HTTPS reverse proxy. Ollama is not published on the host network. Choose an EC2 size that can hold the Ollama model in memory; the web process can still show verified dashboard results if Ollama is temporarily unavailable.

## UFAR academic experiment

Run all cells of `main.ipynb` with the archive source, or use the command in [reproduction instructions](docs/academic_report/REPRODUCIBILITY.md). The packaged ZIP archives enable offline reconstruction. Step 7 follows the configured source. Steps 8 and 9 run training-only temporal Grid Search, score the later reserved dates and export the report. [Full report](docs/academic_report/ACADEMIC_REPORT.md) · [PDF](docs/academic_report/ACADEMIC_REPORT.pdf) · [evidence tables](docs/academic_report/tables/) · [exam checklist](docs/academic_report/EXAM_REQUIREMENTS_CHECKLIST.md).

The archive dashboard uses the tuned station release when available. Set AIRSCOPE_MODEL_VERSION=fixed for the fixed-parameter workflow. Original audit copies are in docs/academic_report/historical/. Live forecasts require a station-specific response captured between 22:00 and 23:00 local time (configure AIRSCOPE_SNAPSHOT_DIR for persistent writable storage). Missing snapshots are reported explicitly. The updater schedules pre-cutoff polling independently of browser requests.
