# AirScope

AirScope is a Jupyter-led PM₂.₅ forecasting study with a Flask dashboard and a local Ollama explanation service.

[![Open in Colab]([https://colab.research.google.com/drive/1WpW6nMddNU3F8nd_4choV0iU65GH6FY_?authuser=2#scrollTo=workspace](https://colab.research.google.com/drive/1WpW6nMddNU3F8nd_4choV0iU65GH6FY_?usp=sharing))
[![Live AWS app](https://51.21.135.235/?station=2960645#history)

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

Open `http://127.0.0.1:8000`. A local `.env` file can hold `OPENAQ_API_KEY`; it is ignored by Git and excluded from the container image. The dashboard fetches recent hourly data for the selected station, caches it briefly, and generates a next-day prediction only when the station has its own trained model and the issue-time coverage rule is met. Set `AIRSCOPE_SOURCE=api` to use API evaluation artifacts. Set `OLLAMA_URL` or `OLLAMA_MODEL` to configure the local explanation service.

## Backend routes

- `GET /` serves the dashboard.
- `GET /api/results?station=<location_id>` returns the selected station's model evaluation, live API data state, and forecast when available.
- `POST /api/chat` accepts a question, selected station ID, and optional recent conversation. The chat remembers the last four exchanges while the station page stays open. Use **Compare streets** or name the stations in a question.
- `GET /health` reports evaluation artifacts, Ollama availability, and whether an OpenAQ key is configured.

Gemma can explain air quality and forecasting concepts in its own words. For station claims it cites evidence assembled by the server. Street comparisons use each selected model’s saved test scores, with potentially different test dates. For historical pollution comparisons the server finds the latest scored date shared by the requested stations and supplies both predictions and measurements. You can also ask about a specific date, or ask for current readings and forecasts when OpenAQ data and station coverage allow. The app checks the draft against its evidence before display. General health explanations use EPA material and link to the source.

## Station selection

The dashboard selector supports these OpenAQ locations. Selecting a street fetches its recent hourly values from that street's own OpenAQ sensor. A station needs its own Jupyter-trained artifacts before AirScope can display its forecast and model comparison.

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

The archive dashboard uses the tuned station release when available. Set AIRSCOPE_MODEL_VERSION=fixed for the fixed-parameter workflow. Original audit copies are in docs/academic_report/historical/. Live forecasts require a station-specific response captured between 22:00 and 23:00 local time (configure AIRSCOPE_SNAPSHOT_DIR for persistent writable storage). Missing snapshots are reported explicitly. Use /api/results for pre-cutoff polling. The public EC2 endpoint has not been verified.
