# Reproduction and hosting

Use the AirScope repository root as the working directory. The reference run used the existing Python 3.14 environment on Linux. Dependencies for the notebook workflow are pinned in requirements.txt. Inside a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 main.ipynb
python -m unittest discover -s tests -v
```

Keep source set to archive in main.ipynb. The controller runs 01–09 with fresh kernels. The Aram SQLite snapshot is used by default; refresh_data=True rebuilds it from the packaged archive. Step 07 reads the two other ZIP mirrors. Step 03 uses raw historical members from all three. Step 08 freezes station winners before scoring any later rows. Step 09 exports evaluation plots and builds the report material. No key or internet connection is required to replay the data after dependencies are installed. Ollama is optional for the notebook explanation because notebook 06 has a verified fallback. Runtime and timestamps may vary. The seed is 42, and model training uses one worker. Compare numerical values at sensible floating-point precision.

Use tables/folds.csv, grid_search.csv, parameters.csv, periods.csv, scores.csv, predictions.csv and selection.csv to reconstruct scores and decisions. Correlations and EDA concern the historical window only. The original reports and fitted models are in historical/<location_id>/ beside initial-state.json. Each data/raw/<id>.zip contains compressed daily source files from the public archive; the manifest records checksums. Keep the ZIPs unchanged when updating the live API. Credentials belong in the environment. The academic protocol is tied to the packaged archive; authenticated API mode runs the operational notebooks separately.

To start the local site, run python app.py and visit http://127.0.0.1:8000. Install gemma3n:e2b in your running Ollama service to use chat. AIRSCOPE_MODEL_VERSION=tuned selects the new archive artifact set (default); fixed uses the original fixed-parameter workflow outputs. A valid cached issue-time response is needed for live predictions. In Docker Compose the updater checks each station hourly, then at 22:50 and 23:00 Asia/Yerevan. With a configured API key it captures a pre-issue snapshot and checks coverage before forecasting. The shared volume retains the snapshots and cached archive data. The web page displays a dated replay or availability status when live requirements are unmet.

For an EC2 Linux host with Docker and Compose, copy the project including data/ and the new forecasting module, set OPENAQ_API_KEY privately if live data are desired, then run docker compose up -d --build. Run docker compose ps and inspect the model-pull job. Check curl http://127.0.0.1:8000/health on the host. Gunicorn serves Flask on container port 8000; the host binding is loopback. Use an HTTPS reverse proxy for public access. Keep Ollama private. Named volumes store the Ollama weights and the station cutoff snapshots. Size the host for the actual Gemma weights and measure latency on the chosen hardware. The [AWS MVP](https://51.21.135.235/) was verified over HTTPS on 17 December 2026 with the archive and Gemma available.

To rebuild the typeset PDF after the notebook exports, run `python docs/academic_report/build_report.py --pdf` from the repository root. The Markdown report is portable and includes relative figure paths. The PDF build requires local Chromium and Poppler (pdfinfo). The first print identifies the page for each section. The second fills the contents page and verifies that its destinations stayed fixed. Screenshots are captures of local Flask pages; measured data freshness or chat availability can change independently of historical evaluation results.

The local web image was built with `docker build -t airscope:ufar-academic .`. A temporary network-isolated instance served all three pages with Gunicorn and reproduced one saved prediction for every station. This checks the image and model-loading path separately from deployment on AWS.

A second fresh-kernel run in a temporary checkout started with no derived databases or fitted candidate models. It had the three raw ZIPs and the preserved historical reference reports. Network access to external hosts and Ollama was disabled for this run. It completed every controller step, including the verified explanation fallback, and reproduced the validation-selected families and the validation, historical and later MAEs at all three stations.

## Google Colab

Download [AirScope_project.zip](https://github.com/aramegevorgyan/AirScope/raw/refs/heads/app/colab/AirScope_project.zip), open the [Colab notebook](https://colab.research.google.com/drive/1WpW6nMddNU3F8nd_4choV0iU65GH6FY_) and choose **Runtime → Run all**. Upload the ZIP unchanged when prompted. Enable **retrain** for the full experiment or **enable_gemma** for model explanations. Save your results before the runtime ends.
