FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system airscope && useradd --system --gid airscope --home-dir /app airscope

COPY requirements-web.txt ./requirements-web.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-web.txt

COPY --chown=airscope:airscope app.py forecast_data.py updates.py ./
RUN mkdir -p /app/instance && chown airscope:airscope /app/instance
COPY --chown=airscope:airscope templates ./templates
COPY --chown=airscope:airscope static ./static
COPY --chown=airscope:airscope data ./data

USER airscope
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["gunicorn", "--bind=0.0.0.0:8000", "--workers=2", "--threads=4", "--timeout=390", "--access-logfile=-", "--error-logfile=-", "app:app"]
