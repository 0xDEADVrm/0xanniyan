FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ECHOFORENSICS_DATA_DIR=/app/data \
    ECHOFORENSICS_TRUSTED_ANCHOR=/var/lib/echoforensics-anchor/checkpoint.json

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

RUN useradd --system --uid 10001 --create-home appuser \
    && mkdir -p /app/data /app/private_keys /var/lib/echoforensics-anchor \
    && chown -R appuser:appuser /app

EXPOSE 8000

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
