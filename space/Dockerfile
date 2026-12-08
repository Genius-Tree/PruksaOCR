FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    HF_HOME=/cache/huggingface \
    AKSONOCR_CACHE=/cache/aksonocr \
    OMP_NUM_THREADS=8

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 \
      libglib2.0-0 \
      fonts-tlwg-garuda-ttf \
      curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml LICENSE NOTICE README.md ./
COPY aksonocr_lite ./aksonocr_lite
COPY space/app.py ./app.py
COPY space/samples ./samples

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . "zxing-cpp>=2.2.0" "pypdfium2>=4.26.0" "pythainlp>=5.0.0" "gradio>=6.0.0"

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:7860/ > /dev/null || exit 1

CMD ["python", "app.py"]
