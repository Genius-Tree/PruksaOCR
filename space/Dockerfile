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

# Install all third-party runtime dependencies BEFORE copying local source code
# so edits to aksonocr_lite/ or space/app.py rebuild in ~2 seconds using Docker cache.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
      "hatchling>=1.24" \
      "numpy>=1.23" \
      "opencv-python-headless>=4.8" \
      "onnxruntime>=1.17" \
      "pillow>=9.0" \
      "pyclipper>=1.3" \
      "shapely>=2.0" \
      "huggingface_hub>=0.20" \
      "zxing-cpp>=2.2.0" \
      "pypdfium2>=4.26.0" \
      "pythainlp>=5.0.0" \
      "gradio>=6.0.0"

COPY pyproject.toml LICENSE NOTICE README.md ./
COPY aksonocr_lite ./aksonocr_lite
COPY space/app.py space/site_data.py ./
COPY space/samples ./samples

RUN pip install --no-cache-dir --no-deps --no-build-isolation .

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:7860/ > /dev/null || exit 1

CMD ["python", "app.py"]
