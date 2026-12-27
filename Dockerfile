FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/model \
    DETECTOR_FILE=yolo11n.pt \
    PORT=5000

WORKDIR /app

# System libraries required by opencv / ultralytics (libGL + glib)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch keeps the image far smaller than the default CUDA build
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements-web.txt ./
RUN pip install -r requirements-web.txt

COPY app.py ./
COPY templates ./templates
COPY model ./model

EXPOSE 5000

CMD ["python", "app.py"]
