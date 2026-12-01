# syntax=docker/dockerfile:1
FROM python:3.12-slim

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY serving/serve.py serving/inference.py ./
COPY model/model.pt /opt/model/model.pt

ENV MODEL_DIR=/opt/model PORT=8080 TORCH_NUM_THREADS=0 PYTHONUNBUFFERED=1
EXPOSE 8080
ENTRYPOINT ["python", "serve.py"]
