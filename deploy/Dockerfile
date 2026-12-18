# Image for the Python services (model-init, scorer, graph job, simulator, agent).
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*          # libgomp1: OpenMP runtime needed by LightGBM
WORKDIR /app
COPY deploy/requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY fraudlens_core ./fraudlens_core
COPY simulator ./simulator
COPY ml ./ml
COPY services ./services
COPY graph_job ./graph_job
COPY agent ./agent
ENV PYTHONUNBUFFERED=1
