FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 ONNX_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /srv/backend
COPY backend/requirements*.txt ./
# WITH_TRAINING=0 → inference-only image (ONNX Runtime + FAISS, no PyTorch, much smaller);
# admin "train" jobs then fail with a clear "No module named torch" in Admin → Models.
ARG WITH_TRAINING=1
RUN pip install -r requirements.txt && \
    if [ "$WITH_TRAINING" = "1" ]; then pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-train.txt; fi
COPY backend/ /srv/backend/
COPY data/ /srv/data/
RUN useradd -m app && mkdir -p /srv/models && chown -R app /srv
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -fs http://localhost:8000/api/v1/health || exit 1
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers ${WEB_WORKERS:-2} --proxy-headers --forwarded-allow-ips='*'"]
