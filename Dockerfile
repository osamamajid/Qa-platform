# Single-service image: React build + FastAPI on one origin (Railway, Koyeb, Fly, any Docker host).
FROM node:22-alpine AS web
WORKDIR /w
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ .
RUN npm run build

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt          # inference only: ONNX Runtime + FAISS, no PyTorch
COPY backend/ backend/
COPY models/bundles/20261207-115536-onnx-int8/ models/bundles/20261207-115536-onnx-int8/
COPY data/raw/demo_topics.json data/raw/demo_topics.json
COPY --from=web /w/dist /srv/web
ENV FRONTEND_DIST=/srv/web MODEL_DIR=/srv/models/bundles ENVIRONMENT=production \
    AUTO_MIGRATE=1 SEED_DEMO_DATA=1 REDIS_URL="" ONNX_THREADS=1 FAISS_OPT_LEVEL=generic
RUN useradd -m app && chown -R app /srv
USER app
WORKDIR /srv/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:${PORT:-8000}/api/v1/health || exit 1
# migrations, demo seed and the JWT signing key are handled at startup (AUTO_MIGRATE)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
