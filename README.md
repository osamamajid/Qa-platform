# مرجع — Hybrid Semantic Q&A Platform (Arabic / English)

A Stack-Overflow-style question & answer platform. When a user asks a question, it returns the
**10 most relevant existing questions and their answers**, ranked by a real multi-stage pipeline:

```
user question → Arabic/English preprocessing
  → BM25 top-50 ∥ TF-IDF top-50 (∥ Siamese dense top-50) → RRF fusion (deduplicated, scores kept)
  → Siamese network cosine similarity (shared-weight encoder)
  → 25-feature vector per candidate
  → LightGBM LambdaMART (objective=lambdarank, grades 0–3, monotone constraints)
  → top-10 → questions + accepted / top answers from PostgreSQL
```

Stack: FastAPI · SQLAlchemy 2 · Alembic · PostgreSQL 16 · Redis · PyTorch · scikit-learn · rank-bm25 ·
LightGBM · React 18 · TypeScript · Vite · Tailwind · Recharts · Docker Compose · nginx.

## What works (verified in this repo)

- Register / login / logout (bcrypt, JWT in an httpOnly cookie + CSRF header, token revocation), password reset, roles (user, moderator, admin).
- Questions, answers, accepting answers, votes with reputation, comments, notifications, tags, categories, profiles.
- Intelligent search with all four stages, search logging, Redis result cache, feedback (helpful / not helpful → `relevance_judgments`).
- Duplicate check while typing a new question.
- Admin: dashboard, analytics, search logs, users and roles, dataset upload, model registry, training a candidate model, evaluation, **explicit** activation (never automatic).
- Experiments A–F, ablation, Arabic vs English breakdown, latency → [`docs/research.md`](docs/research.md).
- 110 backend tests (unit + integration on real PostgreSQL and Redis, including multi-worker cases) and 4 frontend tests.
- Queries with no word or character overlap with any stored question are flagged `low_confidence`, and the UI says the results may be unrelated (a hard cutoff was measured and rejected: it hid real dialect questions).
- Background training/evaluation jobs report running/done/failed with the error in **Admin → Models**.
- Every trained bundle stores its own **held-out** NDCG@10/MRR (20% of duplicate groups never seen in training); a model without them cannot be activated.

## Measured results (synthetic demo data — not a benchmark)

5-fold cross-validation grouped by duplicate group; test questions and their duplicates are never seen in training.

| Pipeline | NDCG@10 | MRR | Recall@50 |
|---|---|---|---|
| C: BM25 + TF-IDF | 0.389 | 0.544 | 0.586 |
| F: + Siamese + LambdaMART | 0.541 | 0.710 | 0.586 |
| F + Siamese as a 3rd candidate source (default) | 0.551 | 0.710 | 0.620 |

Search latency on one CPU thread: mean 5 ms, P95 7 ms. Full tables, ablation and error analysis are in `docs/research.md`.
**The demo set has only 128 questions in 32 groups**, so these numbers show that the pipeline works; they don't predict real-world quality.

## Real benchmark: NSURL-2019 Task 8 (Arabic question similarity, Mawdoo3)

10,432 Arabic questions from 11,997 human-labeled pairs (train split; the official test labels are not public).
Duplicate groups are the connected components of the "same meaning" pairs. Same protocol as above (5-fold CV,
grouped), 300 sampled queries per fold. Full report: [`docs/research_nsurl.md`](docs/research_nsurl.md).

| Pipeline | NDCG@10 | MRR | Recall@50 |
|---|---|---|---|
| C: BM25 + TF-IDF | 0.740 | 0.737 | 0.967 |
| D: Siamese only | 0.800 | 0.807 | 0.946 |
| F: + Siamese + LambdaMART | 0.850 | 0.852 | 0.967 |
| F + Siamese as a 3rd candidate source (default) | **0.858** | **0.858** | 0.979 |

With real training data the Siamese network is the strongest single signal (removing it from LambdaMART:
0.850 → 0.777). Pair classification on held-out pairs: F1 0.899 with the Siamese cosine (these pairs skew
positive because negatives that cross folds are excluded, so the number is not comparable to the shared-task leaderboard).

The production bundle can be trained on it:

```bash
git clone --depth 1 https://github.com/AliOsm/semantic-question-similarity /tmp/sqs   # contains data_dir/train.csv
python backend/scripts/import_nsurl.py /tmp/sqs/data_dir/train.csv                   # → data/raw/nsurl2019_*.jsonl
python backend/scripts/train.py --extra-data data/raw/nsurl2019_q2q.jsonl            # held-out NDCG@10 ≈ 0.84
python backend/scripts/evaluate.py --data data/raw/nsurl2019_q2q.jsonl --pairs data/raw/nsurl2019_pairs.jsonl \
       --max-queries 300 --out docs/research_nsurl.md --json data/evaluation/results_nsurl.json
```

NSURL is Modern Standard Arabic: Iraqi or other dialect questions still need dialect examples of their own.
Cite: Seelawi et al., *NSURL-2019 Task 8: Semantic Question Similarity in Arabic*, ACL Anthology 2019.nsurl-1.1.

## Quick start without Docker (Linux)

```bash
# 1. services (PostgreSQL 16 on :5433, Redis on :6380; uses local binaries)
bash backend/scripts/dev_services.sh start
psql postgresql://postgres@localhost:5433/postgres -c "CREATE DATABASE qa"

# 2. backend
cd backend
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
export DATABASE_URL=postgresql+psycopg://postgres@localhost:5433/qa REDIS_URL=redis://localhost:6380/0 \
       MODEL_DIR=$PWD/../models/bundles JWT_SECRET=$(python -c "import secrets;print(secrets.token_hex(32))") \
       COOKIE_SECURE=false ADMIN_PASSWORD='ChooseAStrong1'
alembic upgrade head
python scripts/seed_demo.py          # 128 demo questions + accepted answers, and the admin account
python scripts/evaluate.py           # experiments A–F → docs/research.md
python scripts/train.py              # model bundle → models/bundles/<version>/
uvicorn app.main:app --port 8000     # first start activates the only bundle (bootstrap)

# 3. frontend
cd ../frontend && npm install && npm run dev    # http://localhost:5173 (proxies /api to :8000)
```

Run tests: `cd backend && pytest -q` (starts the local PostgreSQL/Redis automatically) and `cd frontend && npm test`.

## Docker

```bash
cp .env.example .env      # set POSTGRES_PASSWORD, JWT_SECRET, ADMIN_PASSWORD
docker compose --env-file .env -f deployment/docker-compose.yml up --build -d
docker compose --env-file .env -f deployment/docker-compose.yml exec backend python scripts/seed_demo.py
docker compose --env-file .env -f deployment/docker-compose.yml exec backend python scripts/train.py --out /srv/models
docker compose --env-file .env -f deployment/docker-compose.yml restart backend
# open http://localhost:8080
```

Production: add `-f deployment/docker-compose.prod.yml` (restart policies, 4 workers, secure cookies, daily `pg_dump` with 7-day retention into `./backups`). Put TLS in front (or terminate it in nginx). The app refuses to start in production with a weak `JWT_SECRET` or `COOKIE_SECURE=false`.

## Models

| Backend | What it is | When |
|---|---|---|
| `hashing` (default) | PyTorch Siamese encoder trained from scratch: hashed words/bigrams/char-3-grams → EmbeddingBag → MLP; in-batch contrastive loss + BM25 hard negatives | Works offline |
| `sbert` | `sentence-transformers` multilingual model (e.g. `paraphrase-multilingual-mpnet-base-v2`, `intfloat/multilingual-e5-base`) fine-tuned with MultipleNegativesRankingLoss | Needs the model files (Hugging Face access or a local path) |

Train with `python scripts/train.py --backend sbert --sbert-model <name or local dir>`, run `scripts/evaluate.py`, then compare and activate from **Admin → Models**.
Choose the model by these measurements, not by assumption.

## Your own data

`scripts/seed_demo.py --data file.(csv|json|jsonl)` or **Admin → Models → Import data**. Fields:
`question_id, question_title, question_body, answer_text, category, language, tags, duplicate_group`.
`duplicate_group` (questions with the same meaning share a value) is the label used for training and evaluation.
A licensed real source: the Stack Exchange data dump (CC BY-SA) with its "duplicate of" links.

## Limitations (honest list)

- **Demo data is synthetic and tiny.** Real evaluation needs real labeled data (see above).
- **On the tiny demo set the offline Siamese model is weak on its own** (experiment D, NDCG@10 0.144); trained on NSURL-2019 it becomes the strongest signal (D = 0.800). A pretrained multilingual encoder should improve English↔Arabic and dialect matching further. In the build environment huggingface.co was blocked, so the `sbert` path is implemented but **untested here**.
- **Stage-1 recall is the bottleneck** (about 40% of true duplicates never reach the top 50), mostly cross-language pairs.
- **Docker images were not built here** (no Docker daemon in the build sandbox); `docker compose config` validates both files. Run the commands above on a machine with Docker.
- The whole corpus is re-indexed in memory after a write. That's fine for tens of thousands of questions; for millions, move BM25 to OpenSearch and vectors to pgvector/FAISS (the `DenseIndex` and `BM25Index` classes are the swap points).
- Training and evaluation jobs run in background threads of the API process. Use a separate worker for big datasets.
- Password-reset emails need `SMTP_HOST` (plus `SMTP_USER`/`SMTP_PASSWORD`/`PUBLIC_URL`). Without it, development logs the link; production sends nothing and logs an error. Email address verification is not implemented. There's no rich-text editor; plain text with ``` code blocks only.
- The offline Siamese model gives even nonsense text cosine similarities up to about 0.7, so its scores cannot tell "unrelated" from "related"; the `low_confidence` flag relies on lexical evidence for that reason. A pretrained encoder would allow a real semantic threshold.

Docs: [architecture](docs/architecture.md) · [database](docs/database.md) · [API](docs/api.md) · [research](docs/research.md)
