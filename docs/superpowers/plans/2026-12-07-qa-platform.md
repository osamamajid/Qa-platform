# Hybrid Semantic Q&A Platform — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A working Stack-Overflow-style Arabic/English Q&A platform. When someone asks a question, it returns the 10 most relevant existing questions and their answers, ranked by BM25+TF-IDF → Siamese → LightGBM LambdaMART.

**Architecture:** FastAPI monolith (`backend/app`) with SQLAlchemy 2 on PostgreSQL 16, Alembic migrations, Redis for search cache and rate limiting. The ML pipeline lives in `backend/ai_engine` as a library with no web or database imports. The app loads it once at startup and rebuilds the lexical index and embedding cache whenever questions change. React + TypeScript + Vite + Tailwind SPA in `frontend/`. Docker Compose ties together nginx, frontend, backend, worker, postgres and redis.

**Tech Stack:** Python 3.12/3.13, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic, psycopg 3, bcrypt (passlib), PyJWT, rank_bm25, scikit-learn, PyTorch, sentence-transformers (optional backend), LightGBM ≥4, pytest, httpx; React 18, TS 5, Vite 5, Tailwind 3, React Router, TanStack Query, Recharts, Playwright.

**Spec:** `docs/spec/master-prompt.md` (the attached master prompt, copied verbatim)

## Global Constraints

- Search pipeline order is fixed: preprocessing → BM25 top-50 + TF-IDF top-50 → fusion (dedupe, keep source + scores, RRF optional) → Siamese cosine → features → LambdaMART → top 10 → answers from PostgreSQL.
- Relevance grades 0–3 (0 not, 1 slightly, 2 relevant, 3 highly relevant); `objective="lambdarank"`; groups by query; split by query.
- Lexical and semantic preprocessing are separate configs. Stopwords are removed for lexical retrieval only, never for semantic encoder input.
- Arabic normalization: alef variants → ا, ى → ي, diacritics and tatweel removed, mixed Arabic/English kept.
- Scores are labelled "relevance score" / "semantic similarity", never "probability" or "confidence".
- No hardcoded results, no hand-assigned ranking scores, no invented metrics. Every number in docs comes from `scripts/evaluate.py` output.
- Production model is never replaced automatically: a new version is `candidate` until an admin activates it.
- Secrets come only from env (`.env.example` documents them). Passwords use bcrypt. JWT is in an httpOnly cookie plus a CSRF header for state-changing requests.
- API prefix `/api/v1`, with consistent error body `{ "error": { "code", "message", "details" } }`.
- Synthetic data (`data/raw/demo_topics.json`) is for demos and integration tests only. Docs must say so.

## Environment facts (checked 2026-12-07 in the build sandbox)

| Item | Status | Consequence |
|---|---|---|
| PostgreSQL 16 binaries, Redis server, Node 22 | available | real DB + cache in tests and local run |
| Docker CLI | present, **daemon not running** | compose files written, but `docker compose up` cannot be verified here; verify on the user's machine |
| huggingface.co | **blocked by egress proxy** | pretrained `paraphrase-multilingual-mpnet-base-v2` / `multilingual-e5` can't be downloaded here. Siamese ships with two backends: `hashing` (trains from scratch, works offline) and `sbert` (fine-tunes a pretrained model when the host can reach HF). Model choice is made by `scripts/evaluate.py`, not assumed. |
| Labeled data | only 128 synthetic questions / 32 topics | real evaluation needs a licensed labeled set (e.g. the Stack Exchange data dump, CC BY-SA, duplicate links as labels; or the Quora Question Pairs set for English). `scripts/import_dataset.py` takes CSV/JSON/JSONL. |

## Baseline already measured (prototype in `qa_search/`, 4-fold, held-out paraphrases)

| Pipeline | NDCG@10 | MRR | P@3 | Recall@50 |
|---|---|---|---|---|
| BM25+TF-IDF | 0.395 | 0.529 | 0.263 | 0.586 |
| Siamese (hashing, from scratch) only | 0.314 | 0.347 | 0.227 | 0.586 |
| + LambdaMART | 0.513 | 0.696 | 0.427 | 0.586 |

Reading: LambdaMART adds real lift. Stage-1 recall is the bottleneck, mostly English queries whose duplicates are in Arabic. A pretrained multilingual encoder also used as a **third candidate source** (dense top-50) is the main planned fix (Task 6). This table is replaced by `docs/research.md` once Tasks 5–7 run.

## Review Focus

1. **A question added after startup must be findable right away.** Index and embedding cache refresh on create, update and delete. Test: `test_new_question_is_searchable` (Task 9).
2. **Empty, whitespace-only, emoji-only or 5,000-character queries return 422 or empty results, not a 500.** Test: `test_search_rejects_bad_queries` (Task 9).
3. **Corpus smaller than 50 (including 0 questions).** Retrieval returns what exists, and LambdaMART is skipped below 2 candidates. Test: `test_pipeline_tiny_corpus` (Task 7).
4. **A question with no answers, or with no accepted answer, still appears in results with `accepted_answer: null` and a `top_answer` fallback.** Test: `test_result_without_accepted_answer` (Task 9).
5. **Mixed-language query** ("كيف اضبط firewall على Ubuntu") is normalized once, and Latin tokens are kept and matched. Test: `test_mixed_query_keeps_latin_terms` (Task 3).

---

## File Structure

```
backend/
  app/
    main.py                  app factory, lifespan loads SearchService
    core/config.py           Settings (pydantic-settings), all env vars
    core/security.py         hash/verify password, JWT encode/decode, CSRF
    core/errors.py           AppError + handlers → error body
    database/session.py      engine, SessionLocal, get_db
    models/*.py              SQLAlchemy models, one file per aggregate (user, qa, taxonomy, search, ml, notify)
    schemas/*.py             Pydantic I/O models
    repositories/*.py        DB queries only
    services/search_service.py   bridges ai_engine ↔ DB, cache, logging
    services/qa_service.py, auth_service.py, admin_service.py
    middleware/rate_limit.py Redis sliding window
    api/v1/{auth,users,questions,answers,votes,comments,taxonomy,search,admin,health}.py
  ai_engine/
    preprocessing/{normalize.py, lang.py, config.py}
    retrieval/{bm25.py, tfidf.py, dense.py, fusion.py}
    semantic/{siamese_network.py, embeddings.py, similarity.py, pairs.py}
    ranking/{feature_engineering.py, lambdamart.py}
    evaluation/{metrics.py, experiments.py}
    inference/pipeline.py    SearchPipeline (the only class the app imports)
  alembic/                   migrations
  scripts/{import_dataset.py, prepare_dataset.py, train_siamese.py, train_ranker.py, evaluate.py, seed_demo.py}
  tests/{unit,integration}/
frontend/src/{pages,components,layouts,hooks,services,contexts,types}/
deployment/{docker-compose.yml, docker-compose.prod.yml, nginx/default.conf}
docs/{architecture.md, database.md, api.md, research.md, spec/master-prompt.md}
data/{raw,processed,training,evaluation}/   models/{siamese,ranking}/
```

## Architecture

```mermaid
flowchart LR
  UI[React SPA] -->|/api/v1| NG[nginx] --> API[FastAPI]
  API --> AUTH[auth + RBAC] --> SVC[services]
  SVC --> PG[(PostgreSQL)]
  SVC --> RD[(Redis: cache, rate limit)]
  SVC --> SP[SearchPipeline]
  SP --> PRE[preprocess] --> LEX[BM25 ∥ TF-IDF ∥ dense] --> FUS[fusion top-50]
  FUS --> SIA[Siamese cosine] --> FE[features] --> LTR[LambdaMART] --> TOP[top-10]
  W[worker: training/eval jobs] --> MR[(model_registry)] --> SP
```

Search sequence: `POST /search` → validate → cache lookup (key = normalized query + model version) → `SearchPipeline.search(q, k)` returns ranked question IDs + scores → `qa_repo.answers_for(ids)` → write `search_queries` + `search_results` → response.

## Database (summary; full DDL in Task 2 migration)

Tables exactly as the spec, Part 4, plus: `question_embeddings(question_id PK/FK, model_version, vector bytea)`, `refresh_tokens` (not needed if cookie JWT is short-lived; skip — YAGNI), `reports(id, user_id, question_id?, answer_id?, reason, status)` for moderation.
Key constraints: `users.username`/`email` unique; `votes` unique `(user_id, question_id)` and `(user_id, answer_id)`, CHECK exactly one target, `vote_type IN (-1, 1)`; `answers.is_accepted` with a partial unique index `(question_id) WHERE is_accepted`; `question_tags` PK `(question_id, tag_id)`; FKs cascade on question delete (answers, comments, votes, tags, embeddings); `search_results` cascade from `search_queries`; indexes on `questions(category_id)`, `questions(created_at)`, `answers(question_id)`, `search_queries(created_at)`, GIN `to_tsvector('simple', title||' '||body)`.

---

### Task 1: Scaffold, config, health

**Files:** Create `backend/app/main.py`, `core/config.py`, `core/errors.py`, `database/session.py`, `api/v1/health.py`, `pyproject.toml`/`requirements.txt`, `.env.example`, `.gitignore`. Test: `tests/integration/test_health.py`
**Interfaces:** Produces `create_app(settings: Settings) -> FastAPI`, `get_db() -> Iterator[Session]`, `AppError(code: str, message: str, status: int, details: dict|None)`.

- [ ] Test `test_health_ok`: `GET /api/v1/health` → 200, `{"status":"ok","db":"ok","redis":"ok","model_version": str|None}`.
- [ ] Test `test_unknown_route_error_shape`: 404 body has `error.code == "not_found"`.
- [ ] Implement; tests use a throwaway Postgres cluster from fixture `pg_url` (initdb in tmp, port from free socket) and a `redis-server --port 0`-style fixture.
- [ ] Run `pytest tests/integration/test_health.py -v` → PASS. Commit.

### Task 2: Models + Alembic migration

**Files:** `app/models/*.py`, `alembic/versions/0001_initial.py`. Test: `tests/integration/test_schema.py`
**Produces:** ORM classes `User, Question, Answer, Category, Tag, QuestionTag, Vote, Comment, SearchQuery, SearchResult, RelevanceJudgment, ModelRegistry, Notification, QuestionEmbedding, Report`; enums `Role{guest,user,moderator,admin}`, `QuestionStatus{open,closed,deleted}`, `ModelStatus{candidate,active,retired}`.

- [ ] Tests: `alembic upgrade head` then `downgrade base` succeed; `test_second_accepted_answer_rejected` (IntegrityError); `test_double_vote_rejected`; `test_delete_question_cascades` (answers, votes and embeddings gone).
- [ ] Implement models and a hand-reviewed migration (`alembic revision --autogenerate` then edit in the partial and GIN indexes).
- [ ] Run and commit.

### Task 3: Preprocessing

**Files:** `ai_engine/preprocessing/{normalize.py,lang.py,config.py}` (port from `qa_search/text.py`). Test: `tests/unit/test_preprocessing.py`
**Produces:** `normalize(text: str) -> str`, `detect_language(text) -> Literal["ar","en","mixed"]` (ratio of Arabic-script letters: >0.7 ar, <0.3 en), `lexical_tokens(text) -> list[str]` (stopwords removed + light stem), `semantic_text(text) -> str` (normalize only), `extract_keywords(text, k=5) -> list[str]`.

- [ ] Tests: `normalize("أَإِآ ـــ مُستشفى") == "ااا مستشفي"`; `detect_language("How to fix CORS")=="en"`; `test_mixed_query_keeps_latin_terms`: `"firewall" in lexical_tokens("كيف اضبط Firewall على Ubuntu")`; `semantic_text` keeps "كيف" (no stopword removal).
- [ ] Implement, run, commit.

### Task 4: Lexical retrieval + fusion

**Files:** `retrieval/{bm25.py,tfidf.py,fusion.py}`. Test: `tests/unit/test_retrieval.py`
**Produces:** `BM25Index.build(docs: list[str])`, `.search(q, k) -> list[Hit]`; `TfidfIndex` same (word ⊕ char_wb 2–4, cosine); `Hit(doc_idx:int, score:float, rank:int, source:str)`; `fuse(lists: list[list[Hit]], limit=50, method="rrf"|"minmax", rrf_k=60) -> list[Candidate]` where `Candidate(doc_idx, scores: dict[source,float], ranks: dict[source,int], fused: float)`.

- [ ] Tests: exact-title query ranks its doc #1 in both indices; `fuse` dedupes (doc in both lists appears once, keeps both scores); `limit` respected; RRF value for ranks (1,1) == 2/61.
- [ ] Implement, run, commit.

### Task 5: Dataset pipeline

**Files:** `scripts/import_dataset.py`, `scripts/prepare_dataset.py`, `semantic/pairs.py`, `data/raw/demo_topics.json` (from current `data/topics.json`). Test: `tests/unit/test_pairs.py`
**Produces:** canonical JSONL row `{question_id, question_title, question_body, answer_text, category, language, tags, duplicate_group}`; `make_splits(rows, by="duplicate_group", ratios=(.7,.15,.15), seed=0)`; `positive_pairs(rows)`, `hard_negatives(rows, bm25: BM25Index, n=3)` (high BM25, different group); dataset version = sha256 of the processed file, written to `data/processed/manifest.json`.

- [ ] Tests: no `duplicate_group` appears in two splits (no leakage); hard negatives never share the anchor's group; importer rejects rows missing `question_title` with a line-numbered error.
- [ ] Implement, run, commit.

### Task 6: Siamese network (two backends) + dense candidate source

**Files:** `semantic/{siamese_network.py,embeddings.py,similarity.py}`, `retrieval/dense.py`, `scripts/train_siamese.py`. Test: `tests/unit/test_siamese.py`
**Produces:** `SiameseEncoder` protocol `encode(texts: list[str]) -> np.ndarray (L2-normalized)`; `HashingSiamese(dim=128)` (port from prototype, shared EmbeddingBag+MLP, in-batch contrastive and triplet on hard negatives, checkpoint per epoch, best by val MRR); `SbertSiamese(model_name)` (sentence-transformers, `MultipleNegativesRankingLoss` + hard negatives, falls back with a clear error if the model can't be downloaded); `EmbeddingCache(path)` keyed by `(question_id, model_version)`; `DenseIndex.search(q, k)`.

- [ ] Tests: identical texts → cosine ≥ 0.999; after 30 epochs on demo train split, val pairs score higher than val negatives on average; cache hit skips encode (mock counter).
- [ ] `train_siamese.py --backend hashing|sbert --model <name>` writes `models/siamese/<version>/` + metrics JSON. Candidates to compare when HF is reachable: `paraphrase-multilingual-mpnet-base-v2`, `intfloat/multilingual-e5-base`, `paraphrase-multilingual-MiniLM-L12-v2`.
- [ ] Run, commit.

### Task 7: Features, LambdaMART, SearchPipeline

**Files:** `ranking/{feature_engineering.py,lambdamart.py}`, `inference/pipeline.py`, `scripts/train_ranker.py`. Test: `tests/unit/test_ranking.py`
**Produces:** `FEATURES: list[str]` (bm25, tfidf_word, tfidf_char, dense, rrf, per-source ranks, siamese, word_overlap, char3_jaccard, title_sim, body_sim, keyword_match, q_len, len_ratio, lang_match, category_match, tag_overlap, answer_count, has_accepted, votes, historical_ctr); `build_features(query, candidates, ctx) -> np.ndarray`; `LambdaMART.fit(X, y, groups, params)`, `.predict(X)`, `.save/.load`; `SearchPipeline.load(model_dir)`, `.index(questions: list[IndexedQuestion])`, `.search(query, top_k=10, candidate_limit=50) -> SearchOutput(candidates:int, results:list[RankedHit])`, where `RankedHit(question_id, rank, retrieval_scores, semantic_score, ranking_score)`.

- [ ] Tests: feature matrix shape `(n_candidates, len(FEATURES))` and same values from training and inference paths for one pair; trained ranker NDCG@10 on demo val > hybrid-only NDCG@10 on the same split; `test_pipeline_tiny_corpus` (0, 1 and 3 docs: no exception, `len(results) <= docs`).
- [ ] `train_ranker.py` uses grades 0–3 (3 = same duplicate group, 2 = shares ≥2 tags, 1 = same category, 0 = else; human `relevance_judgments` override), with a 5×3 grid on num_leaves × learning_rate chosen by val NDCG@10. Saves to `models/ranking/<version>/` and registers a `candidate` in `model_registry`.
- [ ] Run, commit.

### Task 8: Evaluation & experiments A–F

**Files:** `evaluation/{metrics.py,experiments.py}`, `scripts/evaluate.py`, `docs/research.md` (generated tables). Test: `tests/unit/test_metrics.py`
**Produces:** `precision_at, recall_at, hit_rate_at, ndcg_at, mrr, map_at` (graded); `run_experiments(split="test") -> DataFrame` for A BM25, B TF-IDF, C A+B, D Siamese-only (full-corpus dense), E C+Siamese rerank, F full; latency mean/p95, throughput, RSS, embedding time; ablation (drop each feature group); breakdown by query language ar/en/mixed; error analysis = 20 worst queries with top-3 written to `data/evaluation/errors.md`.

- [ ] Metric tests with hand-computed values: `ndcg_at([3,2,0],[3,2,0],3)==1.0`, `mrr([[0,0,1]])==1/3`, `map_at` on a known example.
- [ ] Run `python scripts/evaluate.py --out docs/research.md` and commit the generated file (numbers only from this run).

### Task 9: Auth, Q&A, votes, comments, search API

**Files:** `core/security.py`, `services/*`, `repositories/*`, `api/v1/*`, `middleware/rate_limit.py`. Tests: `tests/integration/test_auth.py`, `test_qa.py`, `test_search_api.py`
**Produces:** endpoints exactly as spec Part 7; `require_role(*roles)` dependency; pagination `?page=&page_size=` (max 100) → `{items, total, page, page_size}`; search response as in the spec plus `top_answer`, `category`, `tags`, `url`, `retrieval_scores`.

- [ ] Tests: register → login sets cookie → `/users/me`; logout clears it; wrong password 401 with `error.code=="invalid_credentials"`; user can't edit another user's question (403), moderator can; only the question author accepts an answer, and accepting a second one swaps the flag; vote toggling updates `votes_count` and reputation (+10 question, +10 answer, +15 accepted, −2 downvote); rate limit 30 searches/min → 429; `test_new_question_is_searchable`; `test_search_rejects_bad_queries`; `test_result_without_accepted_answer`; search writes one `search_queries` row and N `search_results` rows; XSS: question body `<script>` is stored but returned sanitized (bleach allowlist for markdown-rendered HTML).
- [ ] Password reset: `POST /auth/password-reset/request` (always 202; emails a single-use, 30-min token hash stored in `password_reset_tokens`) and `/confirm`. Email verification only if `SMTP_HOST` is set; otherwise tokens are logged in dev. Notifications are written on answer, accept and comment; `GET /notifications`, `POST /notifications/{id}/read`. Tests: token reuse → 400; expired → 400.
- [ ] Implement, run all integration tests, commit.

### Task 10: Admin & model management

**Files:** `api/v1/admin.py`, `services/admin_service.py`, worker `scripts/worker.py` (RQ on Redis). Test: `tests/integration/test_admin.py`
**Produces:** `GET /admin/dashboard` (counts, search volume per day, success rate = searches with a click or a 👍 ÷ total), `GET /admin/analytics`, `GET /admin/models`, `POST /admin/models/{id}/evaluate` (enqueue), `POST /admin/models/{id}/activate` (admin only, requires an eval record; hot-swaps the pipeline), `POST /admin/datasets` (upload → import job), user/category/tag/report CRUD, `GET /admin/search-logs`, `POST /search/{query_id}/feedback {question_id, helpful: bool}` → `relevance_judgments`.

- [ ] Tests: non-admin → 403; activation without evaluation → 409; activation switches `model_version` in `/health`; feedback creates a judgment with grade 3 (helpful) or 0.
- [ ] Implement, run, commit.

### Task 11: Frontend

**Files:** `frontend/` (Vite React TS, Tailwind, RTL-aware with `dir` from language toggle). Tests: Vitest component tests + `frontend/e2e/*.spec.ts` (Playwright against compose or local dev).
**Produces pages:** Home, Search (main), Question details, Ask (with a debounced duplicate check through `/search?top_k=5` before submit), Profile, Login/Register, Admin (Recharts: search volume, NDCG by model version, latency, stage recall). Use superpowers:brainstorming + frontend-design for visual direction (Dribbble references per user preference) before building.

- [ ] E2E: register → ask question → it appears in search → answer from second user → vote → accept → admin dashboard counts change; Arabic query renders RTL with the answer visually separated from the question.
- [ ] Commit.

### Task 12: Deployment & docs

**Files:** `backend/Dockerfile`, `frontend/Dockerfile`, `deployment/docker-compose.yml` (+ `.prod.yml`), `deployment/nginx/default.conf`, `.github/workflows/ci.yml` (lint, pytest with service containers, vitest, `pip-audit`, `npm audit`), `scripts/backup.sh` (pg_dump daily, 7-day retention), `README.md`, `docs/{architecture,database,api}.md`.

- [ ] `docker compose config` validates here. Full `docker compose up` + healthchecks verified on a host with a Docker daemon (not possible in this sandbox — recorded in README "Limitations").
- [ ] README: install, `.env`, migrate, seed, train, evaluate, run, troubleshooting, config reference, the model download step for `sbert`, and how to allow huggingface.co.
- [ ] Commit.
