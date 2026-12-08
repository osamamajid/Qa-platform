# Architecture

## Components

```mermaid
flowchart LR
  subgraph Browser
    SPA[React SPA<br/>pages · hooks · services/api.ts]
  end
  SPA -->|HTTPS /api/v1, cookie + X-CSRF-Token| NG[nginx<br/>static files, rate limit, CSP]
  NG --> API
  subgraph Backend [FastAPI process ×N workers]
    API[api/v1 routers] --> DEPS[deps: auth, roles, CSRF, rate limit]
    API --> QA[services/qa_service]
    API --> SS[services/search_service]
    SS --> PIPE[ai_engine.inference.SearchPipeline]
    PIPE --> PRE[preprocessing: lexical + light] & RET[retrieval: sparse BM25, TF-IDF, FAISS, RRF] & SEM[semantic: Siamese ONNX INT8] & RANK[ranking: features + LambdaMART]
  end
  QA --> PG[(PostgreSQL)]
  SS --> PG
  SS --> RD[(Redis<br/>cache · rate limits · revoked tokens · index version)]
  SS --> FS[(models/bundles/&lt;version&gt;<br/>encoder.int8.onnx · tokenizer.json · lambdamart.txt · meta.json)]
```

`ai_engine` has no web or database imports. The app talks to it only through `SearchPipeline`
(`train`, `load`, `index`, `features`, `search`, `save`). Scripts, tests and the API all use the same code path,
so training and inference compute features identically.

## Why this design (versus RRF-only)

A two-path design that ends in weighted RRF (lexical ∥ semantic → fixed weights → top-5) is simpler, but it cannot use
answer quality, votes or user feedback, needs hand-tuned weights, and drops TF-IDF and learning-to-rank. This platform
keeps the fast parts of that design (ONNX INT8 encoder, FAISS, precomputed sparse BM25, light normalization for the
encoder, LRU query cache) and adds LambdaMART over 50 fused candidates. On NSURL-2019, LambdaMART added +0.03 NDCG@10
over Siamese-only reranking (E 0.820 → F 0.850), and the full path still answers in ~8 ms.

## Search sequence

```mermaid
sequenceDiagram
  participant U as Browser
  participant A as FastAPI /search
  participant S as SearchService
  participant R as Redis
  participant P as SearchPipeline
  participant D as PostgreSQL
  U->>A: POST /api/v1/search {query, top_k}
  A->>A: validate (2–1000 chars, has text), rate limit
  A->>S: search(query)
  S->>R: active model / index version changed?
  alt another worker changed data or model
    S->>D: reload questions (+ cached embeddings)
  end
  S->>R: GET search:<model|index|query|k>
  alt cache miss
    S->>P: search(query)
    P->>P: BM25 ∥ TF-IDF ∥ dense → RRF top-50
    P->>P: Siamese cosine, 25 features, LambdaMART predict
    P-->>S: ranked ids + scores
    S->>R: SETEX result
  end
  S->>D: INSERT search_queries, search_results
  A->>D: load questions, accepted/top answers
  A-->>U: results with rank, scores, answers, links
```

## Write path and freshness

Creating, editing or deleting a question/answer commits, then schedules `notify_changed()`. This increments
`qa:index_version` in Redis and reindexes. Every worker compares its local version before each search
and reindexes lazily. Embeddings are cached per model version in `question_embeddings`, so only new or changed
questions are encoded. Model activation writes `qa:active_model`; other workers reload on their next search.

## Model lifecycle

```mermaid
stateDiagram-v2
  [*] --> candidate: scripts/train.py or Admin → Train
  candidate --> candidate: Admin → Evaluate (metrics stored)
  candidate --> active: Admin → Activate (requires metrics; validated load first)
  active --> retired: another model activated
```

The live search never switches models without an explicit admin action. The only exception is a fresh install
with no active model, where the newest bundle is activated once and audit-logged.

## Ranking features (25)

Retrieval: `bm25`, `bm25_rank`, `tfidf`, `tfidf_rank`, `dense`, `dense_rank`, `rrf`, `in_both_lexical` ·
Semantic: `siamese`, `siamese_rank` · Text: `title_word_cos`, `title_char_cos`, `answer_sim`, `word_jaccard`,
`char3_jaccard`, `keyword_match`, `q_len`, `len_ratio` · Context: `lang_match`, `category_match` (pseudo-relevance
from the top-5 BM25 hits), `tag_overlap` · Quality: `answer_count`, `has_accepted`, `votes` · History: `historical_ctr`
(mean past feedback grade).

LambdaMART uses **monotone constraints**: more similarity never lowers the score, and a worse retrieval rank never
raises it. Without them, an exact existing question ranked 48th, because trees extrapolate badly to values never
seen in training.

## Security

bcrypt (cost 12) · JWT (HS256) in an httpOnly SameSite=Lax cookie, plus a double-submit CSRF token for writes ·
logout revokes the token id in Redis · role checks per route (least privilege) · Pydantic validation on every input ·
SQLAlchemy parameterized queries only · user text rendered as React text nodes (no HTML injection), CSP in nginx ·
per-user/IP rate limits in Redis + nginx · audit log for logins, moderation and model actions · secrets only from env.
The question domain allows defensive security knowledge (detection, hardening, monitoring, incident response).
