# Database (PostgreSQL 16)

Migrations: `alembic upgrade head` (initial schema `0001`). New migration: `alembic revision --autogenerate -m "..."`, review, commit.

```mermaid
erDiagram
  users ||--o{ questions : asks
  users ||--o{ answers : writes
  users ||--o{ votes : casts
  users ||--o{ comments : writes
  users ||--o{ notifications : receives
  categories ||--o{ questions : groups
  categories ||--o{ categories : parent
  questions ||--o{ answers : has
  questions ||--o{ question_tags : ""
  tags ||--o{ question_tags : ""
  questions ||--o{ votes : ""
  answers ||--o{ votes : ""
  questions ||--o{ comments : ""
  answers ||--o{ comments : ""
  search_queries ||--o{ search_results : returns
  search_queries ||--o{ relevance_judgments : "feedback on"
  questions ||--o{ question_embeddings : "cached vector per model"
  model_registry }o--|| question_embeddings : "model_version"
```

| Table | Key columns and constraints |
|---|---|
| users | `username` UNIQUE, `email` UNIQUE, `password_hash` (bcrypt), `role` enum user/moderator/admin, `reputation` ≥ 1, `is_active`, `email_verified` |
| questions | `user_id` → users SET NULL, `category_id` → categories SET NULL, `status` enum open/closed, `language` ar/en/mixed, `duplicate_group` (dataset label, never shown), counters; indexes on `created_at`, `category_id`, `user_id`, GIN `to_tsvector('simple', title‖body)` |
| answers | `question_id` → questions CASCADE; **partial unique index** `(question_id) WHERE is_accepted` = at most one accepted answer |
| votes | CHECK exactly one of `question_id` / `answer_id`; CHECK `vote_type IN (-1,1)`; UNIQUE `(user_id, question_id)`, `(user_id, answer_id)`; CASCADE from target |
| comments | CHECK exactly one target; CASCADE from target |
| categories / tags / question_tags | unique names; `question_tags` PK `(question_id, tag_id)`, CASCADE both sides |
| search_queries / search_results | every search and its ranked results with `retrieval_score`, `semantic_score`, `ranking_score`, `ranking_position`; results CASCADE from query |
| relevance_judgments | grade CHECK 0–3; UNIQUE `(query_id, candidate_question_id, user_id)` |
| model_registry | `model_version` UNIQUE, `status` candidate/active/retired, `evaluation_metrics` JSONB |
| question_embeddings | PK `(question_id, model_version)`, float32 bytes |
| notifications, reports, audit_logs, password_reset_tokens | reset tokens are stored as SHA-256 hashes, single use, 30-minute expiry |

Backups: `scripts/backup.sh` (run daily by the `backup` service in `docker-compose.prod.yml`).
Restore: `gunzip -c backups/qa-YYYYmmdd-HHMMSS.sql.gz | psql -h <host> -U qa qa`.
