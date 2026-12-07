# API (`/api/v1`)

Interactive OpenAPI docs: `/api/docs`. Errors always look like
`{"error": {"code": "validation_error", "message": "...", "details": {...}}}`.
Writes made with the session cookie must send `X-CSRF-Token` (value of the `csrf_token` cookie).
API clients can use `Authorization: Bearer <access_token>` instead (no CSRF needed).
Lists use `?page=&page_size=` (max 100) and return `{items, total, page, page_size}`.

## Search

`POST /search` — rate limited (30/min per user or IP)

```json
{ "query": "How can I detect vulnerabilities in a network?", "language": "auto", "top_k": 10, "category_id": null }
```

```json
{
  "query_id": 812, "query": "...", "language": "en", "model_version": "20261207-102244",
  "total_candidates": 50, "latency_ms": 9.4, "cached": false,
  "results": [{
    "rank": 1, "question_id": 4, "title": "How to detect intrusions and attacks on my network?",
    "url": "/questions/4", "category": "أمن الشبكات", "tags": ["ids", "snort", "suricata"],
    "retrieval_scores": {"bm25": 3.12, "tfidf": 0.41, "dense": 0.77},
    "semantic_score": 0.77, "ranking_score": 4.21,
    "accepted_answer": {"answer_id": 4, "text": "...", "is_accepted": true, "votes_count": 0, "author": "demo_expert"},
    "top_answer": null, "votes_count": 0, "answers_count": 1, "language": "en", "body": ""
  }]
}
```

`semantic_score` is cosine similarity (−1…1); `ranking_score` is a relative LambdaMART score. **Neither is a probability or a guarantee of correctness.**
`POST /search/{query_id}/feedback` `{question_id, helpful}` → stores a relevance judgment (grade 3 or 0).

## Auth & users

| Method | Path | Notes |
|---|---|---|
| POST | /auth/register | `{username, email, password}` (≥ 8 chars, letters + digits) → 201 |
| POST | /auth/login | `{username, password}` → sets cookies, returns `{user, csrf_token, access_token}` |
| POST | /auth/logout | revokes the token |
| POST | /auth/password-reset/request | `{email}` → always 202 |
| POST | /auth/password-reset/confirm | `{token, new_password}` |
| GET/PUT | /users/me | profile; PUT `{biography, profile_image}` |
| GET | /users/{id} | public profile, stats, recent questions and answers |
| GET | /notifications · POST /notifications/{id}/read | |

## Questions, answers, community

| Method | Path | Who |
|---|---|---|
| GET | /questions?sort=recent\|votes\|views\|unanswered&tag=&category_id=&user_id=&q= | anyone |
| POST | /questions `{title, body, tags[], category_id, language}` | user |
| GET | /questions/{id} (counts a view) | anyone |
| PUT / DELETE | /questions/{id} | author, moderator, admin |
| GET | /questions/{id}/answers | anyone |
| POST | /answers `{question_id, answer_text}` | user |
| PUT / DELETE | /answers/{id} | author, moderator, admin |
| POST | /answers/{id}/accept | question author |
| POST | /votes `{question_id \| answer_id, vote_type: 1 \| -1}` (same vote again = undo) | user, not on own posts |
| POST | /comments `{question_id \| answer_id, content}` · POST /reports | user |
| GET | /categories · /tags | anyone |

## Admin (moderator = read + moderation, admin = everything)

`GET /admin/dashboard` · `GET /admin/analytics` · `GET /admin/search-logs` · `GET /admin/research` ·
`GET /admin/models` · `POST /admin/models/train` · `POST /admin/models/{id}/evaluate` · `POST /admin/models/{id}/activate` ·
`POST /admin/datasets` (multipart, .csv/.json/.jsonl ≤ 20 MB) · `GET/PUT /admin/users[/{id}]` · `GET/PUT /admin/reports[/{id}]` ·
`POST /admin/categories` · `DELETE /admin/categories/{id}` · `DELETE /admin/tags/{id}` · `GET /admin/audit-log` · `GET /health`.
