import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from tests.integration.helpers import Api, make_admin


@pytest.fixture(scope="module")
def seeded(app):
    """Load the demo dataset into the DB and the search index (as scripts/seed_demo.py does)."""
    from scripts.seed_demo import seed
    with TestClient(app):
        with app.state.SessionLocal() as s:
            seed(s, reset=False)
            s.commit()
        app.state.search.reindex()
    return app


def test_search_returns_top10_with_answers(seeded, client):
    r = client.post("/api/v1/search", json={"query": "كيف استطيع اكتشاف الثغرات والاختراقات في الشبكة", "top_k": 10})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["total_candidates"] > 10 and len(b["results"]) == 10
    top = b["results"][0]
    assert top["rank"] == 1 and top["accepted_answer"]["text"] and top["url"].startswith("/questions/")
    assert {"semantic_score", "ranking_score", "retrieval_scores", "tags", "category"} <= set(top)
    scores = [x["ranking_score"] for x in b["results"]]
    assert scores == sorted(scores, reverse=True)
    assert b["results"][0]["title"] == "كيف استطيع اكتشاف الثغرات والاختراقات في الشبكة"  # exact question first
    assert "ids" in [t for x in b["results"][:3] for t in x["tags"]]  # its duplicates follow


def test_english_query_finds_arabic_topic(seeded, client):
    b = client.post("/api/v1/search", json={"query": "How to secure SSH against brute force?"}).json()
    assert any("fail2ban" in x["tags"] for x in b["results"][:3])


def test_search_is_logged(seeded, client):
    with seeded.state.SessionLocal() as s:
        from app.models import SearchQuery, SearchResult
        n0 = s.scalar(select(func.count()).select_from(SearchQuery))
    b = client.post("/api/v1/search", json={"query": "مشكلة DNS المواقع لا تفتح", "top_k": 5}).json()
    with seeded.state.SessionLocal() as s:
        assert s.scalar(select(func.count()).select_from(SearchQuery)) == n0 + 1
        assert s.scalar(select(func.count()).select_from(SearchResult).where(SearchResult.query_id == b["query_id"])) == 5


@pytest.mark.parametrize("q", ["", "   ", "😀😀", "x" * 1001])
def test_search_rejects_bad_queries(seeded, client, q):
    assert client.post("/api/v1/search", json={"query": q}).status_code == 422


def test_new_question_is_searchable(seeded):
    api = Api(TestClient(seeded))
    api.register()
    title = "كيف اربط طابعة Zebra ZT411 بالشبكة اللاسلكية"
    qid = api.post("/api/v1/questions", {"title": title, "body": "طابعة باركود جديدة", "tags": ["zebra"]}).json()["id"]
    b = api.post("/api/v1/search", {"query": "ربط طابعة zebra بالواي فاي"}).json()
    assert b["results"][0]["question_id"] == qid
    assert b["results"][0]["accepted_answer"] is None and b["results"][0]["top_answer"] is None


def test_feedback_creates_judgment(seeded):
    api = Api(TestClient(seeded))
    api.register()
    b = api.post("/api/v1/search", {"query": "كيف احمي السيرفر من DDoS"}).json()
    r = api.post(f"/api/v1/search/{b['query_id']}/feedback", {"question_id": b["results"][0]["question_id"], "helpful": True})
    assert r.status_code == 201 and r.json()["relevance_grade"] == 3


def test_rate_limit(seeded, client):
    codes = [client.post("/api/v1/search", json={"query": f"سؤال تجريبي رقم {i}"}).status_code for i in range(32)]
    assert 429 in codes


def test_admin_dashboard_and_model_activation(seeded):
    from app.models import ModelRegistry
    admin = Api(TestClient(seeded))
    name = admin.register().json()["user"]["username"]
    user = Api(TestClient(seeded)); user.register()
    assert user.get("/api/v1/admin/dashboard").status_code == 403
    make_admin(seeded, name)
    d = admin.get("/api/v1/admin/dashboard").json()
    assert d["totals"]["questions"] >= 128 and "search_volume" in d and d["active_model"]["version"]
    models = admin.get("/api/v1/admin/models").json()
    assert any(m["status"] == "active" for m in models)
    with seeded.state.SessionLocal() as s:
        cand = ModelRegistry(model_name="pipeline", model_version="cand-x", model_type="bundle",
                             model_path=models[0]["model_path"], evaluation_metrics=None)
        s.add(cand); s.commit(); cid = cand.id
    r = admin.post(f"/api/v1/admin/models/{cid}/activate")
    assert r.status_code == 409  # no evaluation yet
    assert admin.get("/api/v1/admin/analytics").status_code == 200
    assert admin.get("/api/v1/admin/search-logs").json()["total"] >= 1


def test_second_worker_sees_new_question(seeded):
    """Two SearchService instances = two uvicorn workers sharing PostgreSQL and Redis."""
    from app.models import Question
    from app.services.search_service import SearchService
    st = seeded.state
    other = SearchService(st.SessionLocal, st.redis, st.settings)
    other.load_active()
    with st.SessionLocal() as s:
        q = Question(title="كيف اضبط طابعة Kyocera على الشبكة الداخلية", body="", language="ar")
        s.add(q); s.commit(); qid = q.id
    st.search.notify_changed()          # worker A handled the write
    with st.SessionLocal() as s:
        res = other.search(s, "ضبط طابعة Kyocera", 5, None)   # worker B serves the next search
    assert res["hits"][0]["question_id"] == qid


def test_model_activation_reaches_other_workers(seeded):
    from sqlalchemy import select
    from app.models import ModelRegistry, ModelStatus
    from app.services.search_service import SearchService
    st = seeded.state
    other = SearchService(st.SessionLocal, st.redis, st.settings)
    other.load_active()
    with st.SessionLocal() as s:
        cur = s.scalar(select(ModelRegistry).where(ModelRegistry.status == ModelStatus.active))
        new = ModelRegistry(model_name="hybrid-ranker", model_version="v-activation-test", model_type="bundle",
                            model_path=cur.model_path, evaluation_metrics={"holdout": {"NDCG@10": 0.5, "queries": 20}})
        s.add(new); s.flush()
        st.search.activate(s, new, user_id=None)
        s.commit()
    with st.SessionLocal() as s:
        other.search(s, "كيف احمي السيرفر", 3, None)
    assert other.model_version == "v-activation-test"
