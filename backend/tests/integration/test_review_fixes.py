"""Regression tests for the final-review findings (C1, I1–I12)."""
import io
import json

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from tests.integration.helpers import Api, make_admin, set_role


@pytest.fixture(scope="module")
def seeded(app):
    from scripts.seed_demo import seed
    import redis
    from tests.conftest import REDIS_URL
    redis.Redis.from_url(REDIS_URL).flushdb()
    with TestClient(app):
        with app.state.SessionLocal() as s:
            seed(s)
            s.commit()
        app.state.search.reindex()
    return app


def _svc(app):
    from app.services.search_service import SearchService
    st = app.state
    return SearchService(st.SessionLocal, st.redis, st.settings)


# C1 -------------------------------------------------------------------------------------------
def test_concurrent_registry_sync_does_not_fail(seeded):
    """Two workers start together and both register the same new bundle."""
    import shutil, threading, time
    from pathlib import Path
    st = seeded.state
    src = next(Path(st.settings.model_dir).glob("*/meta.json")).parent
    dst = Path(st.settings.model_dir) / "race-bundle"
    if not dst.exists():
        shutil.copytree(src, dst)
        meta = json.loads((dst / "meta.json").read_text()); meta["version"] = "race-bundle"
        (dst / "meta.json").write_text(json.dumps(meta))
    errors = []
    a = st.SessionLocal()
    _svc(seeded).sync_registry(a)                      # worker A inserted, not yet committed

    def worker_b():
        with st.SessionLocal() as b:
            try:
                _svc(seeded).sync_registry(b)          # blocks on A's row, then must not fail
                b.commit()
            except Exception as e:
                errors.append(e)
    t = threading.Thread(target=worker_b); t.start()
    time.sleep(0.5); a.commit(); a.close(); t.join(10)
    assert not errors, errors


def test_worker_without_pipeline_loads_lazily(seeded):
    svc = _svc(seeded)                   # never called load_active (e.g. lost the startup race)
    with seeded.state.SessionLocal() as s:
        res = svc.search(s, "كيف احمي السيرفر من DDoS", 3, None)
    assert res["hits"]


def test_health_degraded_without_model(seeded):
    seeded.state.search, saved = _svc(seeded), seeded.state.search
    try:
        body = TestClient(seeded).get("/api/v1/health").json()
        assert body["status"] == "degraded" and body["model_version"] is None
    finally:
        seeded.state.search = saved


# I1 -------------------------------------------------------------------------------------------
def test_write_bumps_shared_version_before_response(seeded):
    from fastapi import BackgroundTasks
    from app.api.v1.questions import _reindex
    st = seeded.state
    before = int(st.redis.get("qa:index_version") or 0)

    class Req:  # minimal request stand-in
        app = seeded

    bg = BackgroundTasks()  # tasks are NOT run here
    with st.SessionLocal() as s:
        _reindex(Req, bg, s)
    assert int(st.redis.get("qa:index_version")) == before + 1


# I2 -------------------------------------------------------------------------------------------
def test_edited_title_gets_fresh_embedding(seeded):
    api = Api(TestClient(seeded)); api.register()
    qid = api.post("/api/v1/questions", {"title": "سؤال مؤقت عن طابعة قديمة في المكتب", "body": ""}).json()["id"]
    api.put(f"/api/v1/questions/{qid}", {"title": "كيف ارفع ملف ضخم الى خدمة Backblaze B2 بسرعة"})
    p = seeded.state.search.pipeline
    import numpy as np
    from ai_engine.preprocessing import semantic_text
    fresh = p.encoder.encode([semantic_text("كيف ارفع ملف ضخم الى خدمة Backblaze B2 بسرعة")])[0]
    assert np.allclose(p.dense.E[p.pos[qid]], fresh, atol=1e-5)


# I3 -------------------------------------------------------------------------------------------
def test_dataset_import_is_searchable(seeded):
    admin = Api(TestClient(seeded))
    name = admin.register().json()["user"]["username"]
    make_admin(seeded, name)
    rows = [{"question_title": "كيف اضبط خادم Mattermost خلف nginx", "answer_text": "استخدم proxy_pass مع websocket", "duplicate_group": "mm1"},
            {"question_title": "Mattermost behind nginx reverse proxy setup", "answer_text": "enable websocket upgrade", "duplicate_group": "mm1"}]
    data = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode()
    r = admin.c.post("/api/v1/admin/datasets", files={"file": ("x.jsonl", io.BytesIO(data), "application/json")},
                     headers={"X-CSRF-Token": admin.csrf})
    assert r.status_code == 201 and r.json()["imported_questions"] == 2
    b = admin.post("/api/v1/search", {"query": "Mattermost nginx"}).json()
    assert "Mattermost" in b["results"][0]["title"]


# I4 -------------------------------------------------------------------------------------------
def test_storing_existing_embedding_is_idempotent(seeded):
    import numpy as np
    svc = seeded.state.search
    qid = svc.pipeline.qs[0].id
    with seeded.state.SessionLocal() as s:
        svc._store_embeddings(s, {qid: np.zeros(4, np.float32)})  # row already exists
        s.commit()


# I5 -------------------------------------------------------------------------------------------
def test_model_swap_never_exposes_empty_pipeline(seeded, monkeypatch):
    svc = _svc(seeded)
    seen = []
    orig = type(svc).__dict__["_swap"]

    def spy(self, p, version):
        seen.append(p.size)
        return orig(self, p, version)
    monkeypatch.setattr(type(svc), "_swap", spy)
    svc.load_active()
    assert seen and all(n > 0 for n in seen)


# I6 -------------------------------------------------------------------------------------------
def test_feedback_requires_login_and_a_returned_result(seeded):
    guest = TestClient(seeded)
    b = guest.post("/api/v1/search", json={"query": "كيف احمي السيرفر من DDoS", "top_k": 3}).json()
    assert guest.post(f"/api/v1/search/{b['query_id']}/feedback",
                      json={"question_id": b["results"][0]["question_id"], "helpful": True}).status_code == 401
    api = Api(TestClient(seeded)); api.register()
    b = api.post("/api/v1/search", {"query": "كيف احمي السيرفر من DDoS", "top_k": 3}).json()
    shown = {x["question_id"] for x in b["results"]}
    other = next(i for i in range(1, 200) if i not in shown)
    assert api.post(f"/api/v1/search/{b['query_id']}/feedback", {"question_id": other, "helpful": True}).status_code == 400


def test_ctr_needs_several_users():
    from app.services.search_service import shrunk_ctr
    assert shrunk_ctr(grade_sum=3, n=1) < 0.2          # one helpful vote barely moves it
    assert shrunk_ctr(grade_sum=60, n=20) > 0.7


# I7 / I8 --------------------------------------------------------------------------------------
def test_reset_token_not_logged_in_production(seeded, caplog):
    from app.api.v1 import auth
    st = seeded.state
    old_env = st.settings.environment
    st.settings.environment = "production"
    try:
        api = Api(TestClient(seeded)); name = api.register().json()["user"]["username"]
        st.last_reset_token = None
        api.c.post("/api/v1/auth/password-reset/request", json={"email": f"{name}@example.com"})
        assert st.last_reset_token is None and "token" not in caplog.text.lower()
    finally:
        st.settings.environment = old_env


def test_reset_sends_email_when_smtp_configured(seeded, monkeypatch):
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=10): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def starttls(self): pass
        def login(self, u, p): pass
        def send_message(self, msg): sent.append(msg)
    monkeypatch.setattr("smtplib.SMTP", FakeSMTP)
    st = seeded.state
    st.settings.smtp_host = "smtp.example.com"
    try:
        api = Api(TestClient(seeded)); name = api.register().json()["user"]["username"]
        api.c.post("/api/v1/auth/password-reset/request", json={"email": f"{name}@example.com"})
        assert sent and "reset-password?token=" in sent[0].get_content()
    finally:
        st.settings.smtp_host = None


def test_password_reset_revokes_existing_sessions(seeded):
    st = seeded.state
    api = Api(TestClient(seeded)); name = api.register().json()["user"]["username"]
    old = api.c.cookies.get("access_token")
    TestClient(seeded).post("/api/v1/auth/password-reset/request", json={"email": f"{name}@example.com"})
    TestClient(seeded).post("/api/v1/auth/password-reset/confirm", json={"token": st.last_reset_token, "new_password": "Brand9NewPw"})
    assert TestClient(seeded).get("/api/v1/users/me", headers={"Authorization": f"Bearer {old}"}).status_code == 401


# I9 -------------------------------------------------------------------------------------------
def test_login_throttled_per_account(seeded):
    api = Api(TestClient(seeded)); name = api.register().json()["user"]["username"]
    codes = [TestClient(seeded, headers={"X-Forwarded-For": f"10.0.0.{i}"}).post(
        "/api/v1/auth/login", json={"username": name, "password": "wrong-pass-1"}).status_code for i in range(7)]
    assert codes[:5] == [401] * 5 and codes[-1] == 429


# I10 ------------------------------------------------------------------------------------------
def test_activation_requires_real_heldout_metrics(seeded):
    from app.models import ModelRegistry
    admin = Api(TestClient(seeded)); name = admin.register().json()["user"]["username"]
    make_admin(seeded, name)
    path = admin.get("/api/v1/admin/models").json()[0]["model_path"]
    with seeded.state.SessionLocal() as s:
        m = ModelRegistry(model_name="x", model_version="no-metrics", model_type="b", model_path=path,
                          evaluation_metrics={"evaluation": {"NDCG@10": None, "MRR": None}, "cv_summary": {"NDCG@10": 0.9}})
        s.add(m); s.commit(); mid = m.id
    assert admin.post(f"/api/v1/admin/models/{mid}/activate").status_code == 409


def test_trained_bundle_has_its_own_heldout_metrics(tmp_path):
    from pathlib import Path
    from scripts.train import train_bundle
    r = train_bundle(str(Path(__file__).resolve().parents[3] / "data/raw/demo_topics.json"), str(tmp_path), log=lambda *_: None)
    h = r["metrics"]["holdout"]
    assert h["queries"] > 0 and 0 <= h["NDCG@10"] <= 1 and "cv_summary" not in r["metrics"]


# I11 ------------------------------------------------------------------------------------------
def test_vote_undo_cannot_farm_reputation(seeded):
    owner = Api(TestClient(seeded)); owner.register()
    voter = Api(TestClient(seeded)); voter.register()
    qid = owner.post("/api/v1/questions", {"title": "سؤال لاختبار السمعة والتصويت السلبي", "body": ""}).json()["id"]
    rep0 = owner.get("/api/v1/users/me").json()["reputation"]
    for _ in range(3):
        voter.post("/api/v1/votes", {"question_id": qid, "vote_type": -1})
        voter.post("/api/v1/votes", {"question_id": qid, "vote_type": -1})  # undo
    assert owner.get("/api/v1/users/me").json()["reputation"] == rep0


def test_deleting_upvoted_answer_reverses_reputation(seeded):
    asker = Api(TestClient(seeded)); asker.register()
    writer = Api(TestClient(seeded)); writer.register()
    qid = asker.post("/api/v1/questions", {"title": "سؤال لاختبار حذف الاجابة والسمعة", "body": ""}).json()["id"]
    rep0 = writer.get("/api/v1/users/me").json()["reputation"]
    aid = writer.post("/api/v1/answers", {"question_id": qid, "answer_text": "اجابة ستحذف لاحقا"}).json()["id"]
    asker.post("/api/v1/votes", {"answer_id": aid, "vote_type": 1})
    asker.post(f"/api/v1/answers/{aid}/accept")
    assert writer.get("/api/v1/users/me").json()["reputation"] == rep0 + 25
    writer.delete(f"/api/v1/answers/{aid}")
    assert writer.get("/api/v1/users/me").json()["reputation"] == rep0


# I12 ------------------------------------------------------------------------------------------
def test_only_staff_change_question_status(seeded):
    owner = Api(TestClient(seeded)); owner.register()
    qid = owner.post("/api/v1/questions", {"title": "سؤال سيغلقه المشرف لاحقا", "body": ""}).json()["id"]
    assert owner.put(f"/api/v1/questions/{qid}", {"status": "closed"}).status_code == 403
    mod = Api(TestClient(seeded)); n = mod.register().json()["user"]["username"]
    set_role(seeded, n, "moderator")
    assert mod.put(f"/api/v1/questions/{qid}", {"status": "closed"}).json()["status"] == "closed"
