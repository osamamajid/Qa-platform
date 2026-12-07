"""Integration regressions for deferred review items M1, M2, M5, M8, M9."""
import time

import pytest
import redis
import sqlalchemy as sa
from fastapi.testclient import TestClient

from tests.conftest import REDIS_URL
from tests.integration.helpers import Api, make_admin


@pytest.fixture(scope="module")
def seeded(app):
    from scripts.seed_demo import seed
    redis.Redis.from_url(REDIS_URL).flushdb()
    with TestClient(app):
        with app.state.SessionLocal() as s:
            seed(s)
            s.commit()
        app.state.search.reindex()
    return app


def _user(app):
    a = Api(TestClient(app)); a.register()
    return a


def _admin(app):
    a = Api(TestClient(app)); name = a.register().json()["user"]["username"]
    make_admin(app, name)
    return a


# M1 -------------------------------------------------------------------------------------------
def test_unknown_category_is_422(seeded):
    r = _user(seeded).post("/api/v1/questions", {"title": "سؤال بتصنيف غير موجود للاختبار", "category_id": 999999})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_report_needs_one_existing_target(seeded):
    u = _user(seeded)
    assert u.post("/api/v1/reports", {"reason": "spam spam"}).status_code == 422
    assert u.post("/api/v1/reports", {"question_id": 999999, "reason": "spam spam"}).status_code == 404


def test_integrity_error_maps_to_409(seeded):
    from app.core.errors import AppError  # noqa: F401  (handler registered in create_app)
    c = TestClient(seeded)
    from sqlalchemy.exc import IntegrityError

    @seeded.get("/api/v1/_boom_integrity")
    def boom():
        raise IntegrityError("x", {}, Exception("dup"))
    try:
        r = c.get("/api/v1/_boom_integrity")
        assert r.status_code == 409 and r.json()["error"]["code"] == "conflict"
    finally:
        seeded.router.routes = [rt for rt in seeded.router.routes if getattr(rt, "path", "") != "/api/v1/_boom_integrity"]


# M2 -------------------------------------------------------------------------------------------
def test_failed_job_is_visible(seeded):
    from app.services.jobs import run_job
    jid = run_job(seeded.state.redis, "evaluate", "m-x", lambda: 1 / 0, background=False)
    a = _admin(seeded)
    jobs = a.get("/api/v1/admin/jobs").json()
    j = next(x for x in jobs if x["id"] == jid)
    assert j["status"] == "failed" and "ZeroDivisionError" in j["error"]


def test_train_endpoint_returns_job_id(seeded):
    a = _admin(seeded)
    r = a.post("/api/v1/admin/models/train")
    assert r.status_code == 202 and r.json()["job_id"]
    for _ in range(60):
        j = next(x for x in a.get("/api/v1/admin/jobs").json() if x["id"] == r.json()["job_id"])
        if j["status"] != "running":
            break
        time.sleep(1)
    assert j["status"] == "done", j


# M5 -------------------------------------------------------------------------------------------
def test_logout_survives_redis_flush(seeded):
    u = _user(seeded)
    token = u.c.cookies.get("access_token")
    u.post("/api/v1/auth/logout")
    redis.Redis.from_url(REDIS_URL).flushdb()
    r = TestClient(seeded).get("/api/v1/users/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


def test_auth_works_when_redis_is_down(seeded, monkeypatch):
    u = _user(seeded)

    def down(*a, **k):
        raise redis.ConnectionError("down")
    monkeypatch.setattr(seeded.state.redis, "exists", down)
    monkeypatch.setattr(seeded.state.redis, "get", down)
    monkeypatch.setattr(seeded.state.redis, "incr", down)
    assert u.get("/api/v1/users/me").status_code == 200


# M8 -------------------------------------------------------------------------------------------
def test_lookup_searches_not_logged(seeded):
    from app.models import SearchQuery
    with seeded.state.SessionLocal() as s:
        n0 = s.scalar(sa.select(sa.func.count()).select_from(SearchQuery))
    c = TestClient(seeded)
    for _ in range(35):  # above the 30/min user-search limit
        r = c.post("/api/v1/search", json={"query": "كيف احمي السيرفر", "purpose": "related", "top_k": 5})
        assert r.status_code == 200
    with seeded.state.SessionLocal() as s:
        assert s.scalar(sa.select(sa.func.count()).select_from(SearchQuery)) == n0
    assert r.json()["query_id"] is None


# M9 -------------------------------------------------------------------------------------------
def test_category_filter_searches_whole_category(seeded):
    c = TestClient(seeded)
    cats = {x["name"]: x["id"] for x in c.get("/api/v1/categories").json()}
    b = c.post("/api/v1/search", json={"query": "كيف اعمل تسجيل دخول للمستخدمين", "category_id": cats["Flutter"], "top_k": 10}).json()
    assert len(b["results"]) > 0 and all(r["category"] == "Flutter" for r in b["results"])


def test_admin_user_update_is_typed_and_no_self_lockout(seeded):
    a = _admin(seeded)
    me = a.get("/api/v1/users/me").json()["id"]
    other = _user(seeded).get("/api/v1/users/me").json()["id"]
    assert a.put(f"/api/v1/admin/users/{other}", {"is_active": "maybe"}).status_code == 422
    assert a.put(f"/api/v1/admin/users/{me}", {"is_active": False}).status_code == 403


def test_usernames_case_insensitive(seeded):
    c = TestClient(seeded)
    r = c.post("/api/v1/auth/register", json={"username": "CaseUser1", "email": "case1@example.com", "password": "Str0ngPass!"})
    assert r.status_code == 201
    r = c.post("/api/v1/auth/register", json={"username": "caseuser1", "email": "case2@example.com", "password": "Str0ngPass!"})
    assert r.status_code == 409
    assert Api(TestClient(seeded)).login("CASEUSER1").status_code == 200
