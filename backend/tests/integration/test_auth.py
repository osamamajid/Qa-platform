from fastapi.testclient import TestClient

from tests.integration.helpers import Api


def test_register_login_me_logout(client):
    api = Api(client)
    r = api.register("alice_" + __import__("uuid").uuid4().hex[:5])
    assert r.status_code == 200 and "access_token" in client.cookies
    me = api.get("/api/v1/users/me")
    assert me.status_code == 200 and me.json()["role"] == "user" and "password_hash" not in me.json()
    assert api.post("/api/v1/auth/logout").status_code == 200
    assert client.get("/api/v1/users/me").status_code == 401


def test_logged_out_token_is_revoked(app, client):
    api = Api(client)
    api.register()
    token = client.cookies.get("access_token")
    api.post("/api/v1/auth/logout")
    r = client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401


def test_wrong_password(client):
    api = Api(client)
    r = api.register()
    name = r.json()["user"]["username"]
    api.post("/api/v1/auth/logout")
    r = api.login(name, "nope-wrong-1")
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_credentials"


def test_duplicate_username_conflict(client):
    api = Api(client)
    name = api.register().json()["user"]["username"]
    r = client.post("/api/v1/auth/register", json={"username": name, "password": "Str0ngPass!",
                                                    "email": "other_" + name + "@example.com"})
    assert r.status_code == 409


def test_weak_password_rejected(client):
    r = client.post("/api/v1/auth/register", json={"username": "weakpw", "password": "123", "email": "w@example.com"})
    assert r.status_code == 422


def test_csrf_required_for_cookie_writes(client):
    api = Api(client)
    api.register()
    r = client.post("/api/v1/questions", json={"title": "عنوان سؤال كافي الطول", "body": "تفاصيل السؤال هنا"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed"


def test_password_reset_flow(app, client):
    api = Api(client)
    name = api.register().json()["user"]["username"]
    api.post("/api/v1/auth/logout")
    r = client.post("/api/v1/auth/password-reset/request", json={"email": f"{name}@example.com"})
    assert r.status_code == 202
    token = app.state.last_reset_token  # dev mode: no SMTP configured → token kept for the test/dev log
    assert client.post("/api/v1/auth/password-reset/confirm", json={"token": token, "new_password": "N3wPassword!"}).status_code == 200
    assert client.post("/api/v1/auth/password-reset/confirm", json={"token": token, "new_password": "Other1Pass!"}).status_code == 400
    assert api.login(name, "N3wPassword!").status_code == 200
    r = client.post("/api/v1/auth/password-reset/request", json={"email": "nobody@example.com"})
    assert r.status_code == 202  # no account enumeration
