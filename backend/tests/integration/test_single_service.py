"""One container serves the React build and the API on the same origin (Railway / any Docker host)."""
from fastapi.testclient import TestClient


def _app(tmp_path, settings):
    from app.core.config import Settings
    from app.main import create_app
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    s = Settings(_env_file=None, database_url=settings.database_url, redis_url="", jwt_secret="j" * 40,
                 cookie_secure=False, model_dir=settings.model_dir, frontend_dist=str(dist))
    return create_app(s)


def test_spa_routes_and_assets_served(tmp_path, settings):
    with TestClient(_app(tmp_path, settings)) as c:
        assert "id=root" in c.get("/").text
        assert "id=root" in c.get("/questions/5").text            # client-side route → index.html
        r = c.get("/assets/app.js")
        assert r.status_code == 200 and "immutable" in r.headers.get("cache-control", "")
        assert c.get("/api/v1/health").json()["db"] == "ok"        # API still wins for /api
        assert c.get("/api/v1/nope").json()["error"]["code"] == "not_found"


def test_long_running_server_generates_db_secret_when_unset(tmp_path, settings):
    from app.core.config import Settings
    from app.main import create_app
    s = Settings(_env_file=None, database_url=settings.database_url, redis_url="", jwt_secret="",
                 environment="production", cookie_secure=True, auto_migrate=True, model_dir=settings.model_dir)
    app = create_app(s)
    with TestClient(app, base_url="https://t"):
        assert len(app.state.settings.jwt_secret) >= 43
