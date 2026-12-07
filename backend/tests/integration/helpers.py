import uuid


class Api:
    """Thin client wrapper that registers/logs in and sends the CSRF header like the SPA does."""

    def __init__(self, client):
        self.c = client
        self.csrf = None

    def register(self, username=None, password="Str0ngPass!", email=None):
        username = username or "u" + uuid.uuid4().hex[:8]
        r = self.c.post("/api/v1/auth/register", json={"username": username, "password": password,
                                                        "email": email or f"{username}@example.com"})
        assert r.status_code == 201, r.text
        return self.login(username, password)

    def login(self, username, password="Str0ngPass!"):
        r = self.c.post("/api/v1/auth/login", json={"username": username, "password": password})
        if r.status_code == 200:
            self.csrf = r.json()["csrf_token"]
        return r

    def _h(self):
        return {"X-CSRF-Token": self.csrf} if self.csrf else {}

    def post(self, url, json=None):
        return self.c.post(url, json=json, headers=self._h())

    def put(self, url, json=None):
        return self.c.put(url, json=json, headers=self._h())

    def delete(self, url):
        return self.c.delete(url, headers=self._h())

    def get(self, url, **kw):
        return self.c.get(url, **kw)


def make_admin(app, username):
    from sqlalchemy import update
    from app.models import User, Role
    with app.state.SessionLocal() as s:
        s.execute(update(User).where(User.username == username).values(role=Role.admin))
        s.commit()


def set_role(app, username, role):
    from sqlalchemy import update
    from app.models import User, Role
    with app.state.SessionLocal() as s:
        s.execute(update(User).where(User.username == username).values(role=Role(role)))
        s.commit()
