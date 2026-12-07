"""Load a dataset into PostgreSQL as questions + accepted answers (default: the synthetic demo set).

    python scripts/seed_demo.py [--data path] [--reset]
Creates a 'demo' author account (no password login) and an 'admin' account if ADMIN_PASSWORD is set.
"""
import argparse
import os
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import delete, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ai_engine.data import Row, clean, load_dataset  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.models import Answer, Category, Question, Role, Tag, User  # noqa: E402

DEMO = Path(__file__).resolve().parents[2] / "data/raw/demo_topics.json"


def _user(db: Session, name: str, role=Role.user, password: str | None = None) -> User:
    u = db.scalar(select(User).where(User.username == name))
    if not u:
        u = User(username=name, email=f"{name}@demo.local", role=role,
                 password_hash=hash_password(password or secrets.token_urlsafe(24)), is_active=True)
        db.add(u)
        db.flush()
    return u


def import_rows(db: Session, rows: list[Row], owner: User | None = None) -> int:
    owner = owner or _user(db, "demo")
    answerer = _user(db, "demo_expert")
    cats = {c.name: c for c in db.scalars(select(Category))}
    tags = {t.name: t for t in db.scalars(select(Tag))}
    existing = set(db.scalars(select(Question.title)))
    n = 0
    for r in rows:
        if r.question_title in existing:
            continue
        if r.category and r.category not in cats:
            cats[r.category] = Category(name=r.category)
            db.add(cats[r.category])
        qtags = []
        for t in r.tags:
            t = t.strip().lower()
            if t not in tags:
                tags[t] = Tag(name=t)
                db.add(tags[t])
            qtags.append(tags[t])
        q = Question(user_id=owner.id, title=r.question_title, body=r.question_body, language=r.language,
                     category=cats.get(r.category), duplicate_group=r.duplicate_group)
        q.tags = qtags
        db.add(q)
        db.flush()
        if r.answer_text:
            db.add(Answer(question_id=q.id, user_id=answerer.id, answer_text=r.answer_text, is_accepted=True))
        n += 1
    db.flush()
    return n


def seed(db: Session, data=DEMO, reset: bool = False) -> int:
    if reset:
        db.execute(delete(Question))
    rows, _ = clean(load_dataset(data))
    if os.environ.get("ADMIN_PASSWORD"):
        _user(db, os.environ.get("ADMIN_USERNAME", "admin"), Role.admin, os.environ["ADMIN_PASSWORD"])
    return import_rows(db, rows)


if __name__ == "__main__":
    from sqlalchemy import create_engine
    from app.core.config import Settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEMO))
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    with Session(create_engine(Settings().database_url)) as s:
        n = seed(s, a.data, a.reset)
        s.commit()
    print(f"imported {n} questions")
