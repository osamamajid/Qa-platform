import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session


@pytest.fixture()
def session(migrated_db):
    eng = sa.create_engine(migrated_db)
    with Session(eng) as s:
        yield s
        s.rollback()


def _seed(s):
    from app.models import User, Question, Answer
    u = User(username="u" + str(id(s)), email=f"{id(s)}@x.io", password_hash="h")
    s.add(u)
    s.flush()
    q = Question(user_id=u.id, title="t", body="b", language="ar")
    s.add(q)
    s.flush()
    return u, q


def test_second_accepted_answer_rejected(session):
    from app.models import Answer
    u, q = _seed(session)
    session.add_all([Answer(question_id=q.id, user_id=u.id, answer_text="a", is_accepted=True),
                     Answer(question_id=q.id, user_id=u.id, answer_text="b", is_accepted=True)])
    with pytest.raises(IntegrityError):
        session.flush()


def test_double_vote_rejected(session):
    from app.models import Vote
    u, q = _seed(session)
    session.add_all([Vote(user_id=u.id, question_id=q.id, vote_type=1),
                     Vote(user_id=u.id, question_id=q.id, vote_type=-1)])
    with pytest.raises(IntegrityError):
        session.flush()


def test_vote_must_target_exactly_one(session):
    from app.models import Vote
    u, q = _seed(session)
    session.add(Vote(user_id=u.id, vote_type=1))
    with pytest.raises(IntegrityError):
        session.flush()


def test_delete_question_cascades(session):
    from app.models import Answer, Vote, Question
    u, q = _seed(session)
    session.add(Answer(question_id=q.id, user_id=u.id, answer_text="a"))
    session.add(Vote(user_id=u.id, question_id=q.id, vote_type=1))
    session.flush()
    session.execute(sa.delete(Question).where(Question.id == q.id))
    assert session.scalar(sa.select(sa.func.count()).select_from(Answer).where(Answer.question_id == q.id)) == 0
    assert session.scalar(sa.select(sa.func.count()).select_from(Vote).where(Vote.question_id == q.id)) == 0


def test_migration_down_and_up(db_url):
    from alembic import command
    from alembic.config import Config
    from tests.conftest import PG_ADMIN, ROOT
    url = PG_ADMIN.rsplit("/", 1)[0] + "/qa_migr_check"
    admin = sa.create_engine(PG_ADMIN, isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(sa.text('DROP DATABASE IF EXISTS qa_migr_check WITH (FORCE)'))
        c.execute(sa.text('CREATE DATABASE qa_migr_check'))
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    insp = sa.inspect(sa.create_engine(url))
    assert {"users", "questions", "answers", "votes", "model_registry"} <= set(insp.get_table_names())
