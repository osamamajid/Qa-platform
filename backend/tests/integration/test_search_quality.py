"""Search quality found in the recorded user test (2026-12-08)."""
import pytest
from fastapi.testclient import TestClient

from tests.integration.helpers import Api
from tests.integration.test_search_api import seeded  # noqa: F401  (module fixture)


@pytest.fixture(autouse=True)
def _fresh_rate_window(seeded):  # noqa: F811  — many searches here; the limit is tested elsewhere
    for k in seeded.state.redis.scan_iter("rl:*"):
        seeded.state.redis.delete(k)


def _search(client, q, **kw):
    r = (client.post("/api/v1/search", {"query": q, **kw}) if isinstance(client, Api)
         else client.post("/api/v1/search", json={"query": q, **kw}))
    assert r.status_code == 200, r.text
    return r.json()


def test_unanswered_exact_match_is_not_buried(seeded):  # noqa: F811
    """A new question with no answers that is the only one naming the topic must rank first,
    not below answered questions that merely share letters (a new XSS question ranked 5th for 'xss' in the recorded test)."""
    api = Api(TestClient(seeded))
    api.register()
    qid = api.post("/api/v1/questions", {
        "title": "كيف احمي سيرفري من ثغرة Log4Shell في مكتبة log4j",
        "body": "عندي تطبيق جافا قديم ويستخدم log4j", "tags": ["log4j"]}).json()["id"]
    for q in ("log4j", "ثغرة log4j شنو هي وشلون اسدها"):
        assert _search(api, q)["results"][0]["question_id"] == qid, q


@pytest.mark.parametrize("q", ["ما هي عاصمة فرنسا", "وصفة كيك الشوكولاتة", "best football team"])
def test_off_domain_query_is_flagged(seeded, q):  # noqa: F811
    with TestClient(seeded) as c:
        assert _search(c, q)["low_confidence"] is True


@pytest.mark.parametrize("q", ["شلون اجيب داتا من api بتطبيق فلاتر", "الانترنت يعمل لكن المواقع لا تفتح",
                               "كيف احمي السيرفر من محاولات الاختراق", "كيف اعمل نسخ احتياطي للسيرفر",
                               "how to build an API with FastAPI in python", "ssh brute force", "dns"])
def test_in_domain_query_is_not_flagged(seeded, q):  # noqa: F811
    with TestClient(seeded) as c:
        assert _search(c, q)["low_confidence"] is False
