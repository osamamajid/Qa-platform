from fastapi.testclient import TestClient

from tests.integration.helpers import Api, set_role

Q = {"title": "كيف اضبط الجدار الناري على سيرفر اوبونتو", "body": "عندي سيرفر جديد واريد اغلاق المنافذ",
     "tags": ["ufw", "firewall"], "language": "ar"}


def _two_users(app):
    a = Api(TestClient(app)); a.register()
    b = Api(TestClient(app)); b.register()
    return a, b


def test_question_crud_and_permissions(app, client):
    a, b = _two_users(app)
    r = a.post("/api/v1/questions", Q)
    assert r.status_code == 201
    qid = r.json()["id"]
    assert sorted(t["name"] for t in r.json()["tags"]) == ["firewall", "ufw"]
    assert b.put(f"/api/v1/questions/{qid}", {"title": "تعديل من شخص اخر غير مسموح"}).status_code == 403
    assert a.put(f"/api/v1/questions/{qid}", {"title": "كيف اضبط ufw على اوبونتو 24"}).json()["title"].endswith("24")
    d = client.get(f"/api/v1/questions/{qid}").json()
    assert d["views_count"] == 1 and d["author"]["username"]
    set_role(app, b.get("/api/v1/users/me").json()["username"], "moderator")
    assert b.delete(f"/api/v1/questions/{qid}").status_code == 204
    assert client.get(f"/api/v1/questions/{qid}").status_code == 404


def test_question_validation(app):
    a, _ = _two_users(app)
    assert a.post("/api/v1/questions", {"title": "قصير", "body": ""}).status_code == 422
    assert a.post("/api/v1/questions", {"title": "x" * 400, "body": "b"}).status_code == 422


def test_guest_cannot_post(client):
    assert client.post("/api/v1/questions", json=Q).status_code == 401


def test_answers_accept_votes_reputation(app):
    a, b = _two_users(app)
    qid = a.post("/api/v1/questions", Q).json()["id"]
    an1 = b.post("/api/v1/answers", {"question_id": qid, "answer_text": "استخدم ufw default deny incoming"}).json()["id"]
    an2 = b.post("/api/v1/answers", {"question_id": qid, "answer_text": "او استخدم iptables مباشرة"}).json()["id"]
    assert b.post(f"/api/v1/answers/{an1}/accept").status_code == 403  # only question author
    assert a.post(f"/api/v1/answers/{an1}/accept").status_code == 200
    assert a.post(f"/api/v1/answers/{an2}/accept").status_code == 200  # swaps
    answers = a.get(f"/api/v1/questions/{qid}/answers").json()
    assert [x["id"] for x in answers if x["is_accepted"]] == [an2]
    rep0 = b.get("/api/v1/users/me").json()["reputation"]
    assert a.post("/api/v1/votes", {"answer_id": an1, "vote_type": 1}).json()["votes_count"] == 1
    assert b.get("/api/v1/users/me").json()["reputation"] == rep0 + 10
    assert a.post("/api/v1/votes", {"answer_id": an1, "vote_type": 1}).json()["votes_count"] == 0  # toggle off
    assert a.post("/api/v1/votes", {"answer_id": an1, "vote_type": -1}).json()["votes_count"] == -1
    assert b.get("/api/v1/users/me").json()["reputation"] == rep0 - 2
    assert b.post("/api/v1/votes", {"answer_id": an1, "vote_type": 1}).status_code == 400  # own post


def test_comments_and_notifications(app):
    a, b = _two_users(app)
    qid = a.post("/api/v1/questions", Q).json()["id"]
    assert b.post("/api/v1/comments", {"question_id": qid, "content": "هل جربت ufw status؟"}).status_code == 201
    b.post("/api/v1/answers", {"question_id": qid, "answer_text": "جواب مفيد عن الجدار الناري"})
    notes = a.get("/api/v1/notifications").json()
    assert {n["notification_type"] for n in notes["items"]} >= {"comment", "answer"}
    assert a.post(f"/api/v1/notifications/{notes['items'][0]['id']}/read").status_code == 200
    assert len(a.get(f"/api/v1/questions/{qid}").json()["comments"]) == 1


def test_list_pagination_and_filters(app):
    a, _ = _two_users(app)
    for i in range(3):
        a.post("/api/v1/questions", {**Q, "title": f"سؤال رقم {i} عن الشبكات والحماية", "tags": ["pagetest"]})
    r = a.get("/api/v1/questions", params={"tag": "pagetest", "page_size": 2, "page": 1}).json()
    assert r["total"] == 3 and len(r["items"]) == 2 and r["page_size"] == 2
    assert a.get("/api/v1/questions", params={"page_size": 500}).status_code == 422


def test_body_with_html_is_returned_as_text(app):
    a, _ = _two_users(app)
    body = "كيف امنع <script>alert(1)</script> في الموقع؟"
    qid = a.post("/api/v1/questions", {**Q, "body": body}).json()["id"]
    assert a.get(f"/api/v1/questions/{qid}").json()["body"] == body  # stored verbatim; UI escapes on render
