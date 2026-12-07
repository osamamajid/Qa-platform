"""Unit regressions for deferred review items M3, M4, M6, M7."""
import json
from pathlib import Path

import pytest

from ai_engine.data import load_dataset
from ai_engine.preprocessing import lexical_tokens

DEMO = Path(__file__).resolve().parents[3] / "data/raw/demo_topics.json"


# M3 -------------------------------------------------------------------------------------------
def test_csv_multiline_field_and_bom(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes(('﻿question_title,answer_text\n'
                   '"كيف اضبط ufw","السطر الاول\nالسطر الثاني"\n'
                   'How to fix CORS,add header\n').encode("utf-8"))
    rows = load_dataset(p)
    assert len(rows) == 2 and rows[0].question_title == "كيف اضبط ufw"
    assert rows[0].answer_text == "السطر الاول\nالسطر الثاني"


# M4 -------------------------------------------------------------------------------------------
def test_default_groups_do_not_collide_across_files(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps({"question_title": "سؤال من الملف الاول"}) + "\n", encoding="utf-8")
    b.write_text(json.dumps({"question_title": "سؤال من الملف الثاني"}) + "\n", encoding="utf-8")
    assert load_dataset(a)[0].duplicate_group != load_dataset(b)[0].duplicate_group


def test_explicit_groups_kept(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text(json.dumps({"question_title": "x y z", "duplicate_group": "g1"}) + "\n", encoding="utf-8")
    assert load_dataset(a)[0].duplicate_group == "g1"


# M6 -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,token", [("مشكلة في C# مع LINQ", "csharp"), ("تعلم C++ بسرعة", "cplusplus"),
                                        ("تحليل البيانات بلغة R", "r"), ("قسم IT في الشركة", "it"),
                                        ("F# vs C#", "fsharp")])
def test_short_latin_terms_kept(text, token):
    assert token in lexical_tokens(text)


# M7 -------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pipe():
    from ai_engine.data import make_group_folds
    from ai_engine.inference import SearchPipeline
    rows = load_dataset(DEMO)
    f = make_group_folds(rows, 5, 0)
    return rows, SearchPipeline.train(rows, [i for x in f[:3] for i in x], f[3])


def test_gibberish_query_is_flagged_low_confidence(pipe):
    _, p = pipe
    out = p.search("qzxv blorptung frimzak wubbadoo")
    assert out.low_confidence is True


def test_real_queries_not_flagged_and_still_answered(pipe):
    rows, p = pipe
    for i in range(0, len(rows), 11):
        out = p.search(rows[i].question_title, top_k=3)
        assert out.results and out.results[0].question_id == i and out.low_confidence is False
    assert p.search("ابي اعرف ليش النت ثقيل").low_confidence is False
