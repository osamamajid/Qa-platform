from ai_engine.preprocessing import (detect_language, extract_keywords, lexical_tokens, normalize,
                                    semantic_text)


def test_normalize_arabic_variants():
    assert normalize("أَإِآ ـــ مُستشفى") == "ااا مستشفي"


def test_normalize_keeps_english_lowercased():
    assert normalize("How to FIX CORS?") == "how to fix cors"


def test_detect_language():
    assert detect_language("How to fix CORS") == "en"
    assert detect_language("كيف احمي السيرفر من الاختراق") == "ar"
    assert detect_language("كيف اضبط firewall على Ubuntu server") == "mixed"


def test_mixed_query_keeps_latin_terms():
    toks = lexical_tokens("كيف اضبط Firewall على Ubuntu")
    assert "firewall" in toks and "ubuntu" in toks
    assert "كيف" not in toks  # stopword removed for lexical retrieval


def test_semantic_text_keeps_stopwords():
    assert "كيف" in semantic_text("كيف اضبط الجدار الناري")


def test_extract_keywords_prefers_rare_terms():
    kws = extract_keywords("كيف احمي السيرفر من هجمات DDoS على السيرفر", k=3)
    assert "ddos" in kws and len(kws) <= 3


def test_empty_and_symbols_only():
    assert lexical_tokens("   ") == [] and lexical_tokens("😀 !!") == []


def test_stopwords_match_after_normalization():
    toks = lexical_tokens("كيف اضبط الجدار الناري على السيرفر إلى متى")
    assert "علي" not in toks and "الي" not in toks and "متي" not in toks


def test_content_keywords_drop_generic_question_words():
    from ai_engine.preprocessing import content_keywords
    assert set(content_keywords("best football team")) == {"football", "team"}
    assert set(content_keywords("how to fix blue screen on windows")) == {"blue", "screen", "windows"}
    assert "tcp" in content_keywords("ما هو الفرق بين TCP و UDP")
    assert content_keywords("الفرق طريقة افضل مشكلة how best fix") == []
