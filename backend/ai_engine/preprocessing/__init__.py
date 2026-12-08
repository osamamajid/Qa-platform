"""Multilingual (Arabic/English) preprocessing.

Two separate configurations, as required:
- lexical_tokens(): for BM25/TF-IDF — normalized, stopwords removed, light Arabic stemming.
- semantic_text():  for the Siamese encoder — normalized only, stopwords KEPT.
"""
from functools import lru_cache
import math
import re
import unicodedata
from collections import Counter

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # tashkeel + tatweel
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_AR = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-z]")

STOPWORDS = frozenset("""
في من الي على عن مع هل ما ماذا كيف لماذا متي اين هو هي هم انا انت هذا هذه ذلك تلك التي الذي
الذين او ثم قد لا لم لن ان كان يكون بعد قبل عند كل اي احد بين حتي اذا لكن رغم ايضا شنو منو شلون
اريد ابي استطيع اقدر يمكن ممكن طريقه افضل كيفيه عمل اعمل
the a an to of in on for is are how what why do does with my and or can i from by be this that s t d m
""".split())


def normalize(text: str) -> str:
    """Unicode NFKC, lowercase, remove diacritics/tatweel, unify alef/ya/ta-marbuta/hamza seats."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = _DIACRITICS.sub("", t)
    # keep programming-language names that are only letters + symbols: c# → csharp, c++ → cplusplus
    t = re.sub(r"(?<![a-z0-9])([a-z])\+\+", r"\1plusplus", t)
    t = re.sub(r"(?<![a-z0-9])([a-z])#", r"\1sharp", t)
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = _NON_WORD.sub(" ", t).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def _stem(tok: str) -> str:
    if not _AR.match(tok):
        return tok
    for p in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if tok.startswith(p) and len(tok) - len(p) >= 3:
            tok = tok[len(p):]
            break
    for s in ("ات", "ين", "ون", "ها", "ه"):
        if tok.endswith(s) and len(tok) - len(s) >= 3:
            tok = tok[: -len(s)]
            break
    return tok


STOPWORDS = frozenset(normalize(w) for w in STOPWORDS)  # compare in normalized form (على → علي)


def lexical_tokens(text: str) -> list[str]:
    return [_stem(w) for w in normalize(text).split()
            if w not in STOPWORDS and (len(w) > 1 or _LATIN.match(w))]  # single Latin letters: R, C


def light_text(text: str) -> str:
    """For pretrained transformers (e.g. MiniLM): remove diacritics and tatweel only; keep letters, case
    and punctuation the model's tokenizer was trained on."""
    t = _DIACRITICS.sub("", unicodedata.normalize("NFKC", text or ""))
    return re.sub(r"\s+", " ", t).strip()


def semantic_text(text: str) -> str:
    return normalize(text)


def char_ngrams(text: str, n: int = 3) -> set[str]:
    out = set()
    for w in normalize(text).split():
        w = f"<{w}>"
        out.update(w[i:i + n] for i in range(max(1, len(w) - n + 1)))
    return out


def detect_language(text: str) -> str:
    ar, la = len(_AR.findall(text)), len(_LATIN.findall(text))
    if ar + la == 0:
        return "en"
    r = ar / (ar + la)
    return "ar" if r > 0.7 else "en" if r < 0.3 else "mixed"


# Words that say what kind of question it is, not what it is about. Sharing only these with a
# result is no evidence the result is on topic ("best football team" → "Best state management…").
_GENERIC = """
best fix how way ways good better problem problems issue issues use using difference between make get
work works solve help new correct right simple easy
افضل احسن الفرق فرق طريقة طريقه مشكلة مشكله مشاكل حل احل اسوي اعمل استخدم استخدام شلون شنو ليش
كيفية افضل جيد صحيح سهل جديد
"""


def content_keywords(text: str, k: int = 5, df: dict[str, int] | None = None, n_docs: int = 1) -> list[str]:
    """extract_keywords without the generic question words."""
    return [t for t in extract_keywords(text, k + 5, df, n_docs) if t not in _generic_words()][:k]


@lru_cache(maxsize=1)
def _generic_words() -> frozenset:
    return frozenset(t for w in _GENERIC.split() for t in lexical_tokens(w))


def extract_keywords(text: str, k: int = 5, df: dict[str, int] | None = None, n_docs: int = 1) -> list[str]:
    """Top-k tokens by tf * idf (idf from corpus df when given; otherwise Latin/long tokens favoured)."""
    tf = Counter(lexical_tokens(text))
    def score(t):
        idf = math.log((n_docs + 1) / (df.get(t, 0) + 1)) + 1 if df else (2.0 if _LATIN.match(t) else 1.0)
        return tf[t] * idf + len(t) * 1e-3
    return sorted(tf, key=score, reverse=True)[:k]
