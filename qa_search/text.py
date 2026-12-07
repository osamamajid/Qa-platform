"""معالجة النص العربي والإنجليزي: توحيد الحروف، إزالة التشكيل، التقطيع، وكلمات التوقف."""
import re

_DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰـ]")  # تشكيل + تطويل
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)

STOPWORDS = set("""
في من الى إلى على عن مع هل ما ماذا كيف لماذا متى اين أين هو هي هم انا أنا انت
هذا هذه ذلك تلك التي الذي الذين او أو ثم قد لا لم لن ان أن إن كان يكون بعد قبل
عند كل اي أي شنو منو شلون اريد ابي احد بين حتى اذا إذا لكن رغم ايضا أيضاً
طريقة افضل أفضل ما هي ما هو كيفية استطيع اقدر يمكن ممكن عمل اعمل
the a an to of in on for is are how what why do does with my and or can i from by be it this that
""".split())


def normalize(text: str) -> str:
    """توحيد أشكال الألف والياء والتاء المربوطة وإزالة التشكيل وتحويل الإنجليزي لأحرف صغيرة."""
    t = text.lower()
    t = _DIACRITICS.sub("", t)
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    t = _NON_WORD.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def _light_stem(tok: str) -> str:
    """تجذيع خفيف: إزالة "ال" والواو/الباء/اللام المتصلة إذا بقيت الكلمة طويلة بما يكفي."""
    if not re.match(r"^[؀-ۿ]+$", tok):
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


def tokenize(text: str, stem: bool = True) -> list[str]:
    toks = [w for w in normalize(text).split() if w not in STOPWORDS and len(w) > 1]
    return [_light_stem(w) for w in toks] if stem else toks


def char_ngrams(text: str, n: int = 3) -> set[str]:
    grams = set()
    for w in normalize(text).split():
        w = f"<{w}>"
        grams.update(w[i:i + n] for i in range(max(1, len(w) - n + 1)))
    return grams
