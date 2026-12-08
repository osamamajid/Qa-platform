"""Hashed n-gram features for the Siamese hashing encoder (no PyTorch import)."""
import zlib

from ai_engine.preprocessing import char_ngrams, semantic_text

N_BUCKETS = 1 << 16


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) % N_BUCKETS


def featurize(text: str) -> list[int]:
    words = semantic_text(text).split()
    feats = [f"w:{w}" for w in words] + [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
    feats += [f"c:{g}" for g in char_ngrams(" ".join(words), 3)]
    return [_h(f) for f in feats] or [0]
