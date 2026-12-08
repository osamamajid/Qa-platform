"""PyTorch-free Siamese inference with ONNX Runtime (float or INT8).

OnnxHashingEncoder     — the offline hashing Siamese network exported to ONNX.
OnnxTransformerEncoder — a sentence-transformers model (e.g. multilingual MiniLM-L12) exported to ONNX:
                         WordPiece tokenizer (tokenizers) → encoder → mean pooling → L2 normalize.
Both encode queries through an LRU cache so a repeated question is never re-encoded.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ai_engine.preprocessing import light_text
from ai_engine.semantic.features import featurize

BATCH = 256


def _session(path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("ONNX_THREADS", "1"))  # one worker per core
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class _QueryCache:
    def _init_cache(self, size: int = 4096):
        self._cached = lru_cache(maxsize=size)(lambda t: self.encode([t])[0])

    def encode_query(self, text: str) -> np.ndarray:
        return self._cached(text)

    def cache_info(self):
        return self._cached.cache_info()


class OnnxHashingEncoder(_QueryCache):
    kind = "onnx-hashing"

    def __init__(self, path):
        self.path = Path(path)
        self.sess = _session(self.path)
        self._init_cache()

    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        for s in range(0, len(texts), BATCH):
            feats = [featurize(t) for t in texts[s:s + BATCH]]
            L = max(len(f) for f in feats)
            ids = np.zeros((len(feats), L), np.int64)
            mask = np.zeros((len(feats), L), np.float32)
            for i, f in enumerate(feats):
                ids[i, :len(f)], mask[i, :len(f)] = f, 1.0
            out.append(self.sess.run(None, {"ids": ids, "mask": mask})[0])
        if not out:
            return np.zeros((0, self.sess.get_outputs()[0].shape[-1] or 0), np.float32)
        return np.vstack(out).astype(np.float32)


class OnnxTransformerEncoder(_QueryCache):
    kind = "onnx-transformer"

    def __init__(self, d, file: str | None = None):
        from tokenizers import Tokenizer
        self.dir = Path(d)
        cfg = json.loads((self.dir / "encoder_config.json").read_text(encoding="utf-8"))
        self.max_len, self.dim = cfg["max_len"], cfg["dim"]
        self.tok = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        self.tok.enable_truncation(self.max_len)
        self.tok.enable_padding(pad_id=cfg["pad_id"], pad_token=cfg["pad_token"])
        self.sess = _session(self.dir / (file or cfg.get("file", "encoder.onnx")))
        self._inputs = {i.name for i in self.sess.get_inputs()}
        self._init_cache()

    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        for s in range(0, len(texts), BATCH):
            enc = self.tok.encode_batch([light_text(t) or " " for t in texts[s:s + BATCH]])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]
            m = mask[..., None].astype(np.float32)
            v = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)       # mean pooling
            out.append(v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None))
        return np.vstack(out).astype(np.float32) if out else np.zeros((0, self.dim), np.float32)


def load_encoder(d, meta: dict):
    d = Path(d)
    if meta["backend"] == "onnx-hashing":
        return OnnxHashingEncoder(d / meta.get("encoder_file", "encoder.onnx"))
    return OnnxTransformerEncoder(d, file=meta.get("encoder_file"))
