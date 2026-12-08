"""Stage 3: Siamese network for semantic similarity.

Both backends are Siamese: ONE encoder with shared weights encodes the user question and every
candidate; similarity = cosine of the two L2-normalized vectors.

- HashingSiamese: PyTorch, trains from scratch offline. Hashed word/bigram/char-3gram features →
  EmbeddingBag → MLP. Loss: in-batch contrastive (InfoNCE) with BM25 hard negatives added to
  each batch, which is the multi-negative form of a triplet loss.
- SbertSiamese: sentence-transformers multilingual model (e.g. paraphrase-multilingual-mpnet-base-v2,
  intfloat/multilingual-e5-base) fine-tuned with MultipleNegativesRankingLoss. Needs the model files
  (Hugging Face access or a local path).
"""
from pathlib import Path

import numpy as np

from ai_engine.semantic.features import N_BUCKETS, featurize  # noqa: F401


def __getattr__(name):  # PyTorch is imported only when a training/export class is actually used
    if name in ("HashingSiamese", "SbertSiamese"):
        from ai_engine.semantic import torch_models
        return getattr(torch_models, name)
    raise AttributeError(name)


class EmbeddingCache:
    """Persists question embeddings per encoder version so searches never re-encode the corpus."""

    def __init__(self, path):
        self.path = Path(path)
        self._data: dict[int, np.ndarray] = {}
        self._version = None
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self._version = str(z["version"])
            self._data = {int(i): v for i, v in zip(z["ids"], z["vecs"])}

    def get_or_encode(self, encoder, texts: dict[int, str]) -> dict[int, np.ndarray]:
        ver = getattr(encoder, "version", None)
        if ver != self._version:
            self._data, self._version = {}, ver
        todo = [i for i in texts if i not in self._data]
        if todo:
            vecs = encoder.encode([texts[i] for i in todo])
            self._data.update(zip(todo, vecs))
            self._flush()
        return {i: self._data[i] for i in texts}

    def drop(self, ids):
        for i in ids:
            self._data.pop(i, None)

    def _flush(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ids = np.array(list(self._data), dtype=np.int64)
        vecs = np.stack(list(self._data.values())) if self._data else np.zeros((0, 1), np.float32)
        np.savez(self.path, ids=ids, vecs=vecs, version=np.array(self._version or ""))
