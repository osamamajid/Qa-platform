"""PyTorch Siamese encoders (training + export). Inference can run without this module via ONNX."""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_engine.preprocessing import light_text
from ai_engine.semantic.features import N_BUCKETS, featurize


class _Encoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.emb = nn.EmbeddingBag(N_BUCKETS, dim, mode="mean", sparse=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Dropout(0.1), nn.Linear(dim, dim))

    def forward(self, ids, offsets):
        return F.normalize(self.mlp(self.emb(ids, offsets)), dim=-1)


def _batch(texts):
    feats = [featurize(t) for t in texts]
    offsets = torch.tensor([0] + [len(f) for f in feats[:-1]]).cumsum(0)
    return torch.tensor([i for f in feats for i in f]), offsets


class HashingSiamese:
    kind = "hashing"

    def __init__(self, dim: int = 128, seed: int = 0):
        self.dim, self.seed = dim, seed
        torch.manual_seed(seed)
        self.net = _Encoder(dim)
        self.net.eval()
        self.history: list[float] = []

    def fit(self, texts: list[str], groups: list, epochs: int = 20, batch: int = 24, lr: float = 3e-3,
            temp: float = 0.2, hard_negatives: list[tuple[int, int]] | None = None, verbose: bool = False):
        rnd = random.Random(self.seed)
        torch.manual_seed(self.seed)
        by_g: dict = {}
        for i, g in enumerate(groups):
            by_g.setdefault(g, []).append(i)
        usable = [g for g, m in by_g.items() if len(m) >= 2]
        negs: dict[int, list[int]] = {}
        for a, n in hard_negatives or []:
            negs.setdefault(a, []).append(n)
        opts = [torch.optim.SparseAdam(list(self.net.emb.parameters()), lr=lr),
                torch.optim.Adam(self.net.mlp.parameters(), lr=lr)]
        self.net.train()
        for ep in range(epochs):
            rnd.shuffle(usable)
            total = 0.0
            for s in range(0, len(usable), batch):
                gs = usable[s:s + batch]
                if len(gs) < 2:
                    continue
                pairs = [rnd.sample(by_g[g], 2) for g in gs]
                extra = [rnd.choice(negs[p[0]]) for p in pairs if negs.get(p[0])]
                a = self.net(*_batch([texts[p[0]] for p in pairs]))
                b = self.net(*_batch([texts[p[1]] for p in pairs] + [texts[i] for i in extra]))
                logits = a @ b.T / temp
                target = torch.arange(len(gs))
                loss = F.cross_entropy(logits, target) + F.cross_entropy(logits[:, :len(gs)].T, target)
                for o in opts:
                    o.zero_grad()
                loss.backward()
                for o in opts:
                    o.step()
                total += loss.item()
            self.history.append(total)
            if verbose and (ep % 20 == 0 or ep == epochs - 1):
                print(f"  siamese epoch {ep:3d} loss={total:.4f}")
        self.net.eval()
        return self

    @torch.no_grad()
    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.net(*_batch(texts)).numpy().astype(np.float32)

    def save(self, d: Path):
        torch.save({"state": self.net.state_dict(), "dim": self.dim}, Path(d) / "siamese.pt")

    @classmethod
    def load(cls, d: Path):
        ck = torch.load(Path(d) / "siamese.pt")
        m = cls(dim=ck["dim"])
        m.net.load_state_dict(ck["state"])
        m.net.eval()
        return m


class SbertSiamese:
    kind = "sbert"

    def __init__(self, model_name_or_path: str):
        self.name = model_name_or_path
        self._model = None

    def _m(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("sentence-transformers is not installed: pip install sentence-transformers") from e
            try:
                self._model = SentenceTransformer(self.name)
            except Exception as e:
                raise RuntimeError(f"Could not load or download model '{self.name}'. Allow huggingface.co "
                                   f"or point to a local model directory. ({type(e).__name__})") from e
        return self._model

    def fit(self, texts, groups, epochs: int = 1, batch: int = 32, hard_negatives=None, **_):
        from sentence_transformers import InputExample, losses
        from torch.utils.data import DataLoader
        m = self._m()
        by_g: dict = {}
        for i, g in enumerate(groups):
            by_g.setdefault(g, []).append(i)
        neg = dict(hard_negatives or [])
        texts = [light_text(t) for t in texts]   # same light normalization as encode() and the ONNX encoder
        ex = [InputExample(texts=[texts[a], texts[b]] + ([texts[neg[a]]] if a in neg else []))
              for m_ in by_g.values() for a in m_ for b in m_ if a != b]
        dl = DataLoader(ex, shuffle=True, batch_size=batch)
        m.fit(train_objectives=[(dl, losses.MultipleNegativesRankingLoss(m))], epochs=epochs, show_progress_bar=False)
        return self

    def encode(self, texts):
        return self._m().encode([light_text(t) for t in texts], normalize_embeddings=True,
                                batch_size=64).astype(np.float32)

    def save(self, d: Path):
        self._m().save(str(Path(d) / "sbert"))

    @classmethod
    def load(cls, d: Path):
        return cls(str(Path(d) / "sbert"))
