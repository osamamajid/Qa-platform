"""المرحلة 2: شبكة Siamese (مُرمِّز واحد بأوزان مشتركة للسؤالين) لحساب التشابه الدلالي.

المُرمِّز لا يحتاج نموذجاً جاهزاً من الإنترنت: يحوّل الكلمات والثنائيات ومقاطع الحروف
إلى أرقام عبر hashing، ثم EmbeddingBag ثم طبقتين، ويُخرج متجهاً مُطبّعاً.
التدريب بخسارة in-batch contrastive: كل سؤال يجب أن يقترب من صياغة أخرى لنفس المشكلة
ويبتعد عن بقية أسئلة الدفعة.
"""
import random
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import tokenize, char_ngrams

N_BUCKETS = 1 << 16


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) % N_BUCKETS


def featurize(text: str) -> list[int]:
    toks = tokenize(text)
    feats = [f"w:{t}" for t in toks]
    feats += [f"b:{a}_{b}" for a, b in zip(toks, toks[1:])]
    feats += [f"c:{g}" for g in char_ngrams(" ".join(toks), 3)]
    return [_h(f) for f in feats] or [0]


class Encoder(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.emb = nn.EmbeddingBag(N_BUCKETS, dim, mode="mean", sparse=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Dropout(0.1), nn.Linear(dim, dim))

    def forward(self, ids, offsets):
        return F.normalize(self.mlp(self.emb(ids, offsets)), dim=-1)


def _batch(texts):
    feats = [featurize(t) for t in texts]
    offsets = torch.tensor([0] + [len(f) for f in feats[:-1]]).cumsum(0)
    return torch.tensor([i for f in feats for i in f]), offsets


class SiameseModel:
    def __init__(self, dim: int = 128, seed: int = 0):
        torch.manual_seed(seed)
        random.seed(seed)
        self.net = Encoder(dim)

    def fit(self, texts: list[str], groups: list[int], epochs: int = 80, batch: int = 24,
            lr: float = 3e-3, temp: float = 0.07, verbose: bool = False):
        by_group: dict[int, list[int]] = {}
        for i, g in enumerate(groups):
            by_group.setdefault(g, []).append(i)
        usable = [g for g, ids in by_group.items() if len(ids) >= 2]
        opts = [torch.optim.SparseAdam(list(self.net.emb.parameters()), lr=lr),
                torch.optim.Adam(self.net.mlp.parameters(), lr=lr)]
        self.net.train()
        for ep in range(epochs):
            random.shuffle(usable)
            total = 0.0
            for s in range(0, len(usable), batch):
                gs = usable[s:s + batch]
                if len(gs) < 2:
                    continue
                pairs = [random.sample(by_group[g], 2) for g in gs]
                a = self.net(*_batch([texts[p[0]] for p in pairs]))
                b = self.net(*_batch([texts[p[1]] for p in pairs]))
                logits = a @ b.T / temp
                target = torch.arange(len(gs))
                loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
                for o in opts:
                    o.zero_grad()
                loss.backward()
                for o in opts:
                    o.step()
                total += loss.item()
            if verbose and (ep % 20 == 0 or ep == epochs - 1):
                print(f"  siamese epoch {ep:3d} loss={total:.3f}")
        self.net.eval()
        return self

    @torch.no_grad()
    def encode(self, texts: list[str]) -> np.ndarray:
        self.net.eval()
        return self.net(*_batch(texts)).numpy()

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path))
        self.net.eval()
        return self
