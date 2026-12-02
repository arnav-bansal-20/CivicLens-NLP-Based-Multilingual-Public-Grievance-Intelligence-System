"""From-scratch Word2Vec (Skip-gram) and FastText-style Subword Embeddings in PyTorch."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from src.preprocessing.pipeline import tokenize_multilingual


class ScratchWord2Vec:
    """Lightweight Skip-gram Word2Vec trained from scratch on domain corpora."""

    def __init__(self, vector_size: int = 64, window: int = 3, min_count: int = 2, epochs: int = 3, seed: int = 42) -> None:
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.seed = seed
        self.stoi: dict[str, int] = {}
        self.embeddings: np.ndarray | None = None

    def fit(self, texts: list[str]) -> "ScratchWord2Vec":
        torch.manual_seed(self.seed)
        counts: Counter[str] = Counter()
        tokenized = []
        for t in texts:
            toks = [w.lower() for w in tokenize_multilingual(t) if len(w) > 1]
            tokenized.append(toks)
            counts.update(toks)

        vocab = [w for w, c in counts.items() if c >= self.min_count][:10000]
        self.stoi = {w: i for i, w in enumerate(vocab)}
        if not vocab:
            self.embeddings = np.zeros((1, self.vector_size), dtype=np.float32)
            return self

        pairs = []
        for toks in tokenized:
            ids = [self.stoi[w] for w in toks if w in self.stoi]
            for i, center in enumerate(ids):
                for j in range(max(0, i - self.window), min(len(ids), i + self.window + 1)):
                    if i != j:
                        pairs.append((center, ids[j]))
            if len(pairs) > 120000:
                break

        in_emb = nn.Embedding(len(vocab), self.vector_size)
        out_emb = nn.Embedding(len(vocab), self.vector_size)
        opt = torch.optim.Adam(list(in_emb.parameters()) + list(out_emb.parameters()), lr=0.01)

        if pairs:
            c_arr = torch.tensor([p[0] for p in pairs], dtype=torch.long)
            o_arr = torch.tensor([p[1] for p in pairs], dtype=torch.long)
            bs = 512
            for _ in range(self.epochs):
                perm = torch.randperm(len(pairs))
                for start in range(0, len(pairs), bs):
                    idx = perm[start : start + bs]
                    c_b, o_b = c_arr[idx], o_arr[idx]
                    neg = torch.randint(0, len(vocab), (len(idx), 4))
                    vc = in_emb(c_b)
                    vo = out_emb(o_b)
                    vn = out_emb(neg)
                    pos_score = torch.sum(vc * vo, dim=1)
                    neg_score = torch.bmm(vn, vc.unsqueeze(2)).squeeze(2)
                    loss = -torch.log(torch.sigmoid(pos_score) + 1e-7).mean() - torch.log(torch.sigmoid(-neg_score) + 1e-7).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

        self.embeddings = in_emb.weight.detach().numpy()
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        assert self.embeddings is not None
        vecs = np.zeros((len(texts), self.vector_size), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = [self.stoi[w.lower()] for w in tokenize_multilingual(t) if w.lower() in self.stoi]
            if toks:
                vecs[i] = self.embeddings[toks].mean(axis=0)
        return vecs


class FastTextSubwordVectorizer:
    """FastText-style character n-gram hashed subword projection for Hinglish/typo robustness."""

    def __init__(self, dim: int = 128, min_n: int = 3, max_n: int = 5) -> None:
        self.dim = dim
        self.min_n = min_n
        self.max_n = max_n

    def _subwords(self, word: str) -> list[str]:
        w = f"<{word.lower()}>"
        grams = [w]
        for n in range(self.min_n, self.max_n + 1):
            if len(w) >= n:
                grams.extend(w[i : i + n] for i in range(len(w) - n + 1))
        return grams

    def _hash(self, s: str) -> tuple[int, float]:
        h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % self.dim
        sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
        return idx, sign

    def transform(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize_multilingual(t)
            for tok in toks:
                for g in self._subwords(tok):
                    idx, sign = self._hash(g)
                    mat[i, idx] += sign
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat
