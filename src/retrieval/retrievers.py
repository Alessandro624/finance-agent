"""Dense (embeddings + cosine), sparse (BM25) and hybrid (Reciprocal Rank Fusion) retrievers,
implemented with numpy as in Lab02. Each retriever returns chunk indices ranked by relevance."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np

DEFAULT_EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # handles Italian queries
_TOKEN = re.compile(r"\w+", re.UNICODE)


@lru_cache(maxsize=2)
def embedder(name: str = DEFAULT_EMBEDDER):
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from sentence_transformers import SentenceTransformer

    # A cached model should not wait for Hub metadata on each MCP startup.
    try:
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except OSError:
        if HF_HUB_OFFLINE:
            raise
        return SentenceTransformer(name, device="cpu")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class DenseRetriever:
    """Rank normalized embeddings by cosine similarity, including matches with different wording."""

    def __init__(self, texts: list[str], model_name: str = DEFAULT_EMBEDDER):
        self.model_name = model_name
        self.matrix = self.encode(texts)  # (n_chunks, dim), L2-normalized

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(embedder(self.model_name).encode(texts, normalize_embeddings=True))

    def rank(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.matrix @ self.encode([query])[0]  # cosine similarity
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class BM25Retriever:
    """Rank exact query terms by rarity and frequency, accounting for document length."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avgdl, self.k1, self.b = self.lengths.mean(), k1, b
        df = Counter(term for d in self.docs for term in d)
        n = len(texts)
        self.idf = {t: np.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def rank(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = np.zeros(len(self.docs))
        for term in set(tokenize(query)):
            if term not in self.idf:
                continue
            tf = np.array([d.get(term, 0) for d in self.docs], dtype=float)
            scores += (
                self.idf[term]
                * tf
                * (self.k1 + 1)
                / (tf + self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl))
            )
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


class HybridRetriever:
    """Reciprocal Rank Fusion: score = sum over retrievers of 1 / (rrf_k + rank)."""

    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever, rrf_k: int = 60, depth: int = 20):
        self.dense, self.sparse, self.rrf_k, self.depth = dense, sparse, rrf_k, depth

    def rank(self, query: str, k: int) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in (self.dense.rank(query, self.depth), self.sparse.rank(query, self.depth)):
            for pos, (i, _) in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + pos + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]
