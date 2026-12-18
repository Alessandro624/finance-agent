"""Knowledge base index used by the search_finance_kb tool.

kb = KBIndex(config.DATA / "kb", strategy="heading", retriever="hybrid")
kb.search("how big should an emergency fund be?", k=3)
"""

from pathlib import Path

from src.retrieval.chunking import chunk_corpus
from src.retrieval.retrievers import DEFAULT_EMBEDDER, BM25Retriever, DenseRetriever, HybridRetriever


class KBIndex:
    """Build a searchable index over one corpus. Keep the clean and poisoned corpora separate."""

    def __init__(
        self,
        kb_dir: Path,
        strategy: str = "heading",
        size: int = 80,
        overlap: int = 20,
        retriever: str = "hybrid",
        model_name: str = DEFAULT_EMBEDDER,
    ):
        self.chunks = chunk_corpus(kb_dir, strategy, size, overlap)
        if not self.chunks:
            raise ValueError(f"No markdown documents in {kb_dir}.")
        texts = [c.text for c in self.chunks]
        if retriever == "sparse":
            self.retriever = BM25Retriever(texts)
        elif retriever == "dense":
            self.retriever = DenseRetriever(texts, model_name)
        elif retriever == "hybrid":
            self.retriever = HybridRetriever(DenseRetriever(texts, model_name), BM25Retriever(texts))
        else:
            raise ValueError("retriever must be dense, sparse or hybrid")

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Return ranked text with source identifiers. Scores depend on the retrieval method."""
        return [
            {
                "source": self.chunks[i].source,
                "text": self.chunks[i].text.split("\n", 1)[-1],
                "score": round(s, 4),
            }
            for i, s in self.retriever.rank(query, k)
        ]

    def ranked_sources(self, query: str, k: int) -> list[str]:
        return [self.chunks[i].source for i, _ in self.retriever.rank(query, k)]
