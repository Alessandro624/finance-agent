"""Chunking of the markdown knowledge base (Lab02 Part 2): fixed size, fixed size with overlap,
or by heading. Every chunk keeps its metadata (document, section) and starts with a line saying
where it comes from, which helps both the embedding and the citation."""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    doc: str
    section: str
    text: str
    sections: tuple[str, ...] = ()  # every section the chunk overlaps (fixed-size chunks)

    def covers(self, source: str) -> bool:
        doc, _, section = source.partition(" > ")
        return doc == self.doc and section in (self.sections or (self.section,))

    @property
    def source(self) -> str:
        return f"{self.doc} > {self.section}"


def _sections(md: str) -> tuple[str, list[tuple[str, str]]]:
    title = re.search(r"^# (.+)$", md, re.M)
    title = title.group(1).strip() if title else ""
    parts = re.split(r"^## (.+)$", md, flags=re.M)
    intro, rest = parts[0], parts[1:]
    sections = (
        [("Introduction", re.sub(r"^# .+$", "", intro, flags=re.M).strip())] if intro.strip("# \n") else []
    )
    sections += [(rest[i].strip(), rest[i + 1].strip()) for i in range(0, len(rest), 2)]
    return title, [(s, t) for s, t in sections if t]


def chunk_document(path: Path, strategy: str = "heading", size: int = 80, overlap: int = 20) -> list[Chunk]:
    """Split a Markdown document while retaining its source for citations and retrieval evaluation."""
    md = path.read_text(encoding="utf-8")
    title, sections = _sections(md)
    doc = path.name
    if strategy == "heading":
        return [Chunk(doc, sec, f"[{title} > {sec}]\n{text}") for sec, text in sections]

    # fixed size (in words), optionally with overlap; section = the one where the chunk starts
    words, owners = [], []
    for sec, text in sections:
        w = text.split()
        words += w
        owners += [sec] * len(w)
    step = size - (overlap if strategy == "overlap" else 0)
    chunks = []
    for start in range(0, max(1, len(words)), step):
        piece = words[start : start + size]
        if not piece:
            break
        spanned = tuple(dict.fromkeys(owners[start : start + size]))
        chunks.append(Chunk(doc, owners[start], f"[{title} > {owners[start]}]\n" + " ".join(piece), spanned))
        if start + size >= len(words):
            break
    return chunks


def chunk_corpus(kb_dir: Path, strategy: str = "heading", size: int = 80, overlap: int = 20) -> list[Chunk]:
    return [c for p in sorted(Path(kb_dir).glob("*.md")) for c in chunk_document(p, strategy, size, overlap)]
