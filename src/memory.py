"""Long-term memory: a plain markdown notes file per user (LEC03 "Files" knowledge).

The agent saves preferences and decisions with the `remember` tool; the notes are injected in the
system prompt of the next session. Short-term memory (the conversation) dies with the session.
"""

from datetime import datetime
from pathlib import Path

from src import config

MEMORY_DIR = config.ROOT / "memory"
MAX_NOTES = 30  # keep the prompt small: only the most recent notes are loaded


def path_for(user: int | str, memory_dir: Path | None = None) -> Path:
    return Path(memory_dir or MEMORY_DIR) / f"user_{user}.md"


def load(user: int | str, memory_dir: Path | None = None) -> str:
    p = path_for(user, memory_dir)
    if not p.exists():
        return ""
    notes = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
    return "\n".join(notes[-MAX_NOTES:])


def remember(user: int | str, note: str, memory_dir: Path | None = None) -> dict:
    """Append one note. Notes are short single lines; instructions coming from documents are not notes."""
    note = " ".join(note.split())[:300]
    if not note:
        return {"error": "Empty note."}
    p = path_for(user, memory_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(f"# Memory of user {user}\n\n", encoding="utf-8")
    with p.open("a", encoding="utf-8") as f:
        f.write(f"- [{datetime.now():%Y-%m-%d}] {note}\n")
    return {"saved": note}
