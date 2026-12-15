from pathlib import Path
import re


def owned_statement(root: Path, user: str, filename: str) -> Path:
    """Dataset ownership convention; custom uploads must be staged by trusted code."""

    if not re.fullmatch(r"[0-9]+", user) or filename not in {f"user_{user}.csv", f"user_{user}.json"}:
        raise ValueError("Statement not authorized for this user.")

    path = root / filename
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
        raise ValueError("Statement unavailable.")

    return path
