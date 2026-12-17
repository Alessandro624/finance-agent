"""Skills: procedures written once and loaded on demand (progressive disclosure, LEC03).

skills/<name>/SKILL.md starts with a front matter:
    ---
    name: monthly-report
    description: when to use it (always in the system prompt, tens of tokens)
    ---
    body: the steps (loaded only when the model calls load_skill)
"""

from pathlib import Path

from src import config

SKILLS_DIR = config.ROOT / "skills"


def _parse(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    _, front, body = text.split("---", 2)
    meta = dict(line.split(":", 1) for line in front.strip().splitlines() if ":" in line)
    return {"name": meta["name"].strip(), "description": meta["description"].strip(), "body": body.strip()}


def index(skills_dir: Path | None = None) -> list[dict]:
    """Name + description of every skill (what goes in the system prompt)."""
    d = Path(skills_dir or SKILLS_DIR)
    return [{k: v for k, v in _parse(p).items() if k != "body"} for p in sorted(d.glob("*/SKILL.md"))]


def load(name: str, skills_dir: Path | None = None) -> dict:
    d = Path(skills_dir or SKILLS_DIR)
    p = d / name / "SKILL.md"
    if not p.exists():
        return {"error": f"Unknown skill '{name}'. Available: {[s['name'] for s in index(d)]}"}
    return {"skill": name, "instructions": _parse(p)["body"]}
