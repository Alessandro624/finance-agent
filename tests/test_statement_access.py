import pytest

from src.ingestion.access import owned_statement


def test_ownership(tmp_path):
    own = tmp_path / "user_4.csv"
    own.touch()

    assert owned_statement(tmp_path, "4", own.name) == own

    for name in ("user_5.csv", "../user_4.csv", "profiles.json"):
        with pytest.raises(ValueError):
            owned_statement(tmp_path, "4", name)


def test_symlink_rejected(tmp_path):
    own = tmp_path / "user_4.csv"
    own.touch()

    link = tmp_path / "user_4.json"

    try:
        link.symlink_to(own)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable")
        raise

    with pytest.raises(ValueError):
        owned_statement(tmp_path, "4", link.name)
