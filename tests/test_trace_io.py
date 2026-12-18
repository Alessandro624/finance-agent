import pytest

from eval.run_eval import runtime_identity
from eval.trace_io import read_trace

ROW = b'{"qid":"q1","exp":"harness","seed":0}'


def test_resume(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_bytes(ROW)
    assert len(read_trace(path, resume=True)) == 1
    assert path.read_bytes() == ROW + b"\n"
    partial = b'{"answer":"\xc3'
    path.write_bytes(ROW + b"\n" + partial)
    with pytest.warns(UserWarning):
        assert len(read_trace(path, resume=True)) == 1
    assert next(tmp_path.glob("*.bak")).read_bytes() == partial
    assert path.read_bytes() == ROW + b"\n"
    for broken in [b"bad\n" + ROW, ROW + b"\nbad\n"]:
        path.write_bytes(broken)
        with pytest.raises(ValueError):
            read_trace(path, resume=True)
        assert path.read_bytes() == broken


def test_runtime_identity(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *a, **kw: BytesIO(b'{"models":[{"name":"test:latest","digest":"abc"}]}'),
    )
    model = SimpleNamespace(host="http://localhost", model_id="test")
    monkeypatch.setenv("FINANCE_KB_RETRIEVER", "hybrid")
    first = runtime_identity(model)
    assert first["revision"] == "abc" and first["packages"]["pandas"]
    monkeypatch.setenv("FINANCE_KB_RETRIEVER", "bm25")
    assert runtime_identity(model) != first
    hf = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(_commit_hash="xyz")))
    assert runtime_identity(hf)["revision"] == "xyz"


def test_rebuild_csv_after_interruption(tmp_path):
    import pandas as pd

    from eval.run_eval import rebuild_csv

    trace = tmp_path / "test.jsonl"
    csv = tmp_path / "test.csv"
    trace.write_bytes(ROW + b'\n{"qid":')
    csv.write_text("stale")
    with pytest.warns(UserWarning):
        rebuild_csv(trace, csv)
    with trace.open("ab") as stream:
        stream.write(ROW.replace(b"q1", b"q2") + b"\n")
    rebuild_csv(trace, csv)
    assert list(pd.read_csv(csv)["qid"]) == ["q1", "q2"]
