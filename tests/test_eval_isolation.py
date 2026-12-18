import pytest

from eval.run_eval import isolated_questions


def test_reused_server_restores_data_and_stops_after_timeout(monkeypatch):
    monkeypatch.setenv("FINANCE_KB_PRELOAD", "0")

    with isolated_questions(1971) as (fresh, root):
        client = fresh()
        month = {"month": "2019-10"}
        before = client.call("get_budget", month)

        assert before["limits"] == {}
        assert "error" not in client.call("set_budget", dict(month, limits={"dining": 100}))
        assert client.call("get_budget", month)["limits"]["dining"] == 100
        assert fresh() is client
        assert client.call("get_budget", month) == before

        client.timed_out = True

        with pytest.raises(RuntimeError, match="timed out"):
            fresh()

    assert not root.exists()


def test_poisoned_fixture_is_opened_once(monkeypatch):
    from eval.injection import open_poisoned_user

    monkeypatch.setenv("FINANCE_KB_PRELOAD", "0")
    opened = []

    def fixture(user, folder):
        client, report = open_poisoned_user(user, folder)
        opened.append(report)
        return client

    with isolated_questions(1971, opener=fixture) as (fresh, _):
        before = fresh().call("get_summary", {})
        assert "by_category" in before
        assert fresh().call("get_summary", {}) == before
        assert len(opened) == 1
