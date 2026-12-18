from src.agent import Agent
from src.guardrails import auto_confirm


class MCP:
    def tools_for_chat_template(self):
        return []

    def call(self, name, args):
        assert name == "get_user_profile"
        return {}


def test_new_confirmation_tools():
    agent = Agent(None, MCP(), 4, use_memory=True, use_skills=False, confirm=auto_confirm(False))

    for name in ("ingest_file", "remember"):
        result, ok = agent._execute(name, {"note": "sample"} if name == "remember" else {})
        assert not ok and "did NOT confirm" in result["error"]


def test_local_tools_disabled_or_malformed(tmp_path):
    for options in (dict(use_tools=False), dict(use_memory=False, use_skills=False)):
        agent = Agent(None, MCP(), 4, memory_dir=tmp_path, **options)

        for name, args in [
            ("remember", {"note": "sample"}),
            ("load_skill", {"name": "monthly-report"}),
            ("monthly-report", {}),
        ]:
            result, ok = agent._execute(name, args)
            assert not ok and "disabled" in result["error"]

    agent = Agent(None, MCP(), 4, memory_dir=tmp_path)
    for name, args in [
        ("remember", {}),
        ("remember", {"note": None}),
        ("remember", {"note": " "}),
        ("load_skill", {}),
        ("load_skill", {"name": []}),
        ("load_skill", {"name": "unknown"}),
    ]:
        result, ok = agent._execute(name, args)
        assert not ok and "error" in result

    assert not list(tmp_path.iterdir())
