from src.agent import Agent
from src.guardrails import auto_confirm


class MCP:
    def tools_for_chat_template(self):
        return []

    def call(self, name, args):
        assert name == "get_user_profile"
        return {}


def test_new_confirmation_tools():
    agent = Agent(None, MCP(), 4, use_memory=False, use_skills=False, confirm=auto_confirm(False))

    for name in ("ingest_file", "remember"):
        result, ok = agent._execute(name, {})
        assert not ok and "did NOT confirm" in result["error"]
