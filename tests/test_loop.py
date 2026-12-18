from src.agent import Agent
from src.guardrails import auto_confirm
from src.llm import Generation


class Model:
    def complete(self, *args, **kwargs):
        return Generation("", [{"name": "add_transaction", "arguments": {"amount": 5}}], [])


class MCP:
    writes = 0

    def tools_for_chat_template(self):
        return []

    def call(self, name, args):
        if name == "add_transaction":
            self.writes += 1
        return {}


def test_write_not_repeated():
    mcp = MCP()
    result = Agent(Model(), mcp, 4, use_memory=False, use_skills=False, confirm=auto_confirm(True)).chat(
        "Add expense"
    )
    assert result.stopped == "loop" and mcp.writes == 1
