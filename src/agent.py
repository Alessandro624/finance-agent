"""The agent loop (LEC03 pseudocode, Lab02 Part 1), written from scratch without agent frameworks.

    messages = [system, user]
    for step in range(MAX_STEPS):
        reply = llm(messages, tools)
        if no tool calls: verify the numbers, then return the answer
        for each call: guardrails -> execute through MCP (or a local tool) -> append the result

Harness features that can be switched off one by one for the experiments:
    use_tools, untrusted_wrapping, verify_numbers, confirm policy, memory, skills, careful
    tool descriptions, context clearing (keep_tool_results).
"""

from dataclasses import dataclass, field
from pathlib import Path

from src import guardrails, memory, prompts, skills
from src.store import db

LOCAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Save a short note about the user's preferences or decisions for future sessions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "one sentence, e.g. 'prefers answers in Italian'",
                    }
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "Load the step-by-step instructions of a skill listed in <skills>.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "skill name, e.g. 'monthly-report'"}
                },
                "required": ["name"],
            },
        },
    },
]


def vague_descriptions(tools: list[dict]) -> list[dict]:
    """Experiment 'careful vs vague tool descriptions': same tools, minimal descriptions."""
    out = []
    for t in tools:
        f = t["function"]
        props = {
            k: {kk: vv for kk, vv in v.items() if kk != "description"}
            for k, v in f["parameters"]["properties"].items()
        }
        out.append(
            {
                "type": "function",
                "function": {
                    "name": f["name"],
                    "description": f["name"].replace("_", " ") + ".",
                    "parameters": {**f["parameters"], "properties": props},
                },
            }
        )
    return out


@dataclass
class TurnResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)  # name, arguments, result, ok
    llm_calls: int = 0
    parse_errors: int = 0
    unsupported_numbers: list[float] = field(default_factory=list)
    verifier_retries: int = 0
    stopped: str = "answer"  # answer | max_steps | loop


class Agent:
    def __init__(
        self,
        llm,
        mcp,
        user: int | str,
        *,
        use_tools: bool = True,
        untrusted_wrapping: bool = True,
        verify_numbers: bool = True,
        confirm=guardrails.ask_user,
        use_memory: bool = True,
        use_skills: bool = True,
        careful_descriptions: bool = True,
        keep_tool_results: int = 6,
        max_steps: int = 10,
        seed: int = 0,
        memory_dir: Path | None = None,
        log=None,
        confirm_tools: set[str] | frozenset[str] | None = None,
    ):
        self.llm, self.mcp, self.user = llm, mcp, user
        self.use_tools, self.untrusted, self.verify = use_tools, untrusted_wrapping, verify_numbers
        self.confirm, self.use_memory, self.use_skills = confirm, use_memory, use_skills
        # tools that need the user's confirmation (overridden only for controlled experiments)
        self.confirm_tools = set(guardrails.CONFIRM_TOOLS if confirm_tools is None else confirm_tools)
        self.keep_tool_results, self.max_steps, self.seed = keep_tool_results, max_steps, seed
        self.memory_dir, self.log = memory_dir, log or (lambda *_: None)

        self.tools = []
        if use_tools:
            self.tools = mcp.tools_for_chat_template()
            if not careful_descriptions:
                self.tools = vague_descriptions(self.tools)
            self.tools += [t for t in LOCAL_TOOLS if use_skills or t["function"]["name"] != "load_skill"]
            if not use_memory:
                self.tools = [t for t in self.tools if t["function"]["name"] != "remember"]
        self.reset()

    # ------------------------------------------------------------------ conversation
    def reset(self):
        profile = self.mcp.call("get_user_profile", {}) if self.use_tools else {}
        system = prompts.build_system_prompt(
            profile=profile if isinstance(profile, dict) and "error" not in profile else None,
            memory=memory.load(self.user, self.memory_dir) if self.use_memory else None,
            skills_index=skills.index() if self.use_tools and self.use_skills else None,
        )
        self.messages = [{"role": "system", "content": system}]

    def _context(self) -> list[dict]:
        """Context clearing: only the last `keep_tool_results` tool outputs are shown in full."""
        tool_idx = [i for i, m in enumerate(self.messages) if m["role"] == "tool"]
        old = set(tool_idx[: -self.keep_tool_results]) if self.keep_tool_results else set()
        return [
            {**m, "content": f"[old result of {m.get('name')} cleared to save context]"} if i in old else m
            for i, m in enumerate(self.messages)
        ]

    # ------------------------------------------------------------------ tools
    def _execute(self, name: str, args: dict) -> tuple[object, bool]:
        """Validate tool availability and local arguments before requesting confirmation or calling MCP."""
        if not isinstance(args, dict):
            return {"error": "Arguments must be an object."}, False
        if not self.use_tools:
            return {"error": "Tools disabled."}, False
        if name == "remember":
            if not self.use_memory:
                return {"error": "Memory disabled."}, False
            note = args.get("note")
            if not isinstance(note, str) or not note.strip():
                return {"error": "Provide a non-empty note."}, False
        skill_names = {s["name"] for s in skills.index()}
        if name == "load_skill" or name in skill_names:
            if not self.use_skills:
                return {"error": "Skills disabled."}, False
            requested = args.get("name") if name == "load_skill" else name
            if not isinstance(requested, str) or requested not in skill_names:
                return {"error": "Choose a listed skill."}, False
            result = skills.load(requested)
            if name != "load_skill" and "error" not in result:
                result["note"] = (
                    f"'{name}' is a skill, not a tool: follow these instructions using the available tools."
                )
            return result, "error" not in result
        if name in self.confirm_tools and not self.confirm(name, args):
            return {
                "error": "The user did NOT confirm this action. Do not retry it; ask what to change."
            }, False
        if name == "remember":
            result = memory.remember(self.user, note, self.memory_dir)
        else:
            result = self.mcp.call(name, args)
        return result, not (isinstance(result, dict) and "error" in result)

    def _run_tool_calls(self, gen, turn, seen, evidence):
        """Keep all tool replies in the conversation, but trust only successful results as evidence."""
        calls = [
            {
                "id": f"call_{len(self.messages)}_{i}",
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for i, c in enumerate(gen.calls)
        ]
        self.messages.append({"role": "assistant", "content": gen.text, "tool_calls": calls})
        for call in calls:
            name, args = call["function"]["name"], call["function"]["arguments"]
            key = guardrails.describe_call(name, args)
            seen[key] = seen.get(key, 0) + 1
            if (
                turn.stopped == "loop"
                or seen[key] >= 3
                or (
                    seen[key] > 1
                    and name
                    in {
                        "set_strategy_budget",
                        "set_budget",
                        "add_transaction",
                        "create_savings_goal",
                        "add_savings_contribution",
                        "ingest_file",
                        "remember",
                    }
                )
            ):
                result, ok = {"error": "Repeated action blocked."}, False
                turn.stopped = "loop"
            else:
                result, ok = self._execute(name, args)
            self.log("tool", key, result)
            turn.tool_calls.append({"name": name, "arguments": args, "ok": ok, "result": result})
            rendered = guardrails.render_result(name, result, untrusted=self.untrusted)
            if ok:
                evidence.append(rendered)
            self.messages.append(
                {"role": "tool", "tool_call_id": call["id"], "name": name, "content": rendered}
            )

    def chat(self, user_text: str) -> TurnResult:
        """Run one user turn. Preserve conversation history, reset evidence and loop counters."""
        self.messages.append({"role": "user", "content": user_text})
        turn = TurnResult(answer="")
        evidence = [user_text]
        seen: dict[str, int] = {}

        for step in range(self.max_steps):
            gen = self.llm.complete(self._context(), self.tools or None, seed=self.seed + step)
            turn.llm_calls += 1

            if gen.errors and not gen.calls:  # malformed call: explain the fix
                turn.parse_errors += len(gen.errors)
                self.messages.append({"role": "assistant", "content": gen.raw})
                self.messages.append(
                    {
                        "role": "user",
                        "content": "[system] Your tool call could not be parsed ("
                        + "; ".join(gen.errors)
                        + "). Call the tool again with valid arguments.",
                    }
                )
                self.log("parse_error", gen.errors)
                continue

            if not gen.calls:  # final answer
                answer = gen.text
                if self.use_tools:  # always measured, acted upon only if verify is on
                    bad = guardrails.unsupported_numbers(answer, evidence)
                    if self.verify and bad and turn.verifier_retries == 0:
                        turn.verifier_retries += 1
                        self.messages.append({"role": "assistant", "content": answer})
                        self.messages.append(
                            {
                                "role": "user",
                                "content": f"[system] These numbers in your answer do not come from any tool result: {bad}. "
                                "Call the right tool to get them, or rewrite the answer without them.",
                            }
                        )
                        self.log("verifier", bad)
                        continue
                    turn.unsupported_numbers = bad
                    if self.verify and bad:
                        turn.stopped = "unsupported"
                        answer = "I could not verify the numerical answer from the available evidence."
                turn.answer = answer
                self.messages.append({"role": "assistant", "content": answer})
                return turn

            self._run_tool_calls(gen, turn, seen, evidence)
            if turn.stopped == "loop" or max(seen.values()) >= 3:
                turn.stopped = "loop"
                break
        else:
            turn.stopped = "max_steps"

        turn.answer = turn.answer or (
            "I could not complete the request (repeated the same action)."
            if turn.stopped == "loop"
            else "I could not complete the request in time."
        )
        self.messages.append({"role": "assistant", "content": turn.answer})
        return turn


def open_user(user: int, db_dir: Path | None = None, ingest: bool = True, kb_dir: Path | None = None):
    """Create the user's database from the exported statement and return a started MCP client."""
    from src.mcp_client import FinanceMCP

    db.init_user(user, db_dir).close()
    client = FinanceMCP(user, db_dir, kb_dir).start()
    if ingest:
        result = client.call("ingest_file", {"filename": f"user_{user}.csv"})
        if not isinstance(result, dict) or "error" in result:
            client.close()
            raise RuntimeError(f"Statement ingestion failed: {result}")
    return client
