"""Synchronous MCP client used by the harness.

Starts the finance MCP server as a subprocess (stdio transport), lists its tools, converts them
to the JSON schema format expected by chat templates, and executes tool calls.

The MCP SDK is async; the client runs its own event loop in a background thread, so it can be
used from plain scripts and from Jupyter/Colab (which already has a running loop).

    with FinanceMCP(user=1971) as client:
        tools = client.tools_for_chat_template()
        print(client.call("get_summary", {"start": "2019-09-01", "end": "2019-09-30"}))
"""

import asyncio
import copy
import json
import os
import re
import sys
import tempfile
import threading
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
_ARG_LINE = re.compile(r"^\s{4,}(\w+):\s*(.+)$")


def split_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """'Summary...\\n\\nArgs:\\n    x: text' -> ('Summary...', {'x': 'text'})"""
    head, _, args = (doc or "").partition("Args:")
    params = {m.group(1): m.group(2).strip() for m in map(_ARG_LINE.match, args.splitlines()) if m}
    return " ".join(head.split()), params


def simplify_schema(schema: dict, param_docs: dict[str, str]) -> dict:
    """Make the pydantic schema easier for a small model: no titles, no anyOf-with-null,
    and the docstring of each argument as its description."""
    schema = copy.deepcopy(schema)
    props = {}
    for name, prop in schema.get("properties", {}).items():
        prop.pop("title", None)
        variants = [v for v in prop.pop("anyOf", []) if v.get("type") != "null"]
        if variants:
            prop.update(variants[0])  # Optional[X] -> X (it is simply not required)
        if prop.get("default", "x") is None:
            prop.pop("default")
        if name in param_docs:
            prop["description"] = param_docs[name]
        props[name] = prop
    return {"type": "object", "properties": props, "required": schema.get("required", [])}


def _server_errlog():
    """Where the server subprocess writes its stderr. Jupyter replaces sys.stderr with a
    stream that has no file descriptor, which subprocess cannot use: fall back to a log file."""
    try:
        sys.stderr.fileno()
        return sys.stderr
    except Exception:
        return open(Path(tempfile.gettempdir()) / "finance_mcp_server.log", "a", encoding="utf-8")


class FinanceMCP:
    def __init__(self, user: int | str, db_dir: str | Path | None = None, kb_dir: str | Path | None = None):
        env = {**os.environ, "FINANCE_USER": str(user), "PYTHONPATH": str(ROOT)}
        if db_dir:
            env["FINANCE_DB_DIR"] = str(db_dir)
        if kb_dir:
            env["FINANCE_KB_DIR"] = str(kb_dir)
        self._params = StdioServerParameters(
            command=sys.executable, args=["-m", "src.mcp_server"], env=env, cwd=str(ROOT)
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._session: ClientSession | None = None
        self._error: BaseException | None = None
        self.tools: list = []
        self.timed_out = False

    # ------------------------------------------------------------------ lifecycle
    async def _main(self):
        self._stop = asyncio.Event()
        errlog = _server_errlog()
        try:
            async with stdio_client(self._params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self.tools = (await session.list_tools()).tools
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as e:  # surface start-up errors to the caller
            self._error = e
            self._ready.set()
        finally:
            if errlog is not sys.stderr:
                errlog.close()

    def _run(self):
        try:
            self._task = self._loop.create_task(self._main())
            self._loop.run_until_complete(self._task)
        except BaseException as exc:
            self._error = exc
            self._ready.set()
        finally:
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.close()

    def start(self, timeout: float = 180) -> "FinanceMCP":
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            self.timed_out = True
            self.close()
            raise TimeoutError(f"MCP server did not start within {timeout:g} s.")
        if self._error:
            self.close()
            raise RuntimeError(f"MCP server failed to start: {self._error!r}") from self._error
        return self

    def close(self):
        if self._thread.ident is None:
            self._loop.close()
            return

        def stop():
            if self._session is None:
                self._task.cancel()  # initialization has not reached the stop event
            else:
                self._stop.set()

        if self._thread.is_alive() and (not self._ready.is_set() or self._session is not None):
            try:
                self._loop.call_soon_threadsafe(stop)
            except RuntimeError:
                if not self._loop.is_closed():
                    raise
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            raise TimeoutError("MCP server did not shut down within 10 s.")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ tools
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    def tools_for_chat_template(self, only: list[str] | None = None) -> list[dict]:
        """Tool definitions in the OpenAI/HF format: {"type": "function", "function": {...}}."""
        out = []
        for t in self.tools:
            if only and t.name not in only:
                continue
            summary, param_docs = split_docstring(t.description)
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": summary,
                        "parameters": simplify_schema(t.inputSchema, param_docs),
                    },
                }
            )
        return out

    def call(self, name: str, arguments: dict | None = None, timeout: float = 120) -> dict | list:
        """Execute a tool and return its result as Python data ({'error': ...} on failure)."""
        if self._session is None or not self._thread.is_alive():
            raise RuntimeError("MCP client is not running.")
        if name not in self.tool_names():
            return {"error": f"Unknown tool '{name}'. Available tools: {self.tool_names()}"}
        fut = asyncio.run_coroutine_threadsafe(self._session.call_tool(name, arguments or {}), self._loop)
        try:
            result = fut.result(timeout=timeout)
        except TimeoutError:
            self.timed_out = True
            fut.cancel()
            return {"error": f"Tool '{name}' did not answer within {timeout:.0f} s."}
        text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
        if result.isError:
            # pydantic validation errors etc.: keep them short and actionable for the model
            lines = [ln.strip() for ln in text.splitlines() if ln.strip() and "errors.pydantic" not in ln]
            return {
                "error": " | ".join(lines[:4]) if lines else "tool failed",
                "hint": f"Check the arguments of '{name}' against its schema.",
            }
        if result.structuredContent is not None:
            data = result.structuredContent
            return data["result"] if set(data) == {"result"} else data
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"result": text}
