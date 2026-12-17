"""Model wrapper: loading, generation, and parsing of tool calls.

Messages use the OpenAI chat format (assistant `tool_calls` + `role: "tool"` results), which the
chat templates of Gemma 4, Qwen 3, Granite... all understand. Only the way the model WRITES a
tool call differs between families, so each family has its own parser:

    gemma : <|tool_call>call:get_summary{start:<|"|>2019-09-01<|"|>,n:5}<tool_call|>
    qwen  : <tool_call>{"name": "get_summary", "arguments": {"start": "2019-09-01"}}</tool_call>
    json  : fallback, a bare {"name": ..., "arguments": ...} object anywhere in the text
"""

import json
import re

GEMMA_CALL = re.compile(r"<\|tool_call>call:([\w\-.]+)\{(.*?)\}<tool_call\|>", re.DOTALL)
QWEN_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
SPECIAL = re.compile(r"<\|?/?[\w\"]+\|?>|<\|[^>]*>|<[^>]*\|>")  # <turn|>, <|tool_call>, <eos>, ...
THINKING = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)
STR = '<|"|>'


class ToolCallParseError(ValueError):
    pass


# ----------------------------------------------------------------------------- Gemma DSL parser
class _GemmaArgs:
    """Recursive-descent parser for Gemma 4 call arguments: bare keys, <|"|>strings<|"|>,
    numbers, true/false/null, nested {objects} and [lists]."""

    def __init__(self, text: str):
        self.s, self.i = text, 0

    def parse_object_body(self, end: str | None = None) -> dict:
        out = {}
        while True:
            self._ws()
            if self.i >= len(self.s) or (end and self.s.startswith(end, self.i)):
                return out
            key = self._string() if self.s.startswith(STR, self.i) else self._until(":")
            self._expect(":")
            out[key.strip()] = self._value()
            self._ws()
            if self.s.startswith(",", self.i):
                self.i += 1

    def _value(self):
        self._ws()
        if self.s.startswith(STR, self.i):
            return self._string()
        if self.s.startswith("{", self.i):
            self.i += 1
            obj = self.parse_object_body("}")
            self._expect("}")
            return obj
        if self.s.startswith("[", self.i):
            self.i += 1
            items = []
            while True:
                self._ws()
                if self.s.startswith("]", self.i):
                    self.i += 1
                    return items
                items.append(self._value())
                self._ws()
                if self.s.startswith(",", self.i):
                    self.i += 1
        raw = self._until(",}]").strip()
        return _literal(raw)

    def _string(self) -> str:
        start = self.i + len(STR)
        end = self.s.find(STR, start)
        if end < 0:
            raise ToolCallParseError("unterminated string")
        self.i = end + len(STR)
        return self.s[start:end]

    def _until(self, stops: str) -> str:
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in stops:
            self.i += 1
        return self.s[start : self.i]

    def _expect(self, ch: str):
        self._ws()
        if not self.s.startswith(ch, self.i):
            raise ToolCallParseError(f"expected '{ch}' at position {self.i}")
        self.i += 1

    def _ws(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1


def _literal(raw: str):
    if raw in ("null", "None", ""):
        return None
    if raw in ("true", "false"):
        return raw == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw.strip("\"'")  # unquoted string: accept it as is


def parse_gemma(raw: str) -> tuple[list[dict], list[str]]:
    calls, errors = [], []
    for name, body in GEMMA_CALL.findall(raw):
        try:
            calls.append({"name": name, "arguments": _GemmaArgs(body).parse_object_body()})
        except ToolCallParseError as e:
            errors.append(f"call to '{name}': {e}")
    if not calls and "<|tool_call>" in raw and not errors:
        errors.append("a tool call was started but not closed with <tool_call|>")
    return calls, errors


# ----------------------------------------------------------------------------- JSON parsers
def _from_json(obj: dict) -> dict:
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        args = json.loads(args)
    return {"name": obj["name"], "arguments": args or {}}


def parse_qwen(raw: str) -> tuple[list[dict], list[str]]:
    calls, errors = [], []
    for body in QWEN_CALL.findall(raw):
        try:
            calls.append(_from_json(json.loads(body)))
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            errors.append(f"invalid JSON in tool call: {e}")
    return calls, errors


def parse_json_fallback(raw: str) -> tuple[list[dict], list[str]]:
    """Last resort for models that write the call as plain JSON (possibly in a ``` block)."""
    for m in re.finditer(r"\{[^{}]*\"name\"\s*:\s*\"[\w\-.]+\".*\}", raw, re.DOTALL):
        try:
            return [_from_json(json.loads(m.group(0)))], []
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return [], []


PARSERS = {"gemma": parse_gemma, "qwen": parse_qwen}


def family_of(model_id: str) -> str:
    m = model_id.lower()
    return "gemma" if "gemma" in m else "qwen" if "qwen" in m else "json"


def parse_tool_calls(raw: str, family: str) -> tuple[list[dict], list[str]]:
    """Normalize backend-specific tool syntax before the agent validates and executes calls."""
    calls, errors = PARSERS.get(family, parse_json_fallback)(raw)
    if not calls and not errors and family != "json":
        calls, errors = parse_json_fallback(raw)
    return calls, errors


def visible_text(raw: str) -> str:
    """The text the user should see: no thinking, no tool calls, no special tokens."""
    text = THINKING.sub("", raw)
    text = GEMMA_CALL.sub("", text)
    text = QWEN_CALL.sub("", text)
    return SPECIAL.sub("", text).strip()


# ----------------------------------------------------------------------------- backends
class Generation:
    """One model reply: visible text + tool calls (+ parse errors to send back to the model)."""

    def __init__(self, raw: str, calls: list[dict], errors: list[str]):
        self.raw, self.calls, self.errors = raw, calls, errors
        self.text = visible_text(raw)

    def __repr__(self):
        return f"Generation(text={self.text[:60]!r}, calls={self.calls}, errors={self.errors})"


class OllamaLLM:
    """Local backend through Ollama (used for the experiments on a laptop GPU).
    Ollama applies the chat template and returns structured tool calls; if a model writes the
    call as text instead, the same parsers used for Hugging Face models are applied."""

    def __init__(
        self,
        model_id: str = "gemma4:e4b",
        temperature: float = 0.3,
        num_ctx: int = 8192,
        max_new_tokens: int = 768,
        host: str = "http://localhost:11434",
    ):
        self.model_id, self.family = model_id, family_of(model_id)
        self.temperature, self.num_ctx, self.max_new_tokens, self.host = (
            temperature,
            num_ctx,
            max_new_tokens,
            host,
        )

    @staticmethod
    def _to_ollama(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [
                    {"function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                    for c in m["tool_calls"]
                ]
            if m["role"] == "tool":
                m = {"role": "tool", "content": m["content"], "tool_name": m.get("name", "")}
            out.append(m)
        return out

    def complete(self, messages: list[dict], tools: list[dict] | None = None, seed: int = 0) -> Generation:
        import urllib.request

        body = {
            "model": self.model_id,
            "messages": self._to_ollama(messages),
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "seed": seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_new_tokens,
            },
        }
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            msg = json.loads(r.read())["message"]
        raw = msg.get("content") or ""
        calls = [
            {"name": c["function"]["name"], "arguments": c["function"].get("arguments") or {}}
            for c in msg.get("tool_calls") or []
        ]
        errors = []
        if not calls and tools:
            calls, errors = parse_tool_calls(raw, self.family)
        return Generation(raw, calls, errors)


class LLM:
    """Hugging Face / Unsloth model with a chat template (GPU required, e.g. Colab T4).

    llm = LLM("unsloth/gemma-4-E4B-it")
    raw = llm.generate(messages, tools=tool_schemas, seed=0)
    """

    def __init__(
        self,
        model_id: str = "unsloth/gemma-4-E4B-it",
        max_seq_length: int = 8192,
        load_in_4bit: bool = True,
        temperature: float = 0.3,
        max_new_tokens: int = 768,
    ):
        from unsloth import FastModel  # imported here: the rest of the project runs without GPU

        self.model_id, self.family = model_id, family_of(model_id)
        self.temperature, self.max_new_tokens = temperature, max_new_tokens
        self.model, self.tokenizer = FastModel.from_pretrained(
            model_id, max_seq_length=max_seq_length, load_in_4bit=load_in_4bit
        )
        FastModel.for_inference(self.model)

    def prompt(self, messages: list[dict], tools: list[dict] | None = None) -> str:
        """The exact text the model receives (useful to inspect and to count tokens)."""
        return self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, enable_thinking=False, tokenize=False
        )

    def count_tokens(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        return len(tokenizer(text=self.prompt(messages, tools), add_special_tokens=False)["input_ids"])

    def generate(self, messages: list[dict], tools: list[dict] | None = None, seed: int = 0) -> str:
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        torch.manual_seed(seed)
        out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature or None,
        )
        # keep special tokens: they delimit the tool calls
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)

    def complete(self, messages: list[dict], tools: list[dict] | None = None, seed: int = 0) -> Generation:
        raw = self.generate(messages, tools, seed)
        calls, errors = parse_tool_calls(raw, self.family) if tools else ([], [])
        return Generation(raw, calls, errors)
