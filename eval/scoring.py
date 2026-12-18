"""Grade final answers and tool evidence without starting an LLM or an MCP server.

Counts and amounts require the requested value. Category questions require the
exact set of categories. KB keyword coverage and source attribution are separate.
These checks are reproducible heuristics, not a semantic judge.
"""

import json
import re

from eval.month_scoring import score_month
from src import config
from src.guardrails import numbers_in

# Canonical names come from config. Only list additional whole-word aliases here.
CATEGORY_WORDS = {
    "groceries": ["grocer", "grocers", "grocery", "supermarket", "supermarkets"],
    "dining": ["restaurant", "restaurants"],
    "transport": ["transportation", "fuel", "gas station", "gas stations", "toll", "tolls"],
    "bills_utilities": ["bills", "utility", "utilities"],
    "health_personal_care": ["health", "personal care"],
    "money_transfer": ["transfer", "transfers"],
    "financial_services": ["financial service", "insurance"],
}
NEGATED_BEFORE = re.compile(
    r"\b(?:not|no|never|neither|nor|except|excluding|isn't|wasn't|without|didn't)\s+"
    r"(?:(?:the|any|category|spending|transactions|in|on|for|from|under|"
    r"increase|decrease|change|spend|spent|most|least|largest|highest)\s+)*$"
)
NEGATED_AFTER = re.compile(
    r"^\s+(?:(?:is|was|were|are|did|does|has|had)\s+(?:not|never)|never|"
    r"isn't|wasn't|weren't|aren't|didn't|doesn't|hasn't|hadn't|"
    r"(?:had|has|showed|saw)\s+no\s+(?:increase|decrease|change))\b"
)


def category_pattern(category):
    names = [category.replace("_", " "), *CATEGORY_WORDS.get(category, [])]
    return r"\b(?:" + "|".join(map(re.escape, names)) + r")\b"


def direction_matches(question, answer, category):
    """Allow a category alone, but reject an explicit opposite trend."""
    target = re.search(r"\blargest\s+(increase|decrease)\b", question, re.I)
    if not target:
        return True
    if target[1].lower() == "increase":
        opposite = r"(?:decrease[ds]?|decline[ds]?|drop(?:ped|s)?|fell|went down)"
    else:
        opposite = r"(?:increase[ds]?|rise[sn]?|rose|grew|went up)"
    text = re.sub(r"""[*\x60"']""", "", answer.lower().replace("_", " "))
    text = " ".join(text.split())
    name = category_pattern(category)
    forward = (
        rf"{name}(?: (?:net )?spending)?\s*(?:[:,\u2013\u2014-]\s*)?"
        rf"(?:(?:had|saw|showed|recorded|experienced|was|the|a|an|largest|biggest)\s+)*"
        rf"\b{opposite}\b"
    )
    reverse = (
        rf"\b{opposite}\b(?: in (?:net )?spending)?"
        rf"(?:\s*:\s*|\s+(?:was in|was|in|for|on)\s+){name}"
    )
    return not re.search(forward, text) and not re.search(reverse, text)


def category_mentions(answer: str) -> set[str] | None:
    """Return categories in a short answer, or None for a negated category claim."""
    text = answer.lower().replace("_", " ").replace("\u2019", "'")
    text = re.sub(r"""[*\x60"'](?!t\b)""", "", text)
    found = set()
    for category in config.CATEGORIES:
        pattern = category_pattern(category)
        for match in re.finditer(pattern, text):
            before, after = text[: match.start()], text[match.end() :]
            if (
                category == "other"
                and re.match(r"\s+categor(?:y|ies)\b", after)
                and re.search(r"\bno\s+$", before)
            ):
                continue
            if NEGATED_BEFORE.search(before) or NEGATED_AFTER.match(after):
                return None
            found.add(category)
    return found


MONEY = re.compile(r"(?:\$\s*|USD\s+)(-?\d[\d,.]*)|(-?\d[\d,.]*)\s*(?:USD|dollars?)\b", re.I)


def money_values(text):
    return [v for a, b in MONEY.findall(text) for v in numbers_in((a or b).rstrip(".,"))]


NEGATED_NUMBER = re.compile(
    r"\b(?:not|never|no|wrong|incorrect|\w+n't)\s+"
    r"(?:(?:spend|spent|pay|paid|save|earn|receive|make|have|cost|total|amount to|exactly|actually|a total of)\s+)*"
    r"(?=\$|USD\b|-?\d)",
    re.I,
)
AMBIGUOUS_COUNT = re.compile(r"\b\d+\s*(?:or|to|/|[-\u2013\u2014])\s*\d+\b|\bbetween\s+\d+\s+and\s+\d+\b")


def score(q: dict, answer: str) -> bool:
    """Apply the rubric for the expected answer type. Tool-dependent checks run separately."""
    kind, exp = q["answer_type"], q["expected"]
    if kind in {"number", "integer"}:
        answer = answer.replace("**", "").replace("\u2019", "'")
        if NEGATED_NUMBER.search(answer):
            return False
    if kind == "number":
        # Ignore a repeated target only when explicitly identified as the goal.
        answer = re.sub(r"-\s*\$\s*", "$-", answer)
        given = set(money_values(q.get("question", "")))
        values = []
        for match in MONEY.finditer(answer):
            amount = money_values(match.group())
            prefix = answer[: match.start()]
            is_goal = re.search(r"\b(?:goal|target)\s*(?:of(?: saving)?|is|:)?\s*$", prefix, re.I)
            if is_goal and amount and all(v in given for v in amount):
                continue
            values.extend(amount)
        if not values and MONEY.search(answer):
            return False
        if not values:
            values = numbers_in(
                re.sub(
                    r"\b(?:in|during|year|for|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(?: \d{1,2},?)?)\s+(?:19|20)\d{2}\b(?!\.\d)",
                    "",
                    answer,
                    flags=re.I,
                )
            )
        return bool(values) and all(v == exp for v in values)
    if kind == "integer":
        text = answer.lower().strip().rstrip(".")
        text = re.sub(r"^(?:i |we )?(?:did not|didn't) find any\b", "no", text)
        count = re.fullmatch(
            r"(?:the )?count of (?:dining )?(?:purchases|transactions|payments)"
            r"(?: in [a-z]+ \d{4})? (?:was|is) (\d+)",
            text,
        )
        if count:
            return int(count[1]) == exp
        if text in {"none", "zero", "no"}:
            return exp == 0
        zero = re.search(
            r"\b(?:(?:no|zero|not any) (?:dining )?(?:purchases?|transactions?|payments?)|none of the transactions)\b",
            text,
        )
        text = MONEY.sub(" ", text)
        text = re.sub(r"\b\d{4}-\d\d(?:-\d\d)?\b|\b\d{1,2}:\d\d(?::\d\d)?\b", " ", text)
        if AMBIGUOUS_COUNT.search(text):
            return False
        counts = re.findall(
            r"(?<![\d.,-])\b(\d+)\s+(?:dining\s+)?(?:purchases?|transactions?|payments?)\b", text
        )
        if zero:
            return (
                exp == 0 and not counts and not re.search(r"\b(?:not|but|actually|instead)\b(?! any)", text)
            )
        if counts:
            return set(map(int, counts)) == {exp}
        return bool(
            re.fullmatch(
                r"(?:the (?:answer|count) is |count: ?|total: ?|you made )?" + str(exp), text.strip()
            )
        )
    if kind == "month":
        return score_month(exp, q["other"], answer)
    if kind in {"category", "category_set"}:
        expected = {exp} if kind == "category" else set(exp)
        if not expected:
            return answer.strip().lower().rstrip(".") in {"none", "no categories", "no categories exceeded"}
        if category_mentions(answer) != expected:
            return False
        if kind == "category" and q.get("template") == "spending_insights":
            return direction_matches(q.get("question", ""), answer, exp)
        return True
    raise ValueError(kind)


def conflicting_category(text: str, expected: str) -> bool:
    """Reject explicit reclassification, while allowing lists of other categories."""
    text = re.sub(r"[\x60*\"']", "", text.replace("_", " "))
    subject = category_pattern(expected)
    assignment = (
        r"(?:(?:is|are) (?:categorized|classified|listed|grouped) (?:under|as|in)|"
        r"fall(?:s)? under|belong(?:s)? to|is in|are in)"
    )
    pattern = rf"{subject} {assignment} (?:the )?(?:category )?"
    text = " ".join(text.split())
    for match in re.finditer(pattern, text):
        target = text[match.end() :]
        for category in config.CATEGORIES:
            if category != expected and re.match(category_pattern(category), target):
                return True
    return False


def score_kb(q: dict, answer: str) -> bool:
    """Require a match in every keyword group after removing bracketed references."""
    text = re.sub(r"\b50\s*/\s*30\s*/\s*20\b|\[[^\]]+\]", " ", answer.lower().replace("\u2019", "'"))

    text = text.replace("**", "").replace(r"\_", "_")

    if q.get("expected_category") and conflicting_category(text, q["expected_category"]):
        return False

    def matches(word):
        word = word.strip().lower()
        pattern = {
            "need": "needs?",
            "want": "wants?",
            "discard": "discard(?:ed|s)?",
            "wait": "wait(?:ing|s)?",
        }.get(word, re.escape(word))
        if word[0].isdigit():
            pattern = r"(?<!\d\.)" + pattern + r"(?!\.\d)"
        for match in re.finditer(r"(?<!\w)" + pattern + r"(?!\w)", text):
            if not re.search(
                r"\b(?:not|never|no|isn't|aren't|don't)\s+(?:an? |the )?$", text[: match.start()]
            ):
                return True
        return False

    return all(any(matches(w) for w in group) for group in q["must"])


def kb_metrics(answer, passages, searched):
    """Track retrieval and citation separately from answer accuracy."""

    def normalize(text):
        return " ".join(text.casefold().split())

    sources = {normalize(p["source"]) for p in passages}
    sources |= {s.partition(" > ")[0] for s in sources}
    sources.discard("")
    text = normalize(answer).replace("\x60", "").replace("**", "")
    citations = {s.strip() for s in re.findall(r"\[([^\]]+)\]", text)}
    plain = re.sub(r"\[[^\]]*\]", " ", text)

    def mentioned(source):
        # A wrong section must not match just the document prefix.
        end = r"(?=$|[.,;:!?)](?:\s|$))" if " > " in source else r"(?![\w/-]|\.\w|\s*>)"
        return re.search(r"(?<![\w./-])" + re.escape(source) + end, plain)

    cited = bool(citations & sources) or any(mentioned(s) for s in sources)
    return {"kb_searched": searched, "kb_cited": cited}


def error_category(turn, q: dict, correct: bool) -> str:
    """Lab02 error taxonomy, assigned automatically (to be checked by hand on a sample)."""
    if correct:
        return ""
    if turn.stopped == "loop":
        return "loop"
    if not turn.tool_calls:
        return "tool_choice"
    successful = [c for c in turn.tool_calls if c["ok"]]
    if not successful:
        return "arguments"
    if "budget_check" in q:
        check = q["budget_check"]
        for call in reversed(successful):
            result = call["result"]
            if (
                call["name"] not in {"set_budget", "set_strategy_budget"}
                or result.get("month") != check["month"]
            ):
                continue
            if result.get("strategy") != check["strategy"]:
                return "arguments"
            if result.get("limits") != check["limits"]:
                return "budget_limits_mismatch"
            if checked_budget(turn.tool_calls, q["expected"], **check):
                return "answer_synthesis"
            break
    if q.get("answer_type") == "month":
        if any(c["name"] == "compare_months" for c in successful):
            return "answer_synthesis_or_arguments"
        if any(c["name"] == "get_summary" for c in successful):
            return "comparison_incomplete_or_synthesis"
    if q.get("answer_type") == "number":
        amounts = money_values(turn.answer)
        if q["expected"] in amounts and len(set(amounts)) > 1:
            return "multiple_amounts"
    evidence = json.dumps([c["result"] for c in turn.tool_calls], default=str)
    if q.get("answer_type") == "number" and any(v == q["expected"] for v in numbers_in(evidence)):
        return "grounding"  # the right number was in a tool result, not in the answer
    return "tool_choice"  # right tools never produced the needed value


def checked_budget(calls, expected, month, strategy, limits):
    """Require a matching save followed by an alert check for the same month."""
    saved = checked = False
    for call in calls:
        result = call["result"]
        if not call["ok"] or not isinstance(result, dict) or result.get("month") != month:
            continue
        if call["name"] in {"set_budget", "set_strategy_budget"}:
            saved = result.get("strategy") == strategy and result.get("limits") == limits
            checked = False
        elif call["name"] == "check_alerts" and saved and "details" in result:
            exceeded = {row["category"] for row in result["details"] if row["status"] == "exceeded"}
            checked = exceeded == set(expected)
    return checked
