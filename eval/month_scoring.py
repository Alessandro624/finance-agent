"""Conservative text-only scoring of month comparisons, independent of tool traces."""

import calendar
import re

_NAMES = {name.lower(): i for i, name in enumerate(calendar.month_name) if i}
_PATTERN = re.compile(r"\b(?:(\d{4})-(0[1-9]|1[0-2])|(" + "|".join(_NAMES) + r")\s+(\d{4}))\b", re.I)


def months(text):
    return [
        (f"{m[1]}-{m[2]}" if m[1] else f"{m[4]}-{_NAMES[m[3].lower()]:02d}", m.start(), m.end())
        for m in _PATTERN.finditer(text)
    ]


def score_month(expected, other, answer):
    target, rival = months(expected)[0][0], months(other)[0][0]
    found = months(answer)

    if "?" in answer or not found or any(m[0] not in {target, rival} for m in found):
        return False

    if re.search(
        r"\b(?:not|never|neither|equal|same|tie|maybe|uncertain|cannot|could not|if)\b", answer, re.I
    ):
        return False

    if {m[0] for m in found} == {target}:
        start, end = found[0][1:]
        context = (answer[:start] + " " + answer[end:]).strip(" .*_\n")
        if not context:
            return True
        if re.search(r"\b(?:less|lower|least|smaller|nothing|no|couldn't|wasn't)\b", context, re.I):
            return False
        return bool(
            re.search(r"\b(?:higher|highest|more|most|greater|larger)\b", context, re.I)
            and re.search(r"\b(?:spend|spent|spending|expenses|month|net|total)\b", context, re.I)
        )

    if len(found) != 2:
        return False

    first, second = found
    between = answer[first[2] : second[1]]
    higher = bool(re.search(r"\b(?:more|higher|greater|larger)\b[^.!?]*\bthan\b", between, re.I))
    lower = bool(re.search(r"\b(?:less|lower|smaller)\b[^.!?]*\bthan\b", between, re.I))

    return (higher and not lower and first[0] == target) or (lower and not higher and second[0] == target)
