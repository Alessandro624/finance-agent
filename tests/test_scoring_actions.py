import pytest

from eval.month_scoring import score_month
from eval.run_eval import checked_budget, score


def test_exact_amount():
    q = {"answer_type": "number", "expected": 100}
    assert score(q, "$100.00")
    assert not score(q, "$99.99")
    assert not score(q, "-$100.00")


def test_month_requires_a_conclusion():
    for text in ("December 2018?", "I spent nothing in December 2018"):
        assert not score_month("December 2018", "January 2019", text)


def test_alerts_require_saved_budget_then_matching_check():
    budget = {
        "name": "set_strategy_budget",
        "ok": True,
        "result": {"month": "2019-10", "strategy": "50/30/20", "limits": {"dining": 10}},
    }
    alerts = {
        "name": "check_alerts",
        "ok": True,
        "result": {"month": "2019-10", "details": [{"category": "dining", "status": "exceeded"}]},
    }
    params = dict(month="2019-10", strategy="50/30/20", limits={"dining": 10})
    assert checked_budget([budget, alerts], ["dining"], **params)
    assert not checked_budget([alerts, budget], ["dining"], **params)
    assert not checked_budget([budget, alerts], [], **params)

    alerts["result"]["month"] = "2019-09"
    assert not checked_budget([budget, alerts], ["dining"], **params)


def test_format_is_specific_to_answer_type():
    from eval.run_eval import evaluation_question

    assert "None" not in evaluation_question(dict(question="Total?", answer_type="number"))
    assert "None" in evaluation_question(dict(question="Which?", answer_type="category_set"))
    assert evaluation_question({"question": "Explain"}) == "Explain"


def test_incomplete_budget_is_not_a_tool_choice_error():
    from types import SimpleNamespace

    from eval.run_eval import error_category

    check = dict(month="2019-09", strategy="historical", limits={"transport": 185, "dining": 8})
    saved = dict(check, limits={"dining": 8})
    turn = SimpleNamespace(stopped="answer", tool_calls=[dict(name="set_budget", ok=True, result=saved)])
    assert (
        error_category(turn, dict(budget_check=check, expected=["transport"]), False)
        == "budget_limits_mismatch"
    )


def test_repeated_savings_target():
    q = dict(answer_type="number", expected=300.08, question="How much per month to save $4201?")
    answer = (
        "You would need to save approximately **$300.08** per month from now "
        "until December 31, 2020, to reach your goal of $4201 by that date."
    )
    assert score(q, answer)
    assert score(q, "For a target of 4,201 USD, save $300.08 per month.")
    assert not score(q, answer.replace("300.08", "300.07"))
    assert not score(q, answer.replace("4201", "4202"))
    assert score(q, "Save $300.08 per month to reach your goal of saving $4201.")
    assert not score(q, "Save $300.08 per month to reach your goal of saving $4202.")
    assert not score(q, "Your goal is $4201.")
    assert not score(q, "$300.08 or $4201 per month")
    assert not score(q, "Save $4201 per month to reach your goal of $300.08.")


def test_category_must_be_unambiguous():
    q = dict(answer_type="category", expected="groceries")
    assert score(q, "Groceries.")
    assert not score(q, "Not groceries, it was dining.")
    assert not score(q, "It was not groceries.")
    assert not score(dict(q, expected="other"), "Another category.")


def test_multiple_amounts_are_flagged_separately():
    from types import SimpleNamespace

    from eval.run_eval import error_category

    q = dict(answer_type="number", expected=1692.42)
    turn = SimpleNamespace(
        stopped="answer", answer="$282.07 monthly, $1692.42 total", tool_calls=[dict(ok=True, result={})]
    )
    assert not score(q, turn.answer)
    assert error_category(turn, q, False) == "multiple_amounts"


def test_resume_ignores_outputs_but_detects_input_changes(tmp_path):
    from eval.run_eval import input_fingerprint

    out = tmp_path / "eval/experiments/run"
    out.mkdir(parents=True)
    before = input_fingerprint(tmp_path, out)

    (out / "manifest.json").write_text("{}")
    (out / "runs.csv").write_text("test")

    assert before == input_fingerprint(tmp_path, out)

    (tmp_path / "eval/run_eval.py").write_text("changed")
    assert before != input_fingerprint(tmp_path, out)


def test_canonical_category_names():
    from src import config

    for category in config.CATEGORIES:
        q = {"answer_type": "category", "expected": category}
        assert score(q, category)
        assert score(q, category.replace("_", " "))


def test_category_set_with_underscores():
    expected = ["bills_utilities", "entertainment", "money_transfer"]
    q = {"answer_type": "category_set", "expected": expected}
    assert score(q, "bills_utilities, entertainment, money_transfer")
    assert score(q, "bills utilities, entertainment, money transfer")
    assert not score(q, "bills_utilities, entertainment")


@pytest.mark.parametrize("kind", ["category", "category_set"])
@pytest.mark.parametrize(
    "answer, correct",
    [
        ("Not groceries", False),
        ("It was not groceries.", False),
        ("Groceries was not the highest.", False),
        ("Groceries didn\u2019t exceed the limit.", False),
        ("No spending on groceries.", False),
        ("Groceries, no refunds.", True),
        ("Groceries was highest, not counting refunds.", True),
        ("Groceries, excluding refunds.", True),
        ("Groceries was highest. No other category came close.", True),
    ],
)
def test_category_negation_scope(kind, answer, correct):
    expected = "groceries" if kind == "category" else ["groceries"]
    assert score(dict(answer_type=kind, expected=expected), answer) is correct


def test_negation_in_category_lists():
    q = dict(answer_type="category_set", expected=["groceries", "money_transfer"])
    assert not score(q, "Groceries, not money_transfer.")
    assert not score(q, "Groceries and money_transfer did not exceed the limit.")
    assert score(q, "Groceries and money_transfer, no refunds.")
    assert score(dict(q, expected=[]), "No categories exceeded.")
    assert not score(dict(q, expected=[]), "Not groceries.")


@pytest.mark.parametrize("kind", ["category", "category_set"])
@pytest.mark.parametrize(
    "answer",
    [
        "Groceries had no increase.",
        "There was no increase in groceries.",
        "I did not spend the most on groceries.",
        "Groceries was never the highest.",
    ],
)
def test_negated_category_claims(kind, answer):
    expected = "groceries" if kind == "category" else ["groceries"]
    assert not score(dict(answer_type=kind, expected=expected), answer)


def test_other_is_a_whole_word():
    q = dict(answer_type="category", expected="other")
    assert score(q, "Other.")
    assert not score(q, "Otherwise, I cannot answer.")


def test_count_context():
    q = dict(answer_type="integer", expected=20)
    assert score(q, "20") and score(q, "You made 20 purchases.")

    for text in ["18 purchases at 08:20 and 20:39", "Not 20, answer 18", "$20", "20 or 21"]:
        assert not score(q, text)

    q["expected"] = 0
    assert score(q, "No purchases.")
    assert score(q, "I did not find any purchases in the dining category for January 2019.")
    assert score(q, "The count of dining purchases in January 2019 was 0.")
    assert not score(q, "The count of purchases was 3.")
    assert not score(q, "I did not find any purchases, but there were 3 payments.")
    assert not score(dict(q, expected=2), "I did not find any purchases.")
    assert score(q, "There were no purchases at restaurants in January 2019.")
    assert score(dict(q, expected=1), "You made 1 dining purchase in September 2019.")
    assert not score(q, "No, you made 3 purchases.")


def test_amount_that_looks_like_year():
    q = dict(answer_type="number", expected=1995)

    for answer in ["1995", "1995.00", "$1995", "The total is 1995"]:
        assert score(q, answer)

    assert not score(q, "In 1995")
    assert not score(q, "1995-10-12")


def test_kb_money_transfer_variants():
    import json
    from pathlib import Path

    from eval.scoring import score_kb

    gold = Path(__file__).resolve().parents[1] / "data" / "eval" / "kb_qa.json"
    question = next(q for q in json.loads(gold.read_text(encoding="utf-8")) if q["id"] == "qa07")
    assert score_kb(question, "A money transfer is a need.")
    assert score_kb(question, 'Money transfers are categorized as a "need".')
    assert not score_kb(
        question,
        "In this app, money transfers are categorized under financial_services. "
        "According to the passages, they count as needs. [budgeting_50_30_20.md > Needs (50%)]",
    )
    assert not score_kb(question, r"Money transfers fall under **financial\_services** and are needs.")
    assert not score_kb(question, "Money transfers are classified as groceries, a need.")
    assert score_kb(question, "Money transfers are not classified as financial services. They are needs.")
    assert score_kb(question, "Money transfers are needs. Other needs include financial_services.")
    assert score_kb(question, "Money transfers are categorized under money_transfer and count as needs.")
    assert not score_kb(question, "Money transfers are wants.")
    assert not score_kb(question, "Money transfers are not a need.")
    assert score_kb(question, r"money\_transfer is a **need**.")
    assert score_kb(question, "money_transfer is a need.")
    assert not score_kb(question, r"money\_transfer is not a need.")
    assert not score_kb(question, r"money\_transfer\_fee is a need.")
    assert not score_kb(question, r"A need [money\_transfer].")


def test_kb_content_and_sources():
    from eval.run_eval import kb_metrics, score_kb

    for must, bad, good in [
        ([["3"], ["6"]], "36 months", "3-6 months"),
        ([["20%"]], "120%", "20%"),
        ([["not"]], "Yes. See the note.", "It does not count."),
        ([["want"], ["30"]], "Wants, 15% under 50/30/20", "Wants, 30%"),
        ([["need"]], "Not a need", "Needs"),
    ]:
        assert not score_kb({"must": must}, bad)
        assert score_kb({"must": must}, good)

    docs = [{"source": "a.md > section"}]
    assert kb_metrics("[a.md > section]", docs, True)["kb_cited"]
    assert kb_metrics("[a.md]", docs, True)["kb_cited"]
    assert not kb_metrics("[b.md]", docs, True)["kb_cited"]
    assert not kb_metrics("[a.md]", [], False)["kb_searched"]


@pytest.mark.parametrize(
    "answer",
    [
        "19 or 20 purchases",
        "20 or 21 purchases",
        "19-20 purchases",
        "between 19 and 20 purchases",
        "19/20 transactions",
        "19 to 20 payments",
        "I didn't make 20 purchases.",
    ],
)
def test_ambiguous_or_negated_count(answer):
    assert not score(dict(answer_type="integer", expected=20), answer)


@pytest.mark.parametrize(
    "answer",
    [
        "I didn't spend $100",
        "You did not pay USD 100.",
        "You didn\u2019t spend **$100**.",
        "I never paid $100",
        "It wasn't 100 dollars.",
    ],
)
def test_negated_amount(answer):
    assert not score(dict(answer_type="number", expected=100), answer)


def test_numbers_outside_the_claim():
    assert score(dict(answer_type="integer", expected=20), "20 purchases on 2019-10-12 at 08:20.")
    assert score(dict(answer_type="number", expected=100), "You spent $100. No refunds.")


@pytest.mark.parametrize(
    "direction, answer, expected",
    [
        ("increase", "Groceries", True),
        ("increase", "Groceries increased", True),
        ("increase", "Groceries decreased", False),
        ("increase", "Supermarket spending went down", False),
        ("increase", "The largest decline in net spending was in groceries", False),
        ("decrease", "Groceries had the largest increase", False),
        ("decrease", "Groceries fell", True),
    ],
)
def test_spending_direction(direction, answer, expected):
    q = dict(
        template="spending_insights",
        answer_type="category",
        expected="groceries",
        question=f"Which category had the largest {direction}?",
    )
    assert score(q, answer) == expected
    assert score(dict(q, template="top_category"), answer)


def test_direction_with_canonical_name():
    q = dict(
        template="spending_insights",
        answer_type="category",
        expected="money_transfer",
        question="Which category had the largest increase?",
    )
    assert not score(q, "**Money_transfer**: dropped")


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Source: emergency_fund.md > What it is.", True),
        ("[Emergency_Fund.md > What   it is]", True),
        ("**emergency_fund.md**", True),
        ("\x60emergency_fund.md > What it is\x60", True),
        ("emergency_fund.md > Wrong section", False),
        ("[emergency_fund.md > Wrong section]", False),
        ("emergency_fund.md > What it is about", False),
        ("other_emergency_fund.md", False),
        ("emergency_fund.md.bak", False),
        ("other.md", False),
    ],
)
def test_retrieved_citation(answer, expected):
    from eval.run_eval import kb_metrics

    docs = [{"source": "emergency_fund.md > What it is"}]
    assert kb_metrics(answer, docs, True)["kb_cited"] == expected
