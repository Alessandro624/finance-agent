import pytest

from eval.month_scoring import score_month
from src.finance.periods import PeriodError, bounds
from src.finance.reports import compare_months
from src.ingestion.pipeline import add_transaction
from src.store import db


@pytest.mark.parametrize(
    "month,last", [("2019-02", "2019-03-01"), ("2020-02", "2020-03-01"), ("2019-12", "2020-01-01")]
)
def test_month_bounds(month, last):
    assert bounds(month, month) == (month + "-01 00:00:00", last + " 00:00:00")


def test_year_and_invalid():
    assert bounds("2018", "2018") == ("2018-01-01 00:00:00", "2019-01-01 00:00:00")

    with pytest.raises(PeriodError):
        bounds("2019-02", "2019-02-29")


def test_comparison(tmp_path):
    c = db.connect("test", tmp_path)
    add_transaction(c, "2019-02-01", 100, "dining", "purchase")
    add_transaction(c, "2019-02-02", -30, "dining", "refund")
    add_transaction(c, "2019-03-01", 80, "dining", "purchase")

    r = compare_months(c, "2019-02", "2019-03")
    assert (r["net_a"], r["net_b"], r["higher_month"], r["difference"]) == (70, 80, "2019-03", 10)
    assert compare_months(c, "2019-04", "2019-05")["is_equal"]
    c.close()


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("December 2018", True),
        ("2018-12", True),
        (
            "In December 2018, the net spending was 3092.78 USD, which is more than the 2503.14 USD net spending in January 2019.",
            True,
        ),
        ("December 2018: 3092.78 USD; January 2019: 2503.14 USD", False),
        ("December 2018 was lower than January 2019", False),
        ("January 2019 was lower than December 2018", True),
        ("Not December 2018", False),
    ],
)
def test_score(answer, expected):
    assert score_month("December 2018", "January 2019", answer) == expected
