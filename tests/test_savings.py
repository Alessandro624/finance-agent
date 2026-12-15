from src.store import db
from src.finance import savings


def test_shared_surplus(tmp_path):
    c = db.connect("test", tmp_path)
    db.set_profile(c, income_month_cents=100000)

    savings.create_goal(c, "first", 1000, "2019-11-30")
    second = savings.create_goal(c, "second", 1000, "2019-12-31")

    assert second["allocated_monthly_surplus"] == 0
    assert second["status"] == "not_reachable_at_current_pace"
