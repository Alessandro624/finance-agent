"""Central configuration: paths, simulated date, alert thresholds, budgeting rules."""

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
STATEMENTS = DATA / "statements"  # bank exports given to the agent (ingestion input)
DB_DIR = DATA / "db"  # one SQLite database per user
MCC_CATEGORIES = DATA / "mcc_categories.json"
SCHEMA = Path(__file__).resolve().parent / "store" / "schema.sql"

# The dataset ends on 31 Oct 2019: the agent lives on that day, so that "this month",
# "last 3 months", deadlines, etc. are meaningful.
TODAY = date(2019, 10, 31)
CURRENCY = "USD"

# Alert thresholds, as a fraction of the category budget.
WARNING_THRESHOLD = 0.80
EXCEEDED_THRESHOLD = 1.00

# 50/30/20 rule: which categories are needs and which are wants.
# Money transfers are treated as needs: in this dataset they often hide rent or family support.
NEEDS = [
    "groceries",
    "bills_utilities",
    "transport",
    "health_personal_care",
    "home",
    "financial_services",
    "money_transfer",
]
WANTS = ["dining", "shopping", "entertainment", "travel", "other"]
CATEGORIES = NEEDS + WANTS
