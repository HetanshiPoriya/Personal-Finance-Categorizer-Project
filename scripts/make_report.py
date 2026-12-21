"""Build a monthly PDF report from the stored transactions.

    python scripts/make_report.py
    python scripts/make_report.py --month 2026-11 --out reports/november.pdf

Runs the same analytics the dashboard does, so the figures agree with it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fincat.analytics.anomalies import detect_all  # noqa: E402
from fincat.analytics.budgets import budget_status  # noqa: E402
from fincat.analytics.forecast import forecast_spending  # noqa: E402
from fincat.analytics.recurring import detect_recurring  # noqa: E402
from fincat.report.monthly import build_report, report_from_transactions  # noqa: E402
from fincat.storage.db import Database  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--month",
        default=None,
        help="Month to report on, as YYYY-MM. Defaults to the latest complete month.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Where to write the PDF.")
    parser.add_argument(
        "--no-forecast",
        action="store_true",
        help="Leave the forecast out, which is faster on a long history.",
    )
    args = parser.parse_args()

    database = Database.default()
    if not database.exists():
        print("No database yet. Import a statement first.", file=sys.stderr)
        return 1

    frame = database.load_transactions()
    if frame.empty:
        print("No transactions stored.", file=sys.stderr)
        return 1

    recurring = detect_recurring(frame)
    anomalies = detect_all(frame)
    forecast = None if args.no_forecast else forecast_spending(frame, recurring=recurring)

    budgets = database.load_budgets()
    statuses = budget_status(frame, budgets) if budgets else []

    banks = sorted(frame["bank"].dropna().unique()) if "bank" in frame.columns else []

    data = report_from_transactions(
        frame,
        month=args.month,
        recurring=recurring,
        anomalies=anomalies,
        budgets=statuses,
        forecast=forecast,
        account_label=" / ".join(banks),
    )

    destination = args.out or Path("reports") / f"spending-report-{data.month}.pdf"
    build_report(data, destination)

    rows = data.month_rows
    spent = float(rows.loc[rows["direction"] == "DEBIT", "amount"].sum())
    print(f"Wrote {destination}")
    print(
        f"  {data.month.strftime('%B %Y')}: {len(rows)} transactions, "
        f"Rs {spent:,.0f} debited"
    )
    print(f"  {len(recurring)} recurring payments, {len(anomalies)} flagged transactions")
    if args.month is None:
        print(f"  (latest complete month; today is {pd.Timestamp.today():%d %b %Y})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
