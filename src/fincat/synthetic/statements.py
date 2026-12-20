"""Generate whole synthetic statements.

The output has to be realistic enough to exercise every downstream component:

* a salary credit on a fixed day each month, so income separates from expenses
* rent, EMIs and subscriptions on stable dates and amounts, so the recurring
  detector has something true to find
* everyday spending with per-category amount distributions and weekday effects
* a slow upward trend plus a festival-season bump, so the forecaster is tested
  against something other than noise
* a few deliberate outliers, so anomaly detection has known positives

Because the generator knows the true category, recurrence and anomaly status of
every row, it doubles as ground truth for the tests.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from fincat.config import load_categories, load_merchants
from fincat.synthetic.narrations import PERSON_NAMES, render_narration


@dataclass(frozen=True)
class CategorySpec:
    """How one category behaves for a synthetic person."""

    category: str
    #: Expected number of transactions per month.
    per_month: float
    #: Log-normal-ish amount range in rupees (low, high).
    amount_range: tuple[float, float]
    #: Payment modes this category is paid by, with weights.
    modes: tuple[tuple[str, float], ...] = (("UPI", 0.7), ("CARD", 0.3))
    #: Weekend multiplier on transaction frequency.
    weekend_boost: float = 1.0


#: A typical salaried urban Indian spending profile.
DEFAULT_SPEND: tuple[CategorySpec, ...] = (
    CategorySpec("Food & dining", 12.0, (120, 900), weekend_boost=1.6),
    CategorySpec("Groceries", 7.0, (200, 2500)),
    CategorySpec("Transport", 9.0, (40, 600), modes=(("UPI", 0.8), ("CARD", 0.2))),
    CategorySpec("Shopping", 3.0, (400, 6000), modes=(("CARD", 0.6), ("UPI", 0.4))),
    CategorySpec("Health", 1.2, (200, 2500)),
    CategorySpec("Bills & utilities", 2.5, (199, 1800)),
    CategorySpec("Subscriptions & entertainment", 1.5, (150, 1200)),
    CategorySpec("Education", 0.4, (500, 5000)),
    CategorySpec("Travel", 0.6, (1500, 18000), modes=(("CARD", 0.7), ("UPI", 0.3))),
    CategorySpec("Transfers (people)", 3.0, (200, 8000), modes=(("UPI", 1.0),)),
    CategorySpec("Cash", 0.8, (1000, 10000), modes=(("ATM", 1.0),)),
)


@dataclass(frozen=True)
class RecurringSpec:
    """A payment that repeats on a schedule - the ground truth for detection."""

    merchant: str
    category: str
    amount: float
    day_of_month: int
    mode: str = "UPI"
    #: Rupee jitter; bills vary, subscriptions do not.
    jitter: float = 0.0
    every_n_months: int = 1


DEFAULT_RECURRING: tuple[RecurringSpec, ...] = (
    RecurringSpec("NETFLIX", "Subscriptions & entertainment", 649, 5, "CARD"),
    RecurringSpec("SPOTIFY", "Subscriptions & entertainment", 119, 12, "CARD"),
    RecurringSpec("HOTSTAR", "Subscriptions & entertainment", 299, 18, "CARD"),
    RecurringSpec("GOOGLE ONE", "Subscriptions & entertainment", 130, 22, "CARD"),
    RecurringSpec("NOBROKER", "Rent & housing", 18500, 3, "UPI"),
    RecurringSpec("BAJAJ FINANCE", "EMI & loans", 4199, 7, "ACH"),
    RecurringSpec("ZERODHA", "Investments", 5000, 10, "UPI"),
    RecurringSpec("TATA POWER", "Bills & utilities", 1450, 15, "UPI", jitter=400),
    RecurringSpec("JIO", "Bills & utilities", 399, 20, "UPI"),
    RecurringSpec("CULT FIT", "Health", 1299, 25, "CARD", every_n_months=3),
)


@dataclass
class SyntheticProfile:
    """Everything that defines one fake person's statement."""

    bank: str = "HDFC"
    account_mask: str = "XXXX4321"
    months: int = 14
    end_date: date = field(default_factory=lambda: date(2026, 12, 31))
    #: High enough that a heavy festival month does not overdraw the account,
    #: which would be legal but unrepresentative of the profile being modelled.
    opening_balance: float = 125_000.0
    salary: float = 92_000.0
    salary_day: int = 1
    #: Yearly spending growth, applied monthly.
    trend_per_year: float = 0.08
    #: Extra spending in Oct/Nov (festival season).
    festival_boost: float = 0.35
    #: How many deliberate anomalies to inject.
    n_anomalies: int = 4
    seed: int = 20261220
    spend: tuple[CategorySpec, ...] = DEFAULT_SPEND
    recurring: tuple[RecurringSpec, ...] = DEFAULT_RECURRING

    @property
    def start_date(self) -> date:
        year = self.end_date.year
        month = self.end_date.month - self.months + 1
        while month <= 0:
            month += 12
            year -= 1
        return date(year, month, 1)


def _month_starts(start: date, end: date) -> list[date]:
    months: list[date] = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        months.append(cursor)
        cursor = date(cursor.year + (cursor.month == 12), (cursor.month % 12) + 1, 1)
    return months


def _days_in_month(d: date) -> int:
    nxt = date(d.year + (d.month == 12), (d.month % 12) + 1, 1)
    return (nxt - d).days


def _merchants_for(category: str) -> list[str]:
    """Merchants the dictionary assigns to this category."""
    merchants = load_merchants()
    names = [m for m, c in merchants.categories.items() if c == category]
    return names or [category.upper().replace(" & ", " ")]


def _amount(rng: random.Random, low: float, high: float) -> float:
    """A right-skewed amount: many small payments, a few large ones."""
    span = max(high - low, 1.0)
    skewed = rng.betavariate(1.6, 3.2)
    value = low + skewed * span
    # Indians pay round numbers often; snap some to the nearest 10.
    if rng.random() < 0.35:
        value = round(value / 10) * 10
    return round(value, 2)


def _pick_mode(rng: random.Random, modes: tuple[tuple[str, float], ...]) -> str:
    total = sum(w for _, w in modes)
    pick = rng.random() * total
    cumulative = 0.0
    for mode, weight in modes:
        cumulative += weight
        if pick <= cumulative:
            return mode
    return modes[-1][0]


def generate_statement(profile: SyntheticProfile | None = None) -> pd.DataFrame:
    """Build a synthetic statement with ground-truth labels.

    Returns the schema columns plus ``true_category``, ``true_recurring`` and
    ``true_anomaly``, which tests and training-data builders use and the demo
    ignores.
    """
    profile = profile or SyntheticProfile()
    rng = random.Random(profile.seed)
    categories = load_categories()

    start, end = profile.start_date, profile.end_date
    months = _month_starts(start, end)
    records: list[dict[str, object]] = []

    def add(
        when: date,
        merchant: str,
        category: str,
        amount: float,
        mode: str,
        *,
        direction: str = "DEBIT",
        recurring: bool = False,
        anomaly: bool = False,
        is_person: bool = False,
    ) -> None:
        if when < start or when > end:
            return
        parts = render_narration(
            merchant,
            bank=profile.bank,
            mode=mode,
            rng=rng,
            is_person=is_person,
            direction=direction,
        )
        records.append(
            {
                "date": when,
                "narration": parts.narration,
                "amount": round(amount, 2),
                "direction": direction,
                "bank": profile.bank,
                "account_mask": profile.account_mask,
                "true_category": categories.validate(category),
                "true_merchant": merchant,
                "true_mode": mode,
                "true_recurring": recurring,
                "true_anomaly": anomaly,
                "true_is_person": is_person,
            }
        )

    # ---- income ---------------------------------------------------------
    for index, month in enumerate(months):
        pay_day = min(profile.salary_day, _days_in_month(month))
        # A raise partway through the year, which the forecaster should notice.
        raise_factor = 1.0 + (0.12 if index >= len(months) - 5 else 0.0)
        add(
            date(month.year, month.month, pay_day),
            "SALARY",
            "Income",
            profile.salary * raise_factor + rng.uniform(-500, 500),
            "NEFT",
            direction="CREDIT",
            recurring=True,
        )
        # Quarterly savings interest.
        if month.month in (3, 6, 9, 12):
            add(
                date(month.year, month.month, min(28, _days_in_month(month))),
                "INTEREST CREDIT",
                "Income",
                rng.uniform(180, 900),
                "INTEREST",
                direction="CREDIT",
            )
        # The occasional refund.
        if rng.random() < 0.3:
            add(
                date(month.year, month.month, rng.randint(2, 26)),
                rng.choice(("AMAZON", "FLIPKART", "IRCTC")),
                "Income",
                rng.uniform(200, 3000),
                "UPI",
                direction="CREDIT",
            )

    # ---- recurring payments ---------------------------------------------
    for spec in profile.recurring:
        for index, month in enumerate(months):
            if index % spec.every_n_months:
                continue
            day = min(spec.day_of_month, _days_in_month(month))
            amount = spec.amount + (rng.uniform(-spec.jitter, spec.jitter) if spec.jitter else 0.0)
            # A price rise mid-history, which the detector must still track.
            if spec.merchant == "NETFLIX" and index >= len(months) - 4:
                amount = 699
            add(
                date(month.year, month.month, day),
                spec.merchant,
                spec.category,
                max(amount, 1.0),
                spec.mode,
                recurring=True,
            )

    # ---- everyday spending ----------------------------------------------
    for index, month in enumerate(months):
        trend = 1.0 + profile.trend_per_year * (index / 12.0)
        festival = 1.0 + (profile.festival_boost if month.month in (10, 11) else 0.0)
        n_days = _days_in_month(month)

        for spec in profile.spend:
            expected = spec.per_month * trend * festival
            count = max(0, int(rng.gauss(expected, max(expected * 0.25, 0.8))))
            pool = _merchants_for(spec.category)

            for _ in range(count):
                day = rng.randint(1, n_days)
                when = date(month.year, month.month, day)
                if when > end or when < start:
                    continue
                if spec.weekend_boost > 1.0 and when.weekday() < 5 and rng.random() > (
                    1.0 / spec.weekend_boost
                ):
                    continue

                mode = _pick_mode(rng, spec.modes)
                is_person = spec.category == "Transfers (people)"
                merchant = rng.choice(PERSON_NAMES) if is_person else rng.choice(pool)
                if mode == "ATM":
                    merchant = "ATM WITHDRAWAL"

                add(
                    when,
                    merchant,
                    spec.category,
                    _amount(rng, *spec.amount_range) * trend,
                    mode,
                    is_person=is_person,
                )

    # ---- deliberate anomalies -------------------------------------------
    anomaly_pool = (
        ("CROMA", "Shopping", 62_000.0, "CARD"),
        ("MAX HOSPITAL", "Health", 38_500.0, "CARD"),
        ("MAKEMYTRIP", "Travel", 74_000.0, "CARD"),
        ("DECATHLON", "Shopping", 21_500.0, "CARD"),
        ("APOLLO PHARMACY", "Health", 16_800.0, "UPI"),
    )
    recent_months = months[-6:] or months
    for i in range(min(profile.n_anomalies, len(anomaly_pool))):
        merchant, category, amount, mode = anomaly_pool[i]
        month = rng.choice(recent_months)
        add(
            date(month.year, month.month, rng.randint(2, _days_in_month(month) - 1)),
            merchant,
            category,
            amount,
            mode,
            anomaly=True,
        )

    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "narration"], kind="stable").reset_index(drop=True)

    # ---- running balance -------------------------------------------------
    signed = df["amount"].where(df["direction"] == "CREDIT", -df["amount"])
    df["balance"] = (profile.opening_balance + signed.cumsum()).round(2)

    return df[
        [
            "date",
            "narration",
            "amount",
            "direction",
            "balance",
            "bank",
            "account_mask",
            "true_category",
            "true_merchant",
            "true_mode",
            "true_recurring",
            "true_anomaly",
            "true_is_person",
        ]
    ]


def write_csv(
    df: pd.DataFrame,
    path: str | Path,
    *,
    bank_style: str = "HDFC",
    include_truth: bool = False,
) -> Path:
    """Write a synthetic statement as a bank-style CSV.

    ``bank_style`` picks the header names, so the CSV parser's fuzzy header
    matching is exercised against real-world column spellings.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    styles: dict[str, list[str]] = {
        "HDFC": ["Date", "Narration", "Chq/Ref No", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"],
        "SBI": ["Txn Date", "Description", "Ref No./Cheque No.", "Debit", "Credit", "Balance"],
        "ICICI": ["Transaction Date", "Transaction Remarks", "Cheque No", "Withdrawal Amount (INR)", "Deposit Amount (INR)", "Balance (INR)"],
        "AXIS": ["Tran Date", "Particulars", "Chq No", "Debit Amount", "Credit Amount", "Balance"],
    }
    header = styles.get(bank_style.upper(), styles["HDFC"])

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)

        # Statements carry a preamble above the table; the parser must skip it.
        writer.writerow([f"{bank_style.upper()} BANK - Statement of Account"])
        writer.writerow(["Account Number", f"XXXXXXXX{str(df['account_mask'].iloc[0])[-4:]}"])
        writer.writerow(["Statement Period", f"{df['date'].min():%d-%m-%Y} to {df['date'].max():%d-%m-%Y}"])
        writer.writerow([])
        writer.writerow(header + (["True Category"] if include_truth else []))

        for row in df.itertuples(index=False):
            debit = f"{row.amount:.2f}" if row.direction == "DEBIT" else ""
            credit = f"{row.amount:.2f}" if row.direction == "CREDIT" else ""
            record = [
                row.date.strftime("%d/%m/%Y"),
                row.narration,
                "",
                debit,
                credit,
                f"{row.balance:.2f}",
            ]
            if include_truth:
                record.append(row.true_category)
            writer.writerow(record)

        writer.writerow([])
        writer.writerow(["", "Closing Balance", "", "", "", f"{df['balance'].iloc[-1]:.2f}"])

    return path


def generate_and_write(
    out_dir: str | Path,
    *,
    profile: SyntheticProfile | None = None,
    bank_style: str | None = None,
) -> tuple[Path, pd.DataFrame]:
    """Generate a statement and write it as a CSV. Returns (path, frame)."""
    profile = profile or SyntheticProfile()
    df = generate_statement(profile)
    style = bank_style or profile.bank
    path = Path(out_dir) / f"synthetic_{style.lower()}_{profile.months}m.csv"
    write_csv(df, path, bank_style=style)
    return path, df


def date_bounds(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    dates = pd.to_datetime(df["date"])
    return dates.min(), dates.max()


__all__ = [
    "DEFAULT_RECURRING",
    "DEFAULT_SPEND",
    "CategorySpec",
    "RecurringSpec",
    "SyntheticProfile",
    "date_bounds",
    "generate_and_write",
    "generate_statement",
    "write_csv",
]
