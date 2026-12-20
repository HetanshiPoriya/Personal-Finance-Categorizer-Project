"""Anomaly detection, with a reason attached to every flag.

Two levels, as the specification requires:

* unusual single transactions
* unusual months, per category

The statistical choice that matters is **median and MAD rather than mean and
standard deviation**. A single 60,000-rupee purchase drags the mean up and
inflates the standard deviation, so the outlier raises the very threshold meant
to catch it - with a handful of transactions in a category, one big spend can
hide itself. The median and the median absolute deviation are unmoved by it.

Amounts are compared on a log scale, because spending is multiplicative: the gap
between 100 and 1,000 rupees matters as much as the gap between 1,000 and
10,000, and on a linear scale every small category would flag constantly.

Every flag carries a sentence explaining it. An unexplained alert is one the
user cannot act on, and after two of them they stop reading the alerts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fincat.config import load_categories, load_settings
from fincat.schema import DEBIT


@dataclass
class Anomaly:
    """One flagged transaction, with the reason it was flagged."""

    txn_id: str
    date: pd.Timestamp
    narration: str
    merchant: str
    category: str
    amount: float
    #: "amount", "new_merchant", "isolation_forest" or a combination.
    kind: str
    #: Sentence shown to the user.
    reason: str
    #: 0-1; how unusual, for ordering the list.
    score: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"{self.date:%d %b}: {self.reason}"


@dataclass
class MonthlyAnomaly:
    """A category whose spending in one month is out of line with its history."""

    month: pd.Period
    category: str
    amount: float
    typical_amount: float
    ratio: float
    reason: str
    score: float = 0.0


def _robust_z(values: np.ndarray) -> np.ndarray:
    """Robust z-score: distance from the median in MAD units.

    The 0.6745 factor scales the MAD so that, for normally distributed data,
    the result is comparable to an ordinary z-score - which is what makes a
    threshold like 3.5 mean roughly the same thing as it would there.
    """
    if values.size == 0:
        return values
    median = np.median(values)
    deviations = np.abs(values - median)
    mad = np.median(deviations)
    if mad == 0:
        # Every value identical, or nearly: fall back to the mean deviation so
        # a single different value is still detectable.
        mad = np.mean(deviations)
        if mad == 0:
            return np.zeros_like(values)
    return 0.6745 * (values - median) / mad


def _format_rupees(amount: float) -> str:
    return f"Rs {amount:,.0f}"


def detect_amount_anomalies(
    df: pd.DataFrame,
    *,
    threshold: float | None = None,
    min_history: int | None = None,
) -> list[Anomaly]:
    """Flag transactions that are large for their own category.

    The comparison is within a category, because 20,000 rupees is unremarkable
    for rent and extraordinary for food delivery.
    """
    settings = load_settings()
    if threshold is None:
        threshold = float(settings.get("anomalies.mad_z_threshold", 3.5))
    if min_history is None:
        min_history = int(settings.get("anomalies.min_history_for_mad", 8))

    if df.empty or "category" not in df.columns:
        return []

    work = df.copy()
    if "direction" in work.columns:
        work = work[work["direction"] == DEBIT]
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["amount"])
    work = work[work["amount"] > 0]
    if work.empty:
        return []

    categories = load_categories()
    anomalies: list[Anomaly] = []

    for category, group in work.groupby("category", dropna=True):
        # Transfers and investments are not consumption; a large SIP or a large
        # payment to a friend is a decision, not a surprise.
        if categories.kind_of(str(category)) != "EXPENSE":
            continue
        if len(group) < min_history:
            continue

        amounts = group["amount"].to_numpy(dtype=float)
        scores = _robust_z(np.log1p(amounts))
        median_amount = float(np.median(amounts))

        for position, score in enumerate(scores):
            if score < threshold:
                continue
            row = group.iloc[position]
            amount = float(row["amount"])
            multiple = amount / median_amount if median_amount else float("inf")
            merchant = str(row.get("merchant", "") or "unknown merchant")

            anomalies.append(
                Anomaly(
                    txn_id=str(row.get("txn_id", "")),
                    date=pd.Timestamp(row["date"]),
                    narration=str(row.get("narration", "")),
                    merchant=merchant,
                    category=str(category),
                    amount=amount,
                    kind="amount",
                    reason=(
                        f"{_format_rupees(amount)} at {merchant} is "
                        f"{multiple:.1f} times your usual {category} transaction "
                        f"(median {_format_rupees(median_amount)})."
                    ),
                    score=float(min(1.0, score / (threshold * 2))),
                    details={
                        "robust_z": round(float(score), 2),
                        "median_amount": round(median_amount, 2),
                        "multiple": round(multiple, 2),
                    },
                )
            )

    return anomalies


def detect_new_merchant_anomalies(
    df: pd.DataFrame,
    *,
    amount_threshold: float | None = None,
) -> list[Anomaly]:
    """Flag the first large payment to a merchant never seen before.

    This catches what the amount test alone misses: a 15,000-rupee payment to a
    shop you have never used is worth a glance even if the category routinely
    sees amounts that size.
    """
    settings = load_settings()
    if amount_threshold is None:
        amount_threshold = float(settings.get("anomalies.new_merchant_amount", 5000))

    if df.empty or "merchant" not in df.columns:
        return []

    work = df.copy()
    if "direction" in work.columns:
        work = work[work["direction"] == DEBIT]
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"]).sort_values("date")
    if work.empty:
        return []

    # A withdrawal or a transfer has no merchant to be new.
    generic = {"", "PERSON", "ATM WITHDRAWAL", "nan", "None"}
    categories = load_categories()

    anomalies: list[Anomaly] = []
    seen: set[str] = set()

    for row in work.itertuples(index=False):
        merchant = str(getattr(row, "merchant", "") or "").strip().upper()
        if merchant in generic:
            continue

        is_first = merchant not in seen
        seen.add(merchant)
        if not is_first:
            continue

        amount = float(row.amount)
        if amount < amount_threshold:
            continue

        category = str(getattr(row, "category", "") or categories.fallback)
        if categories.kind_of(category) != "EXPENSE":
            continue

        anomalies.append(
            Anomaly(
                txn_id=str(getattr(row, "txn_id", "")),
                date=pd.Timestamp(row.date),
                narration=str(getattr(row, "narration", "")),
                merchant=merchant,
                category=category,
                amount=amount,
                kind="new_merchant",
                reason=(
                    f"{_format_rupees(amount)} to {merchant}, which has not "
                    "appeared in your statements before."
                ),
                score=float(min(1.0, amount / (amount_threshold * 4))),
                details={"threshold": amount_threshold},
            )
        )

    return anomalies


def detect_isolation_forest_anomalies(
    df: pd.DataFrame,
    *,
    contamination: float | None = None,
    random_state: int = 20261220,
) -> list[Anomaly]:
    """Flag transactions that are unusual across several features at once.

    The statistical test looks at amount alone. This looks at amount together
    with the category, the day of the week, whether the merchant is new and how
    long since that merchant was last paid, so it can catch a transaction that
    is unremarkable on every single axis but odd in combination.
    """
    settings = load_settings()
    if contamination is None:
        contamination = float(
            settings.get("anomalies.isolation_forest_contamination", 0.02)
        )

    if df.empty:
        return []

    work = df.copy()
    if "direction" in work.columns:
        work = work[work["direction"] == DEBIT]
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"]).sort_values("date").reset_index(drop=True)

    # Isolation Forest needs enough points to isolate anything meaningfully.
    if len(work) < 50:
        return []

    features = pd.DataFrame(
        {
            "log_amount": np.log1p(work["amount"].astype(float)),
            "day_of_week": work["date"].dt.dayofweek,
            "day_of_month": work["date"].dt.day,
        }
    )

    if "category" in work.columns:
        features["category_code"] = pd.factorize(work["category"].astype(str))[0]

    if "merchant" in work.columns:
        merchants = work["merchant"].astype(str)
        features["merchant_seen_count"] = merchants.groupby(merchants).cumcount()
        days_since = (
            work.groupby(merchants)["date"].diff().dt.days.fillna(999).clip(upper=999)
        )
        features["days_since_merchant"] = days_since

    from sklearn.ensemble import IsolationForest

    forest = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=200,
    )
    predictions = forest.fit_predict(features)
    scores = forest.score_samples(features)

    categories = load_categories()
    anomalies: list[Anomaly] = []

    for position in np.where(predictions == -1)[0]:
        row = work.iloc[int(position)]
        category = str(row.get("category", "") or categories.fallback)
        if categories.kind_of(category) != "EXPENSE":
            continue

        merchant = str(row.get("merchant", "") or "unknown merchant")
        amount = float(row["amount"])
        date = pd.Timestamp(row["date"])

        anomalies.append(
            Anomaly(
                txn_id=str(row.get("txn_id", "")),
                date=date,
                narration=str(row.get("narration", "")),
                merchant=merchant,
                category=category,
                amount=amount,
                kind="isolation_forest",
                reason=(
                    f"{_format_rupees(amount)} at {merchant} on "
                    f"{date:%d %b} stands out from your usual pattern for "
                    f"{category} (amount, timing and how often you pay them)."
                ),
                score=float(min(1.0, abs(scores[int(position)]) )),
                details={"isolation_score": round(float(scores[int(position)]), 4)},
            )
        )

    return anomalies


def detect_monthly_anomalies(
    df: pd.DataFrame,
    *,
    sigma_threshold: float | None = None,
    ratio_threshold: float | None = None,
    min_months: int = 3,
) -> list[MonthlyAnomaly]:
    """Flag categories whose spending in a month is out of line with history.

    Only months before the latest one are judged: the current month is
    incomplete, so comparing a part-month against full months would report a
    drop in spending every time.
    """
    settings = load_settings()
    if sigma_threshold is None:
        sigma_threshold = float(settings.get("anomalies.monthly_sigma_threshold", 2.0))
    if ratio_threshold is None:
        ratio_threshold = float(settings.get("anomalies.monthly_ratio_threshold", 1.5))

    if df.empty or "category" not in df.columns:
        return []

    work = df.copy()
    if "direction" in work.columns:
        work = work[work["direction"] == DEBIT]
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"])
    if work.empty:
        return []

    categories = load_categories()
    work = work[work["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")]
    if work.empty:
        return []

    work["month"] = work["date"].dt.to_period("M")
    monthly = work.groupby(["category", "month"])["amount"].sum().reset_index()

    latest_month = work["month"].max()
    anomalies: list[MonthlyAnomaly] = []

    for category, group in monthly.groupby("category"):
        group = group.sort_values("month")
        if len(group) < min_months + 1:
            continue

        for position in range(min_months, len(group)):
            row = group.iloc[position]
            month = row["month"]
            # The current month is still accruing; judging it would report a
            # fall in spending on the 2nd of every month.
            if month == latest_month:
                continue

            history = group.iloc[max(0, position - 3) : position]["amount"]
            if history.empty:
                continue

            typical = float(history.mean())
            amount = float(row["amount"])
            if typical <= 0:
                continue

            ratio = amount / typical
            spread = float(history.std(ddof=0))
            sigma = (amount - typical) / spread if spread > 0 else 0.0

            if ratio < ratio_threshold and sigma < sigma_threshold:
                continue

            anomalies.append(
                MonthlyAnomaly(
                    month=month,
                    category=str(category),
                    amount=round(amount, 2),
                    typical_amount=round(typical, 2),
                    ratio=round(ratio, 2),
                    reason=(
                        # A Period does not accept strftime directives in an
                        # f-string, so it is formatted explicitly.
                        f"{category} in {month.strftime('%b %Y')}: "
                        f"{_format_rupees(amount)}, "
                        f"{ratio:.0%} of your recent average "
                        f"({_format_rupees(typical)})."
                    ),
                    score=float(min(1.0, (ratio - 1.0) / 2.0)),
                )
            )

    return sorted(anomalies, key=lambda a: a.score, reverse=True)


def detect_all(
    df: pd.DataFrame,
    *,
    use_isolation_forest: bool = True,
) -> list[Anomaly]:
    """Run every single-transaction detector and merge the results.

    A transaction flagged by more than one detector gets one entry with both
    reasons, rather than appearing twice in the list.
    """
    found: list[Anomaly] = []
    found.extend(detect_amount_anomalies(df))
    found.extend(detect_new_merchant_anomalies(df))
    if use_isolation_forest:
        found.extend(detect_isolation_forest_anomalies(df))

    merged: dict[str, Anomaly] = {}
    for anomaly in found:
        key = anomaly.txn_id or f"{anomaly.date}|{anomaly.amount}|{anomaly.narration}"
        existing = merged.get(key)
        if existing is None:
            merged[key] = anomaly
            continue
        if anomaly.kind not in existing.kind:
            existing.kind = f"{existing.kind}+{anomaly.kind}"
            existing.reason = f"{existing.reason} {anomaly.reason}"
            existing.score = max(existing.score, anomaly.score)
            existing.details.update(anomaly.details)

    return sorted(merged.values(), key=lambda a: (a.score, a.amount), reverse=True)


def apply_to_frame(df: pd.DataFrame, anomalies: list[Anomaly]) -> pd.DataFrame:
    """Write the anomaly flags and reasons back onto the transactions frame."""
    out = df.copy()
    out["is_anomaly"] = False
    out["anomaly_reason"] = None

    if not anomalies or "txn_id" not in out.columns:
        return out

    by_id = {a.txn_id: a for a in anomalies if a.txn_id}
    if not by_id:
        return out

    mask = out["txn_id"].astype(str).isin(by_id)
    out.loc[mask, "is_anomaly"] = True
    out.loc[mask, "anomaly_reason"] = (
        out.loc[mask, "txn_id"].astype(str).map(lambda i: by_id[i].reason)
    )
    return out


def to_frame(anomalies: list[Anomaly]) -> pd.DataFrame:
    """Anomalies as a table for the dashboard."""
    if not anomalies:
        return pd.DataFrame(
            columns=["date", "merchant", "category", "amount", "kind", "reason", "score"]
        )
    return pd.DataFrame(
        [
            {
                "txn_id": a.txn_id,
                "date": a.date,
                "merchant": a.merchant,
                "category": a.category,
                "amount": a.amount,
                "kind": a.kind,
                "reason": a.reason,
                "score": a.score,
            }
            for a in anomalies
        ]
    )


__all__ = [
    "Anomaly",
    "MonthlyAnomaly",
    "apply_to_frame",
    "detect_all",
    "detect_amount_anomalies",
    "detect_isolation_forest_anomalies",
    "detect_monthly_anomalies",
    "detect_new_merchant_anomalies",
    "to_frame",
]
