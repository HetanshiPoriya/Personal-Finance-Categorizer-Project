"""Answer questions about the transactions in plain English.

The project spec suggests sending the question to an LLM and having it write a
pandas query. This does it with an explicit grammar instead, for three reasons
that all point the same way:

- The privacy rule says financial data stays on the machine. Sending
  narrations to an API to work out what "spend on food in October" means
  trades the whole premise of the project for a convenience.
- A generated query can be subtly wrong - summing credits into a spend total,
  or counting transfers as consumption - and the person reading the answer has
  no way to tell. The failure mode here is a refusal to answer, which is
  visible.
- It is testable. Every question shape below has a test asserting the number it
  returns, which is not something a model's output supports.

The filters it understands are narrow on purpose, and anything outside them
gets "I could not read that question" with a list of what does work, rather
than a plausible number computed from a misreading. Every answer carries the
filter that produced it so it can be checked.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from fincat.config import EXPENSE, load_categories, load_merchants
from fincat.schema import CREDIT, DEBIT

# --------------------------------------------------------------------------- #
# What a question can ask for
# --------------------------------------------------------------------------- #

TOTAL = "total"
AVERAGE = "average"
COUNT = "count"
LARGEST = "largest"
BREAKDOWN = "breakdown"
LIST = "list"

_METRIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (BREAKDOWN, re.compile(r"\b(break\s*down|breakdown|by category|per category|split)\b")),
    (LARGEST, re.compile(r"\b(largest|biggest|most expensive|highest|max|top)\b")),
    (AVERAGE, re.compile(r"\b(average|avg|mean|typical|usually)\b")),
    (COUNT, re.compile(r"\b(how many|number of|count|how often|times)\b")),
    (LIST, re.compile(r"\b(list|show me|show all|which transactions|what did i buy)\b")),
    (TOTAL, re.compile(r"\b(how much|total|spend|spent|sum|cost|paid|pay)\b")),
]

_MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): number for number, name in enumerate(calendar.month_abbr) if name})

_INCOME_WORDS = re.compile(r"\b(earn|earned|income|received|receive|credit|salary|paid me)\b")
_RELATIVE = {
    "this month": 0,
    "current month": 0,
    "last month": 1,
    "previous month": 1,
}

_STOPWORDS = {
    "how", "much", "many", "did", "i", "spend", "spent", "on", "in", "at", "the",
    "a", "an", "of", "for", "to", "my", "me", "total", "average", "avg", "mean",
    "count", "number", "what", "was", "were", "is", "are", "show", "list", "all",
    "largest", "biggest", "most", "expensive", "highest", "top", "and", "do",
    "does", "pay", "paid", "cost", "costs", "money", "rupees", "rs", "inr",
    "transactions", "transaction", "times", "often", "usually", "typical",
    "breakdown", "break", "down", "by", "per", "category", "categories", "split",
    "last", "this", "previous", "current", "month", "year", "week", "days", "day",
    "between", "from", "since", "until", "before", "after", "when", "where",
    "buy", "bought", "earn", "earned", "income", "received", "receive", "salary",
}


def _plural(n: int, word: str = "transaction") -> str:
    return f"{n:,} {word}" if n == 1 else f"{n:,} {word}s"


@dataclass
class Answer:
    """One answered question, with the filter that produced it."""

    question: str
    #: The answer, written out.
    text: str
    #: The numeric result, where there is one.
    value: float | None = None
    #: A table, for breakdowns and listings.
    table: pd.DataFrame | None = None
    #: The filter in pandas terms, shown so the answer can be checked.
    query: str = ""
    #: How many transactions the answer was computed from.
    n: int = 0
    understood: bool = True
    notes: list[str] = field(default_factory=list)


@dataclass
class Question:
    """A parsed question."""

    metric: str = TOTAL
    category: str | None = None
    merchant: str | None = None
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    period_label: str = ""
    direction: str = DEBIT
    unmatched_terms: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def _detect_metric(text: str) -> str:
    for metric, pattern in _METRIC_PATTERNS:
        if pattern.search(text):
            return metric
    return TOTAL


def _detect_period(
    text: str, *, today: pd.Timestamp | None = None
) -> tuple[pd.Timestamp | None, pd.Timestamp | None, str]:
    """Resolve the time window, if the question names one."""
    today = (today or pd.Timestamp.today()).normalize()

    for phrase, months_back in _RELATIVE.items():
        if phrase in text:
            period = pd.Period(today, freq="M") - months_back
            return (
                period.to_timestamp(),
                period.to_timestamp(how="end").normalize(),
                period.strftime("%B %Y"),
            )

    if re.search(r"\b(this|current)\s+year\b", text):
        return (
            pd.Timestamp(today.year, 1, 1),
            pd.Timestamp(today.year, 12, 31),
            str(today.year),
        )
    if re.search(r"\blast\s+year\b", text):
        year = today.year - 1
        return pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31), str(year)

    match = re.search(r"\blast\s+(\d{1,2})\s+months?\b", text)
    if match:
        months = int(match.group(1))
        start = (pd.Period(today, freq="M") - (months - 1)).to_timestamp()
        return start, today, f"the last {months} months"

    match = re.search(r"\blast\s+(\d{1,3})\s+days?\b", text)
    if match:
        days = int(match.group(1))
        return today - pd.Timedelta(days=days), today, f"the last {days} days"

    # A named month, optionally with a year.
    for name, number in sorted(_MONTHS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{name}\b", text):
            year_match = re.search(rf"\b{name}\b\s*(\d{{4}})", text)
            year = int(year_match.group(1)) if year_match else today.year
            # A month later in the calendar than today, with no year given,
            # means last year: "December" asked in March is not nine months off.
            if not year_match and number > today.month:
                year -= 1
            period = pd.Period(year=year, month=number, freq="M")
            return (
                period.to_timestamp(),
                period.to_timestamp(how="end").normalize(),
                period.strftime("%B %Y"),
            )

    return None, None, ""


def _detect_category(text: str) -> str | None:
    """Match a category by name or by a common informal synonym."""
    catalogue = load_categories()

    synonyms: dict[str, list[str]] = {
        "Food & dining": ["food", "dining", "restaurant", "restaurants", "eating out", "takeaway"],
        "Groceries": ["groceries", "grocery", "supermarket"],
        "Transport": ["transport", "travel to work", "cabs", "cab", "taxi", "uber", "ola", "commute"],
        "Travel": ["travel", "trips", "trip", "flights", "flight", "holiday", "vacation", "hotels"],
        "Shopping": ["shopping", "clothes", "clothing"],
        "Bills & utilities": ["bills", "utilities", "electricity", "recharge", "broadband"],
        "Rent & housing": ["rent", "housing", "maintenance"],
        "Subscriptions & entertainment": [
            "subscriptions", "subscription", "entertainment", "streaming", "movies",
        ],
        "Health": ["health", "medical", "medicine", "doctor", "pharmacy", "hospital"],
        "Education": ["education", "courses", "course", "tuition", "fees"],
        "EMI & loans": ["emi", "emis", "loan", "loans", "instalment", "installment"],
        "Investments": ["investments", "investment", "sip", "mutual funds", "stocks"],
        "Transfers (people)": ["transfers", "sent to friends", "sent money"],
        "Cash": ["cash", "atm", "withdrawals", "withdrawal"],
        "Income": ["income", "salary", "earnings"],
    }

    # Exact category names win, so "Travel" beats Transport's "travel to work".
    for name in catalogue.names:
        if name.lower() in text:
            return name

    best: tuple[int, str] | None = None
    for name, words in synonyms.items():
        if catalogue.get(name) is None:
            continue
        for word in words:
            if re.search(rf"\b{re.escape(word)}\b", text) and (
                best is None or len(word) > best[0]
            ):
                best = (len(word), name)
    return best[1] if best else None


def _detect_merchant(text: str, known: set[str]) -> str | None:
    """Match a merchant from the dictionary or from the data itself."""
    candidates = sorted(known, key=len, reverse=True)
    for name in candidates:
        if len(name) < 3:
            continue
        if re.search(rf"\b{re.escape(name.lower())}\b", text):
            return name
    return None


def parse_question(
    question: str,
    *,
    known_merchants: set[str] | None = None,
    today: pd.Timestamp | None = None,
) -> Question:
    """Turn a question into a filter."""
    text = " ".join(question.lower().split())

    metric = _detect_metric(text)
    start, end, period_label = _detect_period(text, today=today)
    category = _detect_category(text)

    merchants = set(known_merchants or set())
    merchants |= {name.upper() for name in load_merchants().categories}
    merchant = _detect_merchant(text, merchants)

    # A merchant that is also a category word ("travel") should not count as
    # both; the category reading is the broader and usually intended one.
    if merchant and category and merchant.lower() in text and category.lower() in text:
        merchant = None

    direction = CREDIT if _INCOME_WORDS.search(text) else DEBIT
    if category == "Income":
        direction = CREDIT

    # Anything left over after removing what was understood: used to decide
    # whether the question was read or merely pattern-matched.
    consumed = set()
    if category:
        consumed |= set(category.lower().replace("&", " ").split())
    if merchant:
        consumed |= set(merchant.lower().split())
    if period_label:
        consumed |= set(period_label.lower().split())
    leftover = [
        word
        for word in re.findall(r"[a-z]{3,}", text)
        if word not in _STOPWORDS and word not in consumed
    ]

    return Question(
        metric=metric,
        category=category,
        merchant=merchant,
        start=start,
        end=end,
        period_label=period_label,
        direction=direction,
        unmatched_terms=leftover,
    )


# --------------------------------------------------------------------------- #
# Answering
# --------------------------------------------------------------------------- #


def _describe_filter(parsed: Question) -> str:
    """The filter, written as the pandas expression it is."""
    clauses = [f"direction == {parsed.direction!r}"]
    if parsed.category:
        clauses.append(f"category == {parsed.category!r}")
    if parsed.merchant:
        clauses.append(f"merchant == {parsed.merchant!r}")
    if parsed.start is not None and parsed.end is not None:
        clauses.append(
            f"date >= '{parsed.start:%Y-%m-%d}' and date <= '{parsed.end:%Y-%m-%d}'"
        )
    return "df[" + " & ".join(f"({c})" for c in clauses) + "]"


def _apply(df: pd.DataFrame, parsed: Question) -> pd.DataFrame:
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"])

    if "direction" in work.columns:
        work = work[work["direction"] == parsed.direction]

    # "Spending" means consumption, matching what the dashboard shows. An SIP
    # or a transfer to your own savings is money that moved, not money spent,
    # and counting it here would make this page disagree with every other one.
    # A question that names such a category explicitly still gets an answer,
    # because then it is what was asked for.
    if (
        parsed.direction == DEBIT
        and parsed.category is None
        and parsed.merchant is None
        and "category" in work.columns
    ):
        catalogue = load_categories()
        work = work[
            work["category"].map(lambda c: catalogue.kind_of(str(c)) == EXPENSE)
        ]

    if parsed.category and "category" in work.columns:
        work = work[work["category"] == parsed.category]
    if parsed.merchant and "merchant" in work.columns:
        work = work[work["merchant"].fillna("").str.upper() == parsed.merchant.upper()]
    if parsed.start is not None:
        work = work[work["date"] >= parsed.start]
    if parsed.end is not None:
        work = work[work["date"] <= parsed.end]
    return work


def _subject(parsed: Question) -> str:
    parts = []
    if parsed.merchant:
        parts.append(f"at {parsed.merchant}")
    elif parsed.category:
        parts.append(f"on {parsed.category}")
    if parsed.period_label:
        parts.append(f"in {parsed.period_label}")
    return " ".join(parts)


def _not_understood(question: str, parsed: Question) -> Answer:
    return Answer(
        question=question,
        text=(
            "I could not read that question. I can answer questions about a "
            "category, a merchant, and a time period - for example: 'how much "
            "did I spend on groceries last month', 'what did I pay Swiggy in "
            "October', 'how many transactions in the last 30 days', or 'break "
            "down my spending last month'."
        ),
        understood=False,
        notes=(
            [f"Words I did not recognise: {', '.join(parsed.unmatched_terms[:6])}"]
            if parsed.unmatched_terms
            else []
        ),
    )


def ask(
    df: pd.DataFrame,
    question: str,
    *,
    today: pd.Timestamp | None = None,
) -> Answer:
    """Answer one question about the transactions."""
    if not question or not question.strip():
        return Answer(question=question, text="Ask a question.", understood=False)

    if df.empty:
        return Answer(
            question=question,
            text="There are no transactions to answer from yet.",
            understood=False,
        )

    known = set(df["merchant"].dropna().astype(str).str.upper()) if "merchant" in df else set()
    parsed = parse_question(question, known_merchants=known, today=today)

    # Nothing to filter on and nothing to group by: the question was not read,
    # and answering it would mean inventing a subject.
    if (
        parsed.category is None
        and parsed.merchant is None
        and parsed.period_label == ""
        and parsed.metric not in {BREAKDOWN, LARGEST}
    ):
        return _not_understood(question, parsed)

    rows = _apply(df, parsed)
    query = _describe_filter(parsed)
    subject = _subject(parsed)
    verb = "received" if parsed.direction == CREDIT else "spent"

    if rows.empty:
        return Answer(
            question=question,
            text=f"Nothing {verb} {subject}.".replace("  ", " ").strip(),
            value=0.0,
            query=query,
            n=0,
        )

    amounts = pd.to_numeric(rows["amount"], errors="coerce").dropna()

    if parsed.metric == COUNT:
        return Answer(
            question=question,
            text=f"{_plural(len(rows))} {subject}.".replace("  ", " ").strip(),
            value=float(len(rows)),
            table=_listing(rows),
            query=query,
            n=len(rows),
        )

    if parsed.metric == AVERAGE:
        mean = float(amounts.mean())
        median = float(amounts.median())
        note = (
            "The median is well below the mean, so a few large transactions are "
            "pulling the average up."
            if mean > median * 1.5
            else ""
        )
        return Answer(
            question=question,
            text=(
                f"On average Rs {mean:,.0f} {subject}, across "
                f"{_plural(len(rows))}. The median is Rs {median:,.0f}."
            ).replace("  ", " "),
            value=mean,
            table=_listing(rows),
            query=query,
            n=len(rows),
            notes=[note] if note else [],
        )

    if parsed.metric == LARGEST:
        top = rows.loc[amounts.idxmax()]
        return Answer(
            question=question,
            text=(
                f"The largest was Rs {float(top['amount']):,.0f} at "
                f"{top.get('merchant') or 'an unknown merchant'} on "
                f"{top['date']:%d %B %Y}."
            ),
            value=float(top["amount"]),
            table=_listing(rows.loc[amounts.sort_values(ascending=False).index[:10]]),
            query=query,
            n=len(rows),
        )

    if parsed.metric == BREAKDOWN:
        grouped = (
            rows.groupby("category")["amount"]
            .agg(["sum", "count"])
            .sort_values("sum", ascending=False)
        )
        total = float(grouped["sum"].sum())
        table = pd.DataFrame(
            {
                "Category": grouped.index,
                "Amount": grouped["sum"].round(2),
                "Share": (grouped["sum"] / total).map(lambda v: f"{v:.0%}"),
                "Transactions": grouped["count"],
            }
        )
        biggest = grouped.index[0]
        return Answer(
            question=question,
            text=(
                f"Rs {total:,.0f} {verb} {subject}, across "
                f"{len(grouped)} categories. The largest is {biggest} at "
                f"Rs {float(grouped['sum'].iloc[0]):,.0f}."
            ).replace("  ", " "),
            value=total,
            table=table,
            query=query + ".groupby('category')['amount'].sum()",
            n=len(rows),
        )

    if parsed.metric == LIST:
        return Answer(
            question=question,
            text=f"{_plural(len(rows))} {subject}.".replace("  ", " ").strip(),
            value=float(amounts.sum()),
            table=_listing(rows),
            query=query,
            n=len(rows),
        )

    total = float(amounts.sum())
    return Answer(
        question=question,
        text=(
            f"Rs {total:,.0f} {verb} {subject}, across {_plural(len(rows))}."
        ).replace("  ", " "),
        value=total,
        table=_listing(rows),
        query=query,
        n=len(rows),
    )


def _listing(rows: pd.DataFrame, *, limit: int = 50) -> pd.DataFrame:
    """The matching transactions, so the number can be checked against them."""
    columns: dict[str, Any] = {"Date": rows["date"].dt.date}
    if "merchant" in rows.columns:
        columns["Merchant"] = rows["merchant"].fillna("")
    if "category" in rows.columns:
        columns["Category"] = rows["category"]
    columns["Amount"] = pd.to_numeric(rows["amount"], errors="coerce")
    if "narration" in rows.columns:
        columns["Narration"] = rows["narration"]
    return pd.DataFrame(columns).sort_values("Date", ascending=False).head(limit)


EXAMPLE_QUESTIONS = [
    "How much did I spend on groceries last month?",
    "What did I pay Swiggy in November?",
    "Break down my spending last month",
    "What was my largest transaction last month?",
    "How many transactions in the last 30 days?",
    "What do I usually spend on transport?",
    "How much did I earn last month?",
]

__all__ = ["EXAMPLE_QUESTIONS", "Answer", "Question", "ask", "parse_question"]
