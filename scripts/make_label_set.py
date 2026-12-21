"""Build a hand-labelling sheet from your own statements.

This exists to close the project's one real gap. Rule 3 of the spec says to
evaluate on real, hand-labelled data, and every number measured so far comes
from synthetic data. The synthetic figures show that the pipeline works and
that the generalisation gap is closed; they are not evidence of accuracy on
real statements, and no amount of extra synthetic data will make them so.

    python scripts/make_label_set.py --n 300

Writes a CSV with one row per transaction and an empty ``true_category``
column. Fill it in, then run ``scripts/evaluate_real.py`` against it.

**Which rows it picks matters.** Labelling is expensive - it is your attention -
so sampling at random wastes most of it: 80% of transactions are settled by the
rule layers and are almost certainly right, so labelling them confirms what is
already known. The sheet is stratified instead:

- every category is represented, so a rare category cannot be invisible in the
  result,
- low-confidence rows are over-sampled, because that is where the errors are,
- but confident rows are included too, because a sheet made only of hard cases
  measures the hard cases rather than the system.

The proportions are recorded in the file, and ``evaluate_real.py`` reads them
back so it can report on each stratum separately rather than averaging a
deliberately skewed sample into one misleading number.

Nothing here is committed: the output goes to ``data/labeled/``, which is
gitignored, and it will contain your real merchants.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fincat.config import load_categories, load_settings  # noqa: E402
from fincat.storage.db import Database  # noqa: E402

#: Share of the sheet drawn from each confidence band.
STRATA = {
    "low": (0.00, 0.70, 0.45),
    "medium": (0.70, 0.90, 0.25),
    "high": (0.90, 1.01, 0.30),
}


def _stratified_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample across confidence bands, keeping every category represented."""
    frame = frame.copy()
    frame["confidence"] = pd.to_numeric(frame["confidence"], errors="coerce").fillna(0.0)

    picked: list[pd.DataFrame] = []

    # One row per category first, so nothing is missing from the result
    # entirely. A category with no examples cannot be scored, and a macro
    # average over the categories that happened to be sampled is not a macro
    # average.
    for _, group in frame.groupby("category"):
        picked.append(group.sample(1, random_state=seed))
    seeded = pd.concat(picked)
    remaining = frame.drop(seeded.index)
    budget = max(n - len(seeded), 0)

    bands = {
        name: remaining[
            (remaining["confidence"] >= low) & (remaining["confidence"] < high)
        ]
        for name, (low, high, _) in STRATA.items()
    }

    # Allocate by share, then redistribute what the short bands could not use.
    # Without the second pass, asking for 300 rows on a history that is mostly
    # high-confidence silently returns 116, which looks like a bug in the tool
    # rather than a property of the data.
    taken: dict[str, int] = {}
    for name, (_, _, share) in STRATA.items():
        taken[name] = min(int(round(budget * share)), len(bands[name]))

    shortfall = budget - sum(taken.values())
    while shortfall > 0:
        room = {
            name: len(bands[name]) - taken[name]
            for name in STRATA
            if len(bands[name]) - taken[name] > 0
        }
        if not room:
            break
        # Give the spare rows to the band with the most left, so the sheet
        # stays as close to the intended shape as the data allows.
        name = max(room, key=lambda k: room[k])
        give = min(shortfall, room[name])
        taken[name] += give
        shortfall -= give

    for name, count in taken.items():
        if count:
            chosen = bands[name].sample(count, random_state=seed).assign(stratum=name)
            picked.append(chosen)

    sheet = pd.concat(picked)
    if shortfall > 0:
        print(
            f"Note: only {len(sheet)} of the {n} requested rows are available "
            f"across the confidence bands."
        )
    sheet["stratum"] = sheet["stratum"].fillna("seeded")
    return sheet.sort_values("date")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=300, help="How many transactions to label (default 300)."
    )
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="Read transactions from a CSV instead of the database.",
    )
    args = parser.parse_args()

    if args.from_csv:
        frame = pd.read_csv(args.from_csv, parse_dates=["date"])
    else:
        database = Database.default()
        if not database.exists():
            print("No database yet. Import a statement first.", file=sys.stderr)
            return 1
        frame = database.load_transactions()

    if frame.empty:
        print("No transactions to label.", file=sys.stderr)
        return 1

    if len(frame) <= args.n:
        sheet = frame.assign(stratum="all").sort_values("date")
        print(f"Only {len(frame)} transactions stored, so all of them are included.")
    else:
        sheet = _stratified_sample(frame, args.n, args.seed)

    out = args.out or (
        load_settings().path("labeled_dir") / f"label-set-{pd.Timestamp.today():%Y-%m-%d}.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    # predicted_category is kept deliberately: hiding the prediction would make
    # labelling slower and this is not a blind study, it is an error hunt. The
    # risk is anchoring - agreeing with a prediction because it is there - so
    # it sits in the last column, away from the narration being read.
    columns = pd.DataFrame(
        {
            "txn_id": sheet["txn_id"],
            "date": sheet["date"].dt.date,
            "narration": sheet["narration"],
            "amount": sheet["amount"],
            "direction": sheet["direction"],
            "merchant": sheet["merchant"].fillna(""),
            "true_category": "",
            "stratum": sheet["stratum"],
            "predicted_category": sheet["category"],
            "predicted_source": sheet["category_source"],
            "predicted_confidence": sheet["confidence"].round(3),
        }
    )
    columns.to_csv(out, index=False)

    print(f"Wrote {out}")
    print(f"  {len(columns)} transactions to label")
    for name, count in columns["stratum"].value_counts().items():
        print(f"    {name}: {count}")
    print()
    print("Fill in true_category with one of:")
    for name in load_categories().names:
        print(f"    {name}")
    print()
    print("Leave a row blank to skip it. Then run:")
    # Quoted: this project's own path contains spaces and an ampersand, so an
    # unquoted path is a command that fails when pasted.
    print(f'    python scripts/evaluate_real.py "{out}"')
    print()
    print("This file contains your real merchants. data/labeled/ is gitignored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
