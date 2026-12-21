"""Evaluate the categorizer on real, hand-labelled transactions.

    python scripts/evaluate_real.py data/labeled/label-set-2026-12-21.csv

This is the measurement that the synthetic numbers cannot substitute for. It
reports three things that are routinely conflated and should not be:

1. **The whole system**, rules and dictionary and model together, which is what
   a user actually experiences.
2. **Each layer separately.** If the dictionary settles 80% of rows at 99%
   accuracy and the model gets 70% of the remaining 20%, the headline figure is
   94% and the model's contribution is nearly invisible in it. Both facts
   matter and the average hides one of them.
3. **Per stratum**, because the labelling sheet deliberately over-samples
   low-confidence rows. Averaging a skewed sample gives a number that describes
   no population. Where the sheet records its strata, this re-weights back to
   the real distribution and prints both figures.

It also compares against the synthetic measurement, because the gap between the
two is the thing worth knowing: a small gap means the generator is
representative, and a large one means it is not and says which categories are
responsible.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, f1_score  # noqa: E402

from fincat.categorize.predict import Categorizer  # noqa: E402
from fincat.config import load_categories  # noqa: E402
from fincat.schema import SOURCE_MODEL, SOURCE_RULE  # noqa: E402

#: Share of the real population each stratum represents, for re-weighting.
#: Taken from the sheet's own generation proportions; see make_label_set.py.
POPULATION_SHARE = {"low": 0.30, "medium": 0.15, "high": 0.55}


def _load_sheet(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"narration", "true_category", "amount"}
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")

    frame["true_category"] = frame["true_category"].fillna("").astype(str).str.strip()
    labelled = frame[frame["true_category"] != ""].copy()
    if labelled.empty:
        raise SystemExit(
            f"No rows in {path} have a true_category. Fill the column in first."
        )

    catalogue = load_categories()
    unknown = sorted(set(labelled["true_category"]) - set(catalogue.names))
    if unknown:
        raise SystemExit(
            f"These labels are not categories: {unknown}\n"
            f"Valid categories: {catalogue.names}"
        )
    return labelled


def _categorize(frame: pd.DataFrame) -> pd.DataFrame:
    """Run the live three-layer categorizer over the labelled rows."""
    from fincat.features.narration import add_features

    work = frame.copy()
    if "direction" not in work.columns:
        work["direction"] = "DEBIT"
    if "date" not in work.columns:
        work["date"] = pd.Timestamp.today()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")

    work = add_features(work)
    # The stored prediction is not reused: it may have come from an older model,
    # and the point is to measure the categorizer as it stands now.
    work = work.drop(columns=["category", "category_source", "confidence"], errors="ignore")
    return Categorizer.load().categorize_frame(work)


def _scores(truth: pd.Series, predicted: pd.Series) -> dict[str, float]:
    return {
        "n": int(len(truth)),
        "accuracy": float((truth.values == predicted.values).mean()),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predicted, average="weighted", zero_division=0)),
    }


def _print_block(title: str, scores: dict[str, float], *, indent: str = "  ") -> None:
    print(f"{title}")
    print(
        f"{indent}n={scores['n']}  accuracy={scores['accuracy']:.3f}  "
        f"macro-F1={scores['macro_f1']:.3f}  weighted-F1={scores['weighted_f1']:.3f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path, help="The filled-in labelling CSV.")
    parser.add_argument(
        "--compare",
        type=Path,
        default=Path("models/categorizer.meta.json"),
        help="Training metadata to compare the synthetic figure against.",
    )
    parser.add_argument("--json", type=Path, default=None, help="Write the result as JSON.")
    args = parser.parse_args()

    labelled = _load_sheet(args.sheet)
    print(f"Evaluating on {len(labelled)} hand-labelled transactions from {args.sheet}")
    print()

    scored = _categorize(labelled)
    truth = labelled["true_category"].reset_index(drop=True)
    predicted = scored["category"].astype(str).reset_index(drop=True)
    source = scored["category_source"].astype(str).reset_index(drop=True)

    result: dict[str, object] = {"sheet": str(args.sheet), "n_labelled": len(labelled)}

    # --- the whole system -------------------------------------------------
    overall = _scores(truth, predicted)
    result["overall"] = overall
    _print_block("WHOLE SYSTEM (rules + dictionary + model)", overall)
    print()

    # --- each layer on its own -------------------------------------------
    print("BY LAYER")
    by_layer: dict[str, dict[str, float]] = {}
    for label, mask in (
        ("Rules and dictionary", source.isin([SOURCE_RULE, "MERCHANT", "KEYWORD"])),
        ("Model", source == SOURCE_MODEL),
    ):
        if not mask.any():
            print(f"  {label}: no rows")
            continue
        layer = _scores(truth[mask], predicted[mask])
        layer["share_of_rows"] = float(mask.mean())
        by_layer[label] = layer
        print(
            f"  {label}: {mask.sum()} rows ({mask.mean():.0%} of the sheet), "
            f"accuracy={layer['accuracy']:.3f}, macro-F1={layer['macro_f1']:.3f}"
        )
    result["by_layer"] = by_layer
    print(
        "  The system figure above is dominated by whichever layer handles most\n"
        "  rows. These two are what it is made of."
    )
    print()

    # --- per stratum, and re-weighted ------------------------------------
    if "stratum" in labelled.columns:
        print("BY CONFIDENCE STRATUM")
        strata = labelled["stratum"].reset_index(drop=True)
        by_stratum: dict[str, dict[str, float]] = {}
        for name in sorted(set(strata)):
            mask = strata == name
            if not mask.any():
                continue
            band = _scores(truth[mask], predicted[mask])
            by_stratum[name] = band
            print(
                f"  {name}: {mask.sum()} rows, accuracy={band['accuracy']:.3f}, "
                f"macro-F1={band['macro_f1']:.3f}"
            )
        result["by_stratum"] = by_stratum

        weighted = sum(
            by_stratum[name]["accuracy"] * share
            for name, share in POPULATION_SHARE.items()
            if name in by_stratum
        )
        covered = sum(share for name, share in POPULATION_SHARE.items() if name in by_stratum)
        if covered:
            estimate = weighted / covered
            result["population_weighted_accuracy"] = float(estimate)
            print()
            print(f"  Re-weighted to the real distribution: accuracy={estimate:.3f}")
            print(
                "  The sheet over-samples low-confidence rows on purpose, so the\n"
                "  figure above the line understates real accuracy. This is the\n"
                "  one to quote."
            )
        print()

    # --- where it goes wrong ---------------------------------------------
    print("PER CATEGORY")
    report = classification_report(
        truth, predicted, zero_division=0, output_dict=True
    )
    rows = [
        (name, scores["precision"], scores["recall"], scores["f1-score"], int(scores["support"]))
        for name, scores in report.items()
        if isinstance(scores, dict) and name not in {"accuracy", "macro avg", "weighted avg"}
    ]
    rows.sort(key=lambda r: r[3])
    print(f"  {'category':34s} {'prec':>6s} {'recall':>7s} {'F1':>6s} {'n':>5s}")
    for name, precision, recall, f1, support in rows:
        print(f"  {name:34s} {precision:6.2f} {recall:7.2f} {f1:6.2f} {support:5d}")
    result["per_category"] = {r[0]: {"precision": r[1], "recall": r[2], "f1": r[3], "n": r[4]} for r in rows}
    print()

    wrong = pd.DataFrame(
        {
            "narration": labelled["narration"].reset_index(drop=True),
            "truth": truth,
            "predicted": predicted,
            "source": source,
        }
    )
    wrong = wrong[wrong["truth"] != wrong["predicted"]]
    if not wrong.empty:
        print(f"MISTAKES ({len(wrong)})")
        for _, row in wrong.head(25).iterrows():
            print(f"  {str(row['narration'])[:58]:58s}")
            print(f"    said {row['predicted']} ({row['source']}), should be {row['truth']}")
        if len(wrong) > 25:
            print(f"  ... and {len(wrong) - 25} more")
        print()

    # --- against the synthetic figure -------------------------------------
    if args.compare.is_file():
        meta = json.loads(args.compare.read_text(encoding="utf-8"))
        synthetic = (
            meta.get("evaluation", {}).get("unseen_small_business", {}).get("macro_f1")
            or meta.get("macro_f1")
        )
        if synthetic:
            gap = float(synthetic) - overall["macro_f1"]
            result["synthetic_macro_f1"] = float(synthetic)
            result["synthetic_to_real_gap"] = gap
            print("SYNTHETIC VERSUS REAL")
            print(f"  synthetic macro-F1: {float(synthetic):.3f}")
            print(f"  real macro-F1:      {overall['macro_f1']:.3f}")
            print(f"  gap:                {gap:+.3f}")
            print()
            if gap > 0.15:
                print(
                    "  A gap this large means the generator is not representative.\n"
                    "  The per-category table above says which categories are\n"
                    "  responsible; those are the ones whose narration templates or\n"
                    "  amount distributions need work. Do not quote the synthetic\n"
                    "  figure as accuracy until it closes."
                )
            else:
                print(
                    "  The generator is a reasonable stand-in for real statements on\n"
                    "  this sample. The real figure is still the one to quote."
                )
            print()

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"Wrote {args.json}")

    if len(labelled) < 150:
        print(
            f"NOTE: {len(labelled)} labelled rows is a small sample. Per-category\n"
            "figures for rare categories rest on a handful of examples each, so\n"
            "treat them as indicative. 300 or more makes the macro average stable."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
