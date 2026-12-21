"""Train and evaluate the categorizer.

    python scripts/train_categorizer.py
    python scripts/train_categorizer.py --model lightgbm
    python scripts/train_categorizer.py --real data/labeled/labeled.csv

Reports macro-F1 overall and split by seen versus unseen merchants, the
calibration error, and how well the confidence threshold sorts the review queue.
The unseen-merchant score is the one that matters: the rule layer already
handles merchants in the dictionary, so the model exists for the rest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fincat.categorize.dataset import (
    LabeledDataset,
    build_synthetic_dataset,
    split_by_merchant,
)
from fincat.categorize.evaluate import (
    calibration,
    evaluate,
    review_queue_quality,
    text_report,
    top_confusions,
)
from fincat.categorize.models import model_dir, train_model
from fincat.config import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(load_settings().get("categorizer.model", "tfidf_lr")),
        choices=["tfidf_lr", "lightgbm"],
        help="Defaults to categorizer.model in configs/settings.yaml.",
    )
    parser.add_argument("--per-merchant", type=int, default=14)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument(
        "--real",
        type=Path,
        default=None,
        help="CSV of hand-labeled real transactions, used as an extra honest test set.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Where to save the model.")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    print("Building the synthetic training set...")
    dataset = build_synthetic_dataset(n_per_merchant=args.per_merchant, seed=args.seed)
    print(f"  {dataset.describe()}")

    # Hold out whole merchants, not random rows: with every merchant seen during
    # training the model only has to memorise names, which flatters the score.
    train_set, unseen_set = split_by_merchant(
        dataset, test_fraction=args.test_fraction, seed=args.seed
    )
    print(f"  train: {len(train_set)}  held-out merchants: {len(unseen_set)}")

    print(f"\nTraining {args.model}...")
    model = train_model(train_set, model_name=args.model, random_state=args.seed)
    print(f"  {len(model.classes)} classes")

    results = {}

    # The two kinds of held-out merchant measure different things and must not
    # be averaged together.
    #
    # An unseen *brand* (ZEPTO, CROMA) carries no generalisable signal: the name
    # is arbitrary, so there is nothing to infer from it. That case belongs to
    # the merchant dictionary, which answers it exactly and instantly. A low
    # score here is expected and is not a model defect.
    #
    # An unseen *small business* (SHREE GANESH MEDICAL STORE) does carry signal,
    # in the words. This is the case the model exists for, and the only one
    # where its score reflects something the rule layer cannot already do.
    brand_sources = {"synthetic", "synthetic_person", "synthetic_atm"}
    unseen_frame = unseen_set.frame
    unseen_brands = unseen_frame[unseen_frame["source"].isin(brand_sources)]
    unseen_tail = unseen_frame[~unseen_frame["source"].isin(brand_sources)]

    print("\n--- Unseen small businesses (what the model is for) ---")
    if unseen_tail.empty:
        print("  none in the held-out split")
    else:
        tail_result = evaluate(
            model,
            LabeledDataset(unseen_tail.reset_index(drop=True)),
            label="unseen_small_business",
        )
        print(text_report(tail_result))
        results["unseen_small_business"] = tail_result.to_dict()

    print("\n--- Unseen brand names (the dictionary's job, not the model's) ---")
    if unseen_brands.empty:
        print("  none in the held-out split")
    else:
        brand_result = evaluate(
            model,
            LabeledDataset(unseen_brands.reset_index(drop=True)),
            label="unseen_brands",
        )
        print(f"  {brand_result.summary()}")
        print(
            "  An arbitrary brand name carries no signal to generalise from; "
            "these are resolved by the dictionary, not the model."
        )
        results["unseen_brands"] = brand_result.to_dict()

    print("\n--- All held-out merchants combined ---")
    unseen_result = evaluate(model, unseen_set, label="unseen_merchants")
    print(f"  {unseen_result.summary()}")
    results["unseen_merchants"] = unseen_result.to_dict()

    print("\n--- Training merchants (memorisation check) ---")
    seen_result = evaluate(model, train_set, label="seen_merchants")
    print(f"  {seen_result.summary()}")
    results["seen_merchants"] = seen_result.to_dict()

    if "unseen_small_business" in results:
        gap = seen_result.macro_f1 - float(results["unseen_small_business"]["macro_f1"])
        print(f"\n  Generalisation gap on small businesses: {gap:.3f}")
        if gap > 0.25:
            print(
                "  Large gap: the model is leaning on names it has memorised "
                "rather than the words that carry the category."
            )

    print("\n--- Calibration ---")
    calibration_result = calibration(model, unseen_set)
    _ = tail_result if not unseen_tail.empty else None
    print(f"  {calibration_result.describe()}")
    results["calibration_ece"] = round(calibration_result.ece, 4)

    print("\n--- Review queue ---")
    queue = review_queue_quality(model, unseen_set)
    print(
        f"  threshold {queue['threshold']:.2f}: flags {queue['fraction_flagged']:.1%} "
        f"of rows and catches {queue['errors_caught']:.1%} of the errors"
    )
    print(
        f"  error rate below threshold {queue['error_rate_below']:.1%} "
        f"vs above {queue['error_rate_above']:.1%}"
    )
    results["review_queue"] = {k: round(v, 4) for k, v in queue.items()}

    print("\n--- Most common confusions ---")
    confusions = top_confusions(model, unseen_set, k=8)
    if confusions.empty:
        print("  none")
    else:
        for row in confusions.itertuples(index=False):
            print(f"  {row.true_category} -> {row.predicted}: {row.count}")

    if args.real is not None:
        if not args.real.is_file():
            print(f"\nNo real labeled data at {args.real}; skipping.")
        else:
            print("\n--- Real hand-labeled transactions ---")
            real_set = LabeledDataset.from_csv(args.real)
            real_result = evaluate(model, real_set, label="real")
            print(text_report(real_result))
            results["real"] = real_result.to_dict()

    if not args.no_save:
        directory = args.out or model_dir()
        model.meta["evaluation"] = results
        path = model.save(directory)
        print(f"\nSaved the model to {path}")
        print(json.dumps(results, indent=2, default=str))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
