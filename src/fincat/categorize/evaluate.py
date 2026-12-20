"""Evaluating the categorizer.

Three decisions here are deliberate and worth stating:

* **Macro-F1, not accuracy.** The class distribution is extremely skewed - food
  and transport dominate, while Education or Health may be a handful of rows.
  Accuracy is maximised by ignoring the small categories, which is exactly the
  failure a budgeting app must not have. Macro-F1 weights every category
  equally, so a category the model never predicts drags the score down.
* **Seen versus unseen merchants, reported separately.** A single score hides
  whether the model learned the language or memorised the dictionary.
* **Calibration, not just correctness.** The UI routes low-confidence rows to a
  review queue; if the confidences are wrong, the queue is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from fincat.categorize.dataset import LabeledDataset
from fincat.categorize.models import CategoryModel


@dataclass
class EvaluationResult:
    """Scores for one model on one dataset."""

    macro_f1: float
    weighted_f1: float
    accuracy: float
    n: int
    #: Per-category precision, recall, F1 and support.
    per_category: pd.DataFrame
    #: Rows the model got wrong, for inspection.
    errors: pd.DataFrame = field(default_factory=pd.DataFrame)
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.label or 'eval'}: macro-F1 {self.macro_f1:.3f}, "
            f"accuracy {self.accuracy:.3f}, on {self.n} examples"
        )

    def worst_categories(self, k: int = 5) -> pd.DataFrame:
        """The categories the model handles least well."""
        present = self.per_category[self.per_category["support"] > 0]
        return present.nsmallest(k, "f1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "accuracy": round(self.accuracy, 4),
            "n": self.n,
            **self.meta,
        }


def evaluate(
    model: CategoryModel,
    dataset: LabeledDataset,
    *,
    label: str = "",
    keep_errors: int = 200,
) -> EvaluationResult:
    """Score a model on a dataset."""
    if len(dataset) == 0:
        raise ValueError("Cannot evaluate on an empty dataset")

    predictions = model.predict(dataset.X)
    predicted = [p.category for p in predictions]
    confidence = [p.confidence for p in predictions]
    truth = dataset.y.tolist()

    # Score over the union of labels, so a category the model never predicts
    # still appears with recall 0 instead of vanishing from the average.
    labels = sorted(set(truth) | set(predicted))

    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0
    )
    per_category = pd.DataFrame(
        {
            "category": labels,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    ).set_index("category")

    wrong = pd.DataFrame(
        {
            "text": dataset.frame["text"],
            "narration": dataset.frame.get("narration", dataset.frame["text"]),
            "merchant": dataset.frame.get("merchant", ""),
            "true_category": truth,
            "predicted": predicted,
            "confidence": confidence,
        }
    )
    errors = wrong[wrong["true_category"] != wrong["predicted"]].nlargest(
        keep_errors, "confidence"
    )

    return EvaluationResult(
        macro_f1=float(f1_score(truth, predicted, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(truth, predicted, average="weighted", zero_division=0)),
        accuracy=float(accuracy_score(truth, predicted)),
        n=len(dataset),
        per_category=per_category,
        errors=errors,
        label=label or dataset.meta.get("split", ""),
        meta={"mean_confidence": float(np.mean(confidence))},
    )


def evaluate_seen_vs_unseen(
    model: CategoryModel,
    dataset: LabeledDataset,
    *,
    training_merchants: set[str],
) -> dict[str, EvaluationResult]:
    """Score separately on merchants the model saw and merchants it did not.

    The gap between the two is the honest measure of generalisation. A model
    that scores 0.95 on seen merchants and 0.55 on unseen ones has memorised the
    dictionary, which the rule layer already does for free and faster.
    """
    is_seen = dataset.frame["merchant"].isin(training_merchants)

    results: dict[str, EvaluationResult] = {}
    for name, mask in (("seen_merchants", is_seen), ("unseen_merchants", ~is_seen)):
        subset = dataset.frame.loc[mask]
        if subset.empty:
            continue
        results[name] = evaluate(
            model, LabeledDataset(subset.reset_index(drop=True)), label=name
        )
    return results


def confusion(
    model: CategoryModel,
    dataset: LabeledDataset,
    *,
    normalize: bool = True,
) -> pd.DataFrame:
    """Confusion matrix, as a labeled DataFrame.

    Reading it is how the Groceries/Food overlap shows up: a grocery delivery
    and a food delivery look alike in the narration, and whether that confusion
    is symmetric says whether the fix belongs in the dictionary or the model.
    """
    predicted = [p.category for p in model.predict(dataset.X)]
    truth = dataset.y.tolist()
    labels = sorted(set(truth) | set(predicted))

    matrix = confusion_matrix(truth, predicted, labels=labels)
    if normalize:
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.zeros(matrix.shape, dtype=float)
        np.divide(matrix, row_totals, out=normalized, where=row_totals != 0)
        matrix = normalized

    return pd.DataFrame(matrix, index=labels, columns=labels)


def top_confusions(
    model: CategoryModel,
    dataset: LabeledDataset,
    *,
    k: int = 10,
) -> pd.DataFrame:
    """The most common ways the model is wrong, as true -> predicted pairs."""
    matrix = confusion(model, dataset, normalize=False)
    pairs: list[dict[str, Any]] = []
    for true_label in matrix.index:
        for predicted_label in matrix.columns:
            if true_label == predicted_label:
                continue
            count = int(matrix.loc[true_label, predicted_label])
            if count:
                pairs.append(
                    {
                        "true_category": true_label,
                        "predicted": predicted_label,
                        "count": count,
                    }
                )
    if not pairs:
        return pd.DataFrame(columns=["true_category", "predicted", "count"])
    return pd.DataFrame(pairs).nlargest(k, "count").reset_index(drop=True)


@dataclass
class CalibrationResult:
    """How well the model's confidence matches how often it is right."""

    #: One row per confidence bin: mean confidence, observed accuracy, count.
    bins: pd.DataFrame
    #: Expected calibration error: the support-weighted mean gap between them.
    ece: float

    @property
    def is_well_calibrated(self) -> bool:
        """Under 10 percentage points of average error.

        The review threshold is a probability, so a model claiming 0.9 while
        being right 0.6 of the time would fill the table with wrong categories
        that never get reviewed.
        """
        return self.ece < 0.10

    def describe(self) -> str:
        verdict = "well calibrated" if self.is_well_calibrated else "poorly calibrated"
        return f"Expected calibration error {self.ece:.3f} ({verdict})"


def calibration(
    model: CategoryModel,
    dataset: LabeledDataset,
    *,
    n_bins: int = 10,
) -> CalibrationResult:
    """Compare predicted confidence against observed accuracy."""
    predictions = model.predict(dataset.X)
    frame = pd.DataFrame(
        {
            "confidence": [p.confidence for p in predictions],
            "correct": [
                p.category == truth
                for p, truth in zip(predictions, dataset.y, strict=True)
            ],
        }
    )

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    frame["bin"] = pd.cut(frame["confidence"], bins=edges, include_lowest=True)

    grouped = frame.groupby("bin", observed=True).agg(
        mean_confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
        count=("correct", "size"),
    )
    grouped = grouped[grouped["count"] > 0]

    if grouped.empty:
        return CalibrationResult(bins=grouped, ece=0.0)

    gaps = (grouped["mean_confidence"] - grouped["accuracy"]).abs()
    ece = float((gaps * grouped["count"]).sum() / grouped["count"].sum())
    return CalibrationResult(bins=grouped.reset_index(), ece=ece)


def review_queue_quality(
    model: CategoryModel,
    dataset: LabeledDataset,
    *,
    threshold: float | None = None,
) -> dict[str, float]:
    """How well the confidence threshold separates right from wrong.

    The queue is only worth a person's time if errors concentrate below the
    threshold. ``error_rate_below`` should be much higher than
    ``error_rate_above``; if they are similar, the threshold is sorting nothing
    and the person is reviewing at random.
    """
    from fincat.config import load_settings

    if threshold is None:
        threshold = float(load_settings().get("categorizer.confidence_threshold", 0.70))

    predictions = model.predict(dataset.X)
    confidence = np.array([p.confidence for p in predictions])
    correct = np.array(
        [p.category == truth for p, truth in zip(predictions, dataset.y, strict=True)]
    )

    below = confidence < threshold
    above = ~below

    return {
        "threshold": float(threshold),
        "fraction_flagged": float(below.mean()),
        "error_rate_below": float((~correct[below]).mean()) if below.any() else 0.0,
        "error_rate_above": float((~correct[above]).mean()) if above.any() else 0.0,
        "errors_caught": (
            float((~correct & below).sum() / max((~correct).sum(), 1))
        ),
    }


def text_report(result: EvaluationResult) -> str:
    """A plain-text per-category report, for the training script's output."""
    lines = [result.summary(), ""]
    table = result.per_category.copy()
    table = table[table["support"] > 0].sort_values("f1")
    lines.append(f"{'category':<32}{'prec':>7}{'recall':>8}{'f1':>7}{'n':>7}")
    for category, row in table.iterrows():
        lines.append(
            f"{str(category):<32}{row['precision']:>7.2f}{row['recall']:>8.2f}"
            f"{row['f1']:>7.2f}{int(row['support']):>7}"
        )
    return "\n".join(lines)


def sklearn_report(model: CategoryModel, dataset: LabeledDataset) -> str:
    """scikit-learn's own report, kept for notebooks."""
    predicted = [p.category for p in model.predict(dataset.X)]
    return classification_report(dataset.y, predicted, zero_division=0)


__all__ = [
    "CalibrationResult",
    "EvaluationResult",
    "calibration",
    "confusion",
    "evaluate",
    "evaluate_seen_vs_unseen",
    "review_queue_quality",
    "sklearn_report",
    "text_report",
    "top_confusions",
]
