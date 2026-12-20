"""Transaction categorization: rules, training data and the ML model."""

from __future__ import annotations

from fincat.categorize.dataset import (
    LabeledDataset,
    build_synthetic_dataset,
    build_text_feature,
)

__all__ = [
    "LabeledDataset",
    "build_synthetic_dataset",
    "build_text_feature",
]
