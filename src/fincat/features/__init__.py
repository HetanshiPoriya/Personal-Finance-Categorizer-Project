"""Feature extraction from transaction narrations."""

from __future__ import annotations

from fincat.features.merchant_normalizer import (
    MerchantMatch,
    clean_merchant,
    normalize_merchant,
)
from fincat.features.narration import (
    NarrationFeatures,
    add_features,
    detect_mode,
    extract_upi_handle,
    parse_narration,
)

__all__ = [
    "MerchantMatch",
    "NarrationFeatures",
    "add_features",
    "clean_merchant",
    "detect_mode",
    "extract_upi_handle",
    "normalize_merchant",
    "parse_narration",
]
