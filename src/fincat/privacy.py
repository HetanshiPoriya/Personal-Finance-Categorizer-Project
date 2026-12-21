"""Scrubbing identifying details out of an export.

``configs/settings.yaml`` has carried ``privacy.anonymize_on_export: true``
since the scaffolding, and nothing read it: every CSV and PDF left the app with
the raw bank narration in it. A bank narration is the most identifying field in
the whole table - it carries counterparty names, UPI handles and reference
numbers - so a setting that claims to anonymize an export and does nothing is
worse than no setting at all, because it invites someone to share a file
believing it has been scrubbed.

What is removed, and why each one:

- **Narration** for person-to-person transfers. ``UPI/DR/412345/PRIYA SHARMA``
  names a real individual who never agreed to be in the file. Narrations for
  businesses are kept: ``NETFLIX.COM`` identifies a company, not a person, and
  removing it would make the export useless for checking a categorization.
- **The local part of a personal UPI handle.** ``priya.sharma@okaxis`` becomes
  ``<person-1>@okaxis``. The bank suffix stays because it says nothing about
  who the person is and is useful for spotting a mis-parse.
- **Merchant names that are really people's names**, replaced by the same
  pseudonym, so repeat transfers to one person stay linkable without naming
  them.
- **Reference numbers** (``counterparty_ref``), which tie a row back to a
  specific record in the bank's own system.
- **The account mask.** Four digits is not much, but combined with a bank name
  and a date range it narrows things considerably.
- **``txn_id``**, which is a hash of the narration among other things, so it is
  re-derived rather than carried across.

Amounts, dates, categories, modes and the recurring/anomaly flags are all kept.
They are what the export is for, and none of them names anybody.

Pseudonyms are stable within one export and meaningless across exports: the
counter restarts every call, so ``<person-1>`` in one file and ``<person-1>``
in another are not the same individual.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import pandas as pd

#: Columns emptied outright, because they identify a row or an account rather
#: than describing what was bought.
CLEARED_COLUMNS: tuple[str, ...] = ("counterparty_ref", "account_mask")

#: What a redacted person-to-person narration is replaced with.
PERSON_NARRATION = "<person-to-person transfer, narration removed>"


@dataclass
class AnonymizationReport:
    """What a scrub actually changed, so it can be shown to the person."""

    rows: int = 0
    narrations_redacted: int = 0
    handles_masked: int = 0
    merchants_pseudonymized: int = 0
    people: int = 0
    columns_cleared: list[str] = field(default_factory=list)

    @property
    def changed_anything(self) -> bool:
        return bool(
            self.narrations_redacted
            or self.handles_masked
            or self.merchants_pseudonymized
            or self.columns_cleared
        )

    def summary(self) -> str:
        """One human-readable sentence, in the style of the anomaly reasons."""
        if not self.changed_anything:
            return (
                f"Nothing needed removing: none of the {self.rows} rows involved "
                "an individual, and no reference numbers were present."
            )
        parts: list[str] = []
        if self.narrations_redacted:
            parts.append(
                f"{self.narrations_redacted} person-to-person narration(s) removed"
            )
        if self.handles_masked:
            parts.append(f"{self.handles_masked} personal UPI handle(s) masked")
        if self.merchants_pseudonymized:
            parts.append(
                f"{self.merchants_pseudonymized} name(s) replaced by pseudonyms "
                f"covering {self.people} individual(s)"
            )
        if self.columns_cleared:
            parts.append(f"{', '.join(self.columns_cleared)} cleared")
        return f"Anonymized {self.rows} rows: " + "; ".join(parts) + "."


def _is_person_row(value: object) -> bool:
    """Tolerant truth test: the column may be missing, NA or a string."""
    if value is None or value is pd.NA:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return False
    except (TypeError, ValueError):
        return False
    return bool(value)


def anonymize_frame(
    df: pd.DataFrame,
    *,
    rehash_ids: bool = True,
) -> tuple[pd.DataFrame, AnonymizationReport]:
    """Return a scrubbed copy of ``df`` and a report of what changed.

    The input is never modified. A column that is absent is skipped rather than
    created, so this works on a partial view as well as the full schema.
    """
    out = df.copy()
    report = AnonymizationReport(rows=len(out))
    if out.empty:
        return out, report

    person_flags = (
        out["is_person"].map(_is_person_row)
        if "is_person" in out.columns
        else pd.Series(False, index=out.index)
    )

    # Stable pseudonym per individual, keyed on whatever names them.
    pseudonyms: dict[str, str] = {}

    def pseudonym_for(key: str) -> str:
        key = key.strip().upper()
        if key not in pseudonyms:
            pseudonyms[key] = f"<person-{len(pseudonyms) + 1}>"
        return pseudonyms[key]

    # Work out each person-row's identity key before anything is overwritten.
    identity: dict[int, str] = {}
    for position, (index, is_person) in enumerate(person_flags.items()):
        if not is_person:
            continue
        key = ""
        for column in ("upi_handle", "merchant", "merchant_raw"):
            if column in out.columns:
                value = out.at[index, column]
                if isinstance(value, str) and value.strip():
                    key = value.split("@")[0] if column == "upi_handle" else value
                    break
        identity[index] = pseudonym_for(key or f"row-{position}")

    if "narration" in out.columns:
        mask = person_flags & out["narration"].notna()
        report.narrations_redacted = int(mask.sum())
        out.loc[mask, "narration"] = PERSON_NARRATION

    if "upi_handle" in out.columns:
        masked = 0
        for index, is_person in person_flags.items():
            handle = out.at[index, "upi_handle"]
            if not is_person or not isinstance(handle, str) or "@" not in handle:
                continue
            suffix = handle.split("@", 1)[1]
            out.at[index, "upi_handle"] = f"{identity[index]}@{suffix}"
            masked += 1
        report.handles_masked = masked

    for column in ("merchant", "merchant_raw"):
        if column not in out.columns:
            continue
        for index, is_person in person_flags.items():
            value = out.at[index, column]
            if not is_person or not isinstance(value, str) or not value.strip():
                continue
            out.at[index, column] = identity[index]
            report.merchants_pseudonymized += 1

    for column in CLEARED_COLUMNS:
        if column in out.columns and out[column].notna().any():
            out[column] = ""
            report.columns_cleared.append(column)

    if rehash_ids and "txn_id" in out.columns:
        out["txn_id"] = [
            hashlib.sha1(f"anon|{value}".encode()).hexdigest()[:16]
            for value in out["txn_id"].astype(str)
        ]

    report.people = len(pseudonyms)
    return out, report


__all__ = [
    "CLEARED_COLUMNS",
    "PERSON_NARRATION",
    "AnonymizationReport",
    "anonymize_frame",
]
