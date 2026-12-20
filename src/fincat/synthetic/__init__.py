"""Synthetic statement generation.

Two jobs, both essential because no public dataset of Indian bank narrations
exists and real statements must never be committed:

* ``statements`` builds whole fake statements (CSV/PDF) for the demo and tests
* ``narrations`` renders one transaction in a given bank's narration format
"""

from __future__ import annotations

from fincat.synthetic.narrations import (
    BANK_NARRATION_TEMPLATES,
    render_narration,
)
from fincat.synthetic.statements import (
    SyntheticProfile,
    generate_statement,
    write_csv,
)

__all__ = [
    "BANK_NARRATION_TEMPLATES",
    "SyntheticProfile",
    "generate_statement",
    "render_narration",
    "write_csv",
]
