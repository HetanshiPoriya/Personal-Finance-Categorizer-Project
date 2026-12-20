"""Render a transaction as a bank would print it.

Each bank writes the same UPI payment differently. These templates reproduce the
formats, so synthetic training data teaches the categorizer to cope with all of
them rather than just one.

Every value here is fabricated. No real account, handle or reference appears.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

# UPI handle suffixes, by whether they belong to a business or an individual.
BUSINESS_HANDLES = (
    "@ybl",
    "@hdfcbank",
    "@icici",
    "@axisbank",
    "@sbi",
    "@yesbank",
    "@paytm",
    "@okicici",
)
PERSON_HANDLES = ("@ybl", "@oksbi", "@okhdfcbank", "@okaxis", "@paytm", "@apl", "@ibl")

BANK_CODES = ("HDFC", "YESB", "ICIC", "SBIN", "UTIB", "KKBK", "PYTM", "AXIS")

#: Fabricated person names used for peer transfers in synthetic data.
PERSON_NAMES = (
    "RAHUL SHARMA",
    "PRIYA MENON",
    "AMIT PATEL",
    "SNEHA IYER",
    "VIKRAM SINGH",
    "ANJALI DESAI",
    "KARTHIK RAO",
    "NEHA GUPTA",
    "ROHAN JOSHI",
    "MEERA NAIR",
    "ARJUN REDDY",
    "POOJA VERMA",
)

PAYMENT_NOTES = (
    "Payment from phone",
    "UPI",
    "Pay",
    "Paytm",
    "NA",
    "Food",
    "Split",
    "Rent share",
    "Transfer",
)

#: One template set per bank. ``{merchant}``, ``{handle}``, ``{ref}``,
#: ``{bankcode}``, ``{note}``, ``{city}``, ``{card}`` are filled in.
BANK_NARRATION_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "HDFC": {
        "UPI": (
            "UPI-{merchant}-{handle}-{bankcode}0000001-{ref}-{note}",
            "UPI/DR/{ref}/{merchant}/{bankcode}/{handle}/{note}",
        ),
        "CARD": (
            "POS {card} {merchant} {city}",
            "{merchant} {city} POS DEBIT",
        ),
        "NEFT": ("NEFT DR-{bankcode}0001234-{merchant}-{ref}",),
        "IMPS": ("IMPS-{ref}-{merchant}-{bankcode}-{note}",),
        "ATM": ("ATW-{card}-S1ANMU{ref}-{city}",),
        "ACH": ("ACH D- {merchant}-{ref}",),
        "INTEREST": ("CREDIT INTEREST CAPITALISED",),
        "CHARGES": ("AMB CHRG INCL GST FOR {note}",),
    },
    "SBI": {
        "UPI": (
            "TO TRANSFER-UPI/DR/{ref}/{merchant}/{bankcode}/{handle}/{note}",
            "BY TRANSFER-UPI/CR/{ref}/{merchant}/{bankcode}/{handle}/{note}",
        ),
        "CARD": ("POS/{merchant}/{city}/{card}",),
        "NEFT": ("TO TRANSFER-NEFT*{bankcode}0001234*{ref}*{merchant}",),
        "IMPS": ("TO TRANSFER-INB IMPS/{ref}/{merchant}",),
        "ATM": ("ATM WDL-ATM CASH {card} {city}",),
        "ACH": ("DEBIT-ACH/{merchant}/{ref}",),
        "INTEREST": ("CREDIT INTEREST",),
        "CHARGES": ("DEBIT-SMS CHARGES FOR {note}",),
    },
    "ICICI": {
        "UPI": (
            "UPI/{ref}/{note}/{merchant}/{bankcode}/{handle}",
            "UPI/{merchant}/{ref}/{handle}/{bankcode}",
        ),
        "CARD": ("VIN/{merchant}/{city}/{ref}",),
        "NEFT": ("NEFT-{bankcode}0001234-{merchant}-{ref}",),
        "IMPS": ("IMPS/{ref}/{merchant}/{note}",),
        "ATM": ("ATM/CASH/{card}/{city}",),
        "ACH": ("NACH/{merchant}/{ref}",),
        "INTEREST": ("CREDIT INTEREST CAPITALISED",),
        "CHARGES": ("DEBIT CARD ANNUAL FEE {ref}",),
    },
    "AXIS": {
        "UPI": (
            "UPI/P2M/{ref}/{merchant}/{handle}",
            "UPI/P2A/{ref}/{merchant}/{note}",
        ),
        "CARD": ("POS/{merchant}/{city}",),
        "NEFT": ("NEFT/{bankcode}0001234/{merchant}/{ref}",),
        "IMPS": ("IMPS/P2A/{ref}/{merchant}",),
        "ATM": ("ATM-CASH/{city}/{card}",),
        "ACH": ("ACH-DR-{merchant}-{ref}",),
        "INTEREST": ("INT.PD:{ref}",),
        "CHARGES": ("CONSOLIDATED CHARGES FOR {note}",),
    },
    "KOTAK": {
        "UPI": (
            "UPI/{handle}/{merchant}/{ref}/{note}",
            "UPI-{ref}-{merchant}-{handle}",
        ),
        "CARD": ("POS/{card}/{merchant}/{city}",),
        "NEFT": ("NEFT/{merchant}/{bankcode}0001234/{ref}",),
        "IMPS": ("IMPS/{ref}/{merchant}",),
        "ATM": ("NWD-{card}-{city}",),
        "ACH": ("ACH/{merchant}/{ref}",),
        "INTEREST": ("INTEREST CREDIT",),
        "CHARGES": ("SERVICE CHARGE {note}",),
    },
}

CITIES = (
    "MUMBAI",
    "PUNE",
    "BENGALURU",
    "DELHI",
    "HYDERABAD",
    "CHENNAI",
    "AHMEDABAD",
    "KOLKATA",
    "JAIPUR",
    "SURAT",
)

_NON_HANDLE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class NarrationParts:
    """What a rendered narration was built from, kept for labelling."""

    narration: str
    mode: str
    merchant: str
    handle: str
    is_person: bool


def _reference(rng: random.Random, length: int = 12) -> str:
    return "".join(rng.choice("0123456789") for _ in range(length))


def _card(rng: random.Random) -> str:
    return f"{rng.randint(4000, 5999)}XXXXXX{rng.randint(1000, 9999)}"


def make_handle(merchant: str, rng: random.Random, *, is_person: bool = False) -> str:
    """Build a plausible UPI handle for a merchant or a person."""
    if is_person:
        if rng.random() < 0.45:
            # Many individual handles are just a phone number.
            local = f"9{rng.randint(100000000, 999999999)}"
        else:
            first = merchant.split()[0].lower()
            local = f"{_NON_HANDLE.sub('', first)}{rng.randint(1, 9999)}"
        return local + rng.choice(PERSON_HANDLES)

    base = _NON_HANDLE.sub("", merchant.split()[0].lower()) or "merchant"
    suffix = rng.choice(("", ".pay", ".food", ".bills", "payments", "india"))
    return f"{base}{suffix}{rng.choice(BUSINESS_HANDLES)}"


def render_narration(
    merchant: str,
    *,
    bank: str = "HDFC",
    mode: str = "UPI",
    rng: random.Random | None = None,
    is_person: bool = False,
    direction: str = "DEBIT",
) -> NarrationParts:
    """Render one transaction in ``bank``'s narration format.

    Falls back to HDFC's templates for an unknown bank, and to a bare merchant
    name for a mode the bank has no template for.
    """
    rng = rng or random.Random()
    templates = BANK_NARRATION_TEMPLATES.get(bank.upper(), BANK_NARRATION_TEMPLATES["HDFC"])
    choices = templates.get(mode)

    handle = make_handle(merchant, rng, is_person=is_person) if mode == "UPI" else ""

    if not choices:
        narration = merchant if mode != "ATM" else f"ATM WDL {rng.choice(CITIES)}"
        return NarrationParts(narration, mode, merchant, handle, is_person)

    template = rng.choice(choices)

    # SBI distinguishes credits with a "BY TRANSFER" prefix; keep that honest.
    if bank.upper() == "SBI" and mode == "UPI":
        wants_credit = direction == "CREDIT"
        matching = [t for t in choices if ("/CR/" in t) == wants_credit]
        if matching:
            template = rng.choice(matching)

    narration = template.format(
        merchant=merchant,
        handle=handle,
        ref=_reference(rng),
        bankcode=rng.choice(BANK_CODES),
        note=rng.choice(PAYMENT_NOTES),
        city=rng.choice(CITIES),
        card=_card(rng),
    )
    return NarrationParts(narration, mode, merchant, handle, is_person)


__all__ = [
    "BANK_CODES",
    "BANK_NARRATION_TEMPLATES",
    "BUSINESS_HANDLES",
    "CITIES",
    "PERSON_HANDLES",
    "PERSON_NAMES",
    "NarrationParts",
    "make_handle",
    "render_narration",
]
