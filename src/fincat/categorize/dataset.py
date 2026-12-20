"""Training data for the categorizer.

No public dataset of Indian bank narrations exists, so the training set is built
here from three sources, in increasing order of trustworthiness:

1. **Synthetic**: every merchant in the dictionary, rendered in every bank's
   narration format, with realistic amounts and references. Cheap, and the only
   way to get broad coverage.
2. **Weak labels**: real narrations the merchant dictionary can label with high
   confidence.
3. **Hand-labeled real transactions**: the honest evaluation set, never
   synthetic, and never committed.

The split matters: a model that only ever sees synthetic text learns the
template, not the language. Section 5.4 of the specification therefore requires
the test set to be real. :func:`split_by_merchant` additionally separates seen
from unseen merchants, which is the only way to tell memorisation from
generalisation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fincat.config import load_categories, load_merchants
from fincat.features.narration import amount_bucket, parse_narration
from fincat.synthetic.narrations import (
    BANK_NARRATION_TEMPLATES,
    PERSON_NAMES,
    render_narration,
)

#: Plausible amount ranges per category, used to make synthetic amounts carry
#: the same signal they do in real life (rent is large, chai is small).
CATEGORY_AMOUNTS: dict[str, tuple[float, float]] = {
    "Food & dining": (60, 1200),
    "Groceries": (120, 3500),
    "Transport": (30, 800),
    "Travel": (800, 25000),
    "Shopping": (200, 15000),
    "Bills & utilities": (99, 3000),
    "Rent & housing": (6000, 45000),
    "Subscriptions & entertainment": (99, 1500),
    "Health": (150, 12000),
    "Education": (300, 60000),
    "EMI & loans": (1000, 35000),
    "Investments": (500, 50000),
    "Transfers (people)": (50, 25000),
    "Cash": (500, 20000),
    "Income": (1000, 150000),
    "Other": (50, 5000),
}

#: Which rails each category realistically arrives on.
CATEGORY_MODES: dict[str, tuple[str, ...]] = {
    "Cash": ("ATM",),
    "Income": ("NEFT", "IMPS", "INTEREST"),
    "EMI & loans": ("ACH", "NEFT", "UPI"),
    "Investments": ("ACH", "UPI", "NEFT"),
    "Rent & housing": ("UPI", "IMPS", "NEFT"),
    "Transfers (people)": ("UPI", "IMPS", "NEFT"),
    "Subscriptions & entertainment": ("CARD", "UPI", "ACH"),
    "Shopping": ("CARD", "UPI"),
    "Travel": ("CARD", "UPI"),
}
DEFAULT_MODES: tuple[str, ...] = ("UPI", "CARD")


def build_text_feature(
    narration: object,
    *,
    mode: object = None,
    merchant: object = None,
    amount: object = None,
    is_person: object = None,
) -> str:
    """The single string the text model is trained on.

    Combining the structured fields with the raw narration lets one text model
    use all of them: the merchant name carries the brand, the mode distinguishes
    an ATM withdrawal from a card swipe, and the amount bucket separates rent
    from a coffee without putting a brittle raw number in the text.

    Fields the caller does not supply are derived from the narration, so this
    works on a bare narration during inference too.
    """
    text = " ".join(str(narration or "").upper().split())

    if mode is None or merchant is None or is_person is None:
        features = parse_narration(text)
        mode = mode if mode is not None else features.mode
        merchant = merchant if merchant is not None else features.merchant
        is_person = is_person if is_person is not None else features.is_person

    parts = [
        f"mode={str(mode).upper()}",
        f"merchant={str(merchant or '').upper()}",
        f"amount={amount_bucket(amount)}",
        f"person={'yes' if bool(is_person) else 'no'}",
        text,
    ]
    return " | ".join(parts)


@dataclass
class LabeledDataset:
    """Narrations with categories, plus where each label came from."""

    frame: pd.DataFrame
    #: Free-form notes for the training report.
    meta: dict[str, object] = field(default_factory=dict)

    REQUIRED = ("text", "category", "merchant", "mode", "amount", "source")

    def __post_init__(self) -> None:
        missing = [c for c in self.REQUIRED if c not in self.frame.columns]
        if missing:
            raise ValueError(f"LabeledDataset is missing columns: {missing}")

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def X(self) -> pd.Series:  # noqa: N802 - matches sklearn convention
        return self.frame["text"]

    @property
    def y(self) -> pd.Series:
        return self.frame["category"]

    def class_counts(self) -> pd.Series:
        return self.frame["category"].value_counts()

    def describe(self) -> str:
        counts = self.class_counts()
        return (
            f"{len(self)} examples across {len(counts)} categories "
            f"(smallest: {counts.index[-1]} with {counts.iloc[-1]})"
        )

    def to_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frame.to_csv(path, index=False)
        return path

    @classmethod
    def from_csv(cls, path: str | Path) -> LabeledDataset:
        return cls(pd.read_csv(path))


def _amount_for(category: str, rng: random.Random) -> float:
    low, high = CATEGORY_AMOUNTS.get(category, (50, 5000))
    # Log-uniform: real spending within a category spans orders of magnitude.
    value = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    if rng.random() < 0.3:
        value = round(value / 10) * 10
    return round(max(value, 1.0), 2)


def build_synthetic_dataset(
    *,
    n_per_merchant: int = 14,
    seed: int = 20261220,
    banks: tuple[str, ...] | None = None,
    include_people: int = 600,
    # Unlisted merchants outnumber brands on purpose. Brand rows only teach
    # memorisation, which the dictionary already does; these teach the
    # vocabulary that decides an unseen shop's category.
    include_unknown_merchants: int = 5000,
    include_atm: int = 300,
) -> LabeledDataset:
    """Generate labeled narrations covering the whole merchant dictionary.

    Every merchant is rendered in every bank's format, so the model sees the
    same brand written several ways and learns the brand rather than one layout.

    ``include_unknown_merchants`` adds plausible but unlisted shop names
    ("SHREE GANESH PROVISION STORE") labeled by their category, so the model has
    to generalise from the words rather than memorise the dictionary - which is
    exactly the unseen-merchant case it will meet in production.
    """
    rng = random.Random(seed)
    merchants = load_merchants()
    categories = load_categories()
    bank_list = banks or tuple(BANK_NARRATION_TEMPLATES.keys())

    records: list[dict[str, object]] = []

    # ---- every known merchant, in every bank's format --------------------
    for canonical, category in merchants.categories.items():
        aliases = merchants.aliases.get(canonical, [canonical])
        modes = CATEGORY_MODES.get(category, DEFAULT_MODES)

        for _ in range(n_per_merchant):
            alias = rng.choice(aliases)
            bank = rng.choice(bank_list)
            mode = rng.choice(modes)
            direction = "CREDIT" if category == "Income" else "DEBIT"
            amount = _amount_for(category, rng)

            parts = render_narration(
                alias, bank=bank, mode=mode, rng=rng, direction=direction
            )
            records.append(
                {
                    "narration": parts.narration,
                    "category": category,
                    "merchant": canonical,
                    "mode": parts.mode,
                    "amount": amount,
                    "is_person": False,
                    "bank": bank,
                    "source": "synthetic",
                }
            )

    # ---- peer transfers --------------------------------------------------
    for _ in range(include_people):
        name = rng.choice(PERSON_NAMES)
        bank = rng.choice(bank_list)
        mode = rng.choice(("UPI", "IMPS", "NEFT"))
        parts = render_narration(name, bank=bank, mode=mode, rng=rng, is_person=True)
        records.append(
            {
                "narration": parts.narration,
                "category": "Transfers (people)",
                "merchant": "PERSON",
                "mode": parts.mode,
                "amount": _amount_for("Transfers (people)", rng),
                "is_person": True,
                "bank": bank,
                "source": "synthetic_person",
            }
        )

    # ---- rail-only categories -------------------------------------------
    records.extend(_atm_records(include_atm, bank_list, rng))

    # ---- unlisted merchants, to force generalisation ---------------------
    records.extend(_unknown_merchant_records(include_unknown_merchants, bank_list, rng))

    frame = pd.DataFrame.from_records(records)
    frame["text"] = [
        build_text_feature(
            row.narration,
            mode=row.mode,
            merchant=row.merchant,
            amount=row.amount,
            is_person=row.is_person,
        )
        for row in frame.itertuples(index=False)
    ]
    frame["category"] = frame["category"].map(categories.validate)

    return LabeledDataset(
        frame=frame,
        meta={
            "seed": seed,
            "n_per_merchant": n_per_merchant,
            "banks": list(bank_list),
            "n_known_merchants": len(merchants.categories),
        },
    )


#: Word banks for composing unlisted merchant names.
#:
#: This is where the model's actual ability comes from. A brand name carries no
#: generalisable signal - either SWIGGY is in the dictionary or it is not, and
#: the rule layer answers that case instantly and correctly. What the model is
#: for is the long tail of small Indian businesses, where the *words* say the
#: category: a narration naming a MEDICAL STORE is Health whether or not that
#: particular shop has ever been seen.
#:
#: Composing names from these banks produces thousands of distinct shop names
#: built from a shared vocabulary, so the model must learn the vocabulary rather
#: than memorise the names. Training only on brands produces a model that scores
#: near-perfectly on merchants it has seen and barely better than chance on the
#: ones it has not - which is the case that matters.
MERCHANT_PREFIXES: tuple[str, ...] = (
    "SHREE",
    "SHRI",
    "NEW",
    "CITY",
    "SRI",
    "JAI",
    "ROYAL",
    "SUPER",
    "GRAND",
    "NATIONAL",
    "MODERN",
    "STAR",
    "GREEN",
    "BALAJI",
    "GANESH",
    "KRISHNA",
    "LAXMI",
    "SAI",
    "ANNAPURNA",
    "GOKUL",
    "MAHALAXMI",
    "VENKATESHWARA",
    "ARIHANT",
    "VISHAL",
    "",
    "",
)

MERCHANT_SUFFIXES: tuple[str, ...] = (
    "",
    "",
    "CENTRE",
    "CENTER",
    "POINT",
    "HUB",
    "PLAZA",
    "GALLERY",
    "CORNER",
    "HOUSE",
    "PALACE",
    "WORLD",
    "ZONE",
    "MART",
)

#: Category -> the head nouns that actually decide the category.
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Food & dining": (
        "RESTAURANT",
        "HOTEL",
        "DHABA",
        "CAFE",
        "MESS",
        "TIFFIN",
        "BAKERY",
        "SWEETS",
        "CHAI",
        "TEA STALL",
        "JUICE CENTRE",
        "BIRYANI HOUSE",
        "PIZZA",
        "FAST FOOD",
        "CANTEEN",
        "FOOD COURT",
        "ICE CREAM",
        "CHINESE CORNER",
        "SNACKS",
        "BHOJANALAYA",
        "FAMILY DINING",
        "DOSA CAMP",
        "PARATHA HOUSE",
        "ROLLS",
        "SHAWARMA",
        "COFFEE HOUSE",
    ),
    "Groceries": (
        "KIRANA",
        "PROVISION STORE",
        "GENERAL STORE",
        "SUPERMARKET",
        "SUPER MARKET",
        "VEGETABLES",
        "FRUIT CENTRE",
        "DAIRY",
        "MILK BOOTH",
        "GROCERY",
        "DEPARTMENTAL STORE",
        "FRESH MART",
        "ORGANIC STORE",
        "DRY FRUITS",
        "ATTA CHAKKI",
        "MEAT SHOP",
        "FISH MARKET",
        "BAZAR",
        "TRADERS",
        "STORES",
    ),
    "Transport": (
        "PETROL PUMP",
        "FUEL STATION",
        "FILLING STATION",
        "AUTO SERVICE",
        "TAXI SERVICE",
        "CAB SERVICE",
        "TRAVELS",
        "TRANSPORT",
        "PARKING",
        "TOLL PLAZA",
        "TYRE WORKS",
        "GARAGE",
        "MOTORS",
        "SERVICE STATION",
        "CAR WASH",
        "RICKSHAW",
        "BUS SERVICE",
    ),
    "Health": (
        "MEDICAL STORE",
        "MEDICALS",
        "PHARMACY",
        "CHEMIST",
        "CLINIC",
        "HOSPITAL",
        "NURSING HOME",
        "DIAGNOSTICS",
        "PATHOLOGY LAB",
        "DENTAL CARE",
        "EYE CARE",
        "PHYSIOTHERAPY",
        "AYURVEDA",
        "HOMEOPATHY",
        "DRUG HOUSE",
        "HEALTH CARE",
        "FITNESS",
        "GYM",
        "WELLNESS",
        "PATHLAB",
    ),
    "Shopping": (
        "GARMENTS",
        "FASHION",
        "BOUTIQUE",
        "TEXTILES",
        "SAREES",
        "FOOTWEAR",
        "ELECTRONICS",
        "MOBILE SHOP",
        "MOBILES",
        "COSMETICS",
        "JEWELLERS",
        "GIFT SHOP",
        "FURNITURE",
        "HARDWARE",
        "TOYS",
        "SPORTS",
        "OPTICALS",
        "WATCH COMPANY",
        "BAGS",
        "CROCKERY",
    ),
    "Education": (
        "VIDYALAYA",
        "VIDYA MANDIR",
        "SCHOOL",
        "COLLEGE",
        "ACADEMY",
        "COACHING CLASSES",
        "TUTORIALS",
        "INSTITUTE",
        "COMPUTER CLASSES",
        "STATIONERY",
        "BOOK DEPOT",
        "BOOK STORE",
        "LIBRARY",
        "EDUCATION TRUST",
        "PUBLIC SCHOOL",
        "TRAINING CENTRE",
        "STUDY CIRCLE",
    ),
    "Bills & utilities": (
        "ELECTRICITY BOARD",
        "POWER SUPPLY",
        "WATER WORKS",
        "WATER TAX",
        "MUNICIPAL CORPORATION",
        "GAS AGENCY",
        "GAS SERVICE",
        "CABLE NETWORK",
        "CABLE TV",
        "BROADBAND",
        "INTERNET SERVICES",
        "TELECOM",
        "RECHARGE SHOP",
        "DISCOM",
        "NAGAR NIGAM",
    ),
    "Rent & housing": (
        "SOCIETY MAINTENANCE",
        "APARTMENTS",
        "RESIDENCY",
        "HOUSING SOCIETY",
        "CO OP SOCIETY",
        "PROPERTIES",
        "ESTATES",
        "PG ACCOMMODATION",
        "HOSTEL",
        "BUILDERS",
        "PLUMBING WORKS",
        "ELECTRICAL WORKS",
        "INTERIORS",
        "PAINT WORKS",
    ),
    "Travel": (
        "TOURS AND TRAVELS",
        "TOUR OPERATORS",
        "HOLIDAYS",
        "TRAVEL AGENCY",
        "RESORT",
        "LODGE",
        "GUEST HOUSE",
        "HOTELS AND RESORTS",
        "TRAVEL DESK",
        "YATRA SERVICE",
        "TOURISM",
    ),
    "Subscriptions & entertainment": (
        "CINEMA",
        "CINEPLEX",
        "THEATRE",
        "MULTIPLEX",
        "GAMING ZONE",
        "AMUSEMENT PARK",
        "CLUB",
        "RECREATION",
        "ENTERTAINMENT",
        "MEDIA SERVICES",
        "DIGITAL SUBSCRIPTION",
    ),
    "Investments": (
        "SECURITIES",
        "BROKING",
        "CAPITAL SERVICES",
        "WEALTH ADVISORS",
        "MUTUAL FUND",
        "INVESTMENTS",
        "FINANCIAL SERVICES",
        "PORTFOLIO SERVICES",
        "ASSET MANAGEMENT",
    ),
    "EMI & loans": (
        "FINANCE",
        "FINSERV",
        "CREDIT SOCIETY",
        "LOAN ACCOUNT",
        "HOUSING FINANCE",
        "MICRO FINANCE",
        "LENDING",
        "NBFC",
        "CREDIT CARD PAYMENT",
    ),
}


#: Hand-written unlisted names, kept alongside the composed ones for realism.
UNKNOWN_MERCHANT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "Food & dining": (
        "SHREE GANESH RESTAURANT",
        "ANNAPURNA MESS",
        "HOTEL SARAVANA BHAVAN",
        "TEA POST",
        "CHAI SUTTA BAR",
        "THE BAKERS CAFE",
        "PUNJABI DHABA",
        "SRI KRISHNA TIFFIN",
    ),
    "Groceries": (
        "SHREE GANESH PROVISION STORE",
        "NEW BHARAT KIRANA",
        "VEGETABLE MARKET",
        "FRESH FRUIT CENTRE",
        "MILK DAIRY FARM",
        "JAI MATA DI GENERAL STORE",
    ),
    "Transport": (
        "SHIVAM AUTO SERVICE",
        "CITY PETROL PUMP",
        "PARKING FEE COLLECTION",
        "TAXI STAND PAYMENT",
        "TOLL PLAZA COLLECTION",
    ),
    "Health": (
        "SHREE MEDICAL STORE",
        "CITY PHARMACY",
        "DENTAL CLINIC PAYMENT",
        "PATHOLOGY LAB",
        "AYURVEDIC CHIKITSALAYA",
    ),
    "Shopping": (
        "FASHION POINT",
        "NEW COLLECTION BOUTIQUE",
        "MOBILE ACCESSORIES SHOP",
        "FOOTWEAR GALLERY",
    ),
    "Education": (
        "SARASWATI VIDYA MANDIR",
        "COACHING CLASSES FEE",
        "STATIONERY AND BOOKS",
        "COMPUTER INSTITUTE",
    ),
    "Bills & utilities": (
        "MUNICIPAL WATER TAX",
        "CABLE TV PAYMENT",
        "SOCIETY ELECTRICITY",
    ),
    "Rent & housing": (
        "SOCIETY MAINTENANCE CHARGES",
        "HOUSE RENT PAYMENT",
        "PLUMBING WORK PAYMENT",
    ),
}


def _atm_records(
    count: int,
    banks: tuple[str, ...],
    rng: random.Random,
) -> list[dict[str, object]]:
    """Cash withdrawals.

    No merchant maps to the Cash category - a withdrawal has no counterparty, so
    it is recognised from the rail alone. Without these rows the category would
    be absent from training and the model could never predict it, leaving every
    withdrawal to the keyword rule.
    """
    records: list[dict[str, object]] = []
    for _ in range(count):
        bank = rng.choice(banks)
        parts = render_narration("ATM WITHDRAWAL", bank=bank, mode="ATM", rng=rng)
        records.append(
            {
                "narration": parts.narration,
                "category": "Cash",
                "merchant": "ATM WITHDRAWAL",
                "mode": "ATM",
                # Withdrawals come in round notes, which is itself a signal.
                "amount": float(rng.choice((500, 1000, 2000, 2500, 5000, 10000, 15000, 20000))),
                "is_person": False,
                "bank": bank,
                "source": "synthetic_atm",
            }
        )
    return records


def compose_merchant_name(category: str, rng: random.Random) -> str:
    """Invent a plausible small-business name for a category.

    Combines a prefix, a category head noun and a suffix, so thousands of
    distinct names are built from a shared vocabulary - SHREE GANESH MEDICAL
    STORE, CITY PHARMACY CENTRE, NEW BALAJI CHEMIST. The head noun is what
    decides the category, which is precisely what the model should learn.
    """
    keywords = CATEGORY_KEYWORDS.get(category)
    if not keywords:
        return category.upper()
    parts = [rng.choice(MERCHANT_PREFIXES), rng.choice(keywords)]
    if rng.random() < 0.3:
        parts.append(rng.choice(MERCHANT_SUFFIXES))
    return " ".join(p for p in parts if p).strip()


def _unknown_merchant_records(
    count: int,
    banks: tuple[str, ...],
    rng: random.Random,
) -> list[dict[str, object]]:
    """Unlisted merchants, which is what the model is actually for.

    Two thirds are composed from the word banks and one third are the
    hand-written names, so the vocabulary is learned without the text becoming
    purely formulaic.
    """
    handwritten = [
        (category, name)
        for category, names in UNKNOWN_MERCHANT_TEMPLATES.items()
        for name in names
    ]
    composable = sorted(CATEGORY_KEYWORDS)

    records: list[dict[str, object]] = []
    for _ in range(count):
        if rng.random() < 0.67:
            category = rng.choice(composable)
            name = compose_merchant_name(category, rng)
        else:
            category, name = rng.choice(handwritten)
        bank = rng.choice(banks)
        mode = rng.choice(CATEGORY_MODES.get(category, DEFAULT_MODES))
        parts = render_narration(name, bank=bank, mode=mode, rng=rng)
        records.append(
            {
                "narration": parts.narration,
                "category": category,
                "merchant": name,
                "mode": parts.mode,
                "amount": _amount_for(category, rng),
                "is_person": False,
                "bank": bank,
                "source": "synthetic_unknown",
            }
        )
    return records


def dataset_from_transactions(
    df: pd.DataFrame,
    *,
    category_column: str = "category",
    source: str = "real",
) -> LabeledDataset:
    """Build a dataset from labeled transactions (real or generator output)."""
    from fincat.features.narration import add_features

    work = df.copy()
    if "merchant" not in work.columns or "mode" not in work.columns:
        work = add_features(work)
    if category_column not in work.columns:
        raise ValueError(f"No {category_column!r} column to use as the label")

    frame = pd.DataFrame(
        {
            "narration": work["narration"].astype(str),
            "category": work[category_column].astype(str),
            "merchant": work["merchant"].astype(str),
            "mode": work["mode"].astype(str),
            "amount": pd.to_numeric(work["amount"], errors="coerce"),
            "is_person": work.get("is_person", pd.Series(False, index=work.index)).fillna(False),
            "bank": work.get("bank", pd.Series("UNKNOWN", index=work.index)),
            "source": source,
        }
    )
    frame["text"] = [
        build_text_feature(
            row.narration,
            mode=row.mode,
            merchant=row.merchant,
            amount=row.amount,
            is_person=row.is_person,
        )
        for row in frame.itertuples(index=False)
    ]
    return LabeledDataset(frame=frame, meta={"source": source, "n": len(frame)})


def split_by_merchant(
    dataset: LabeledDataset,
    *,
    test_fraction: float = 0.2,
    seed: int = 20261220,
) -> tuple[LabeledDataset, LabeledDataset]:
    """Split so that test merchants never appear in training.

    A random row split flatters the model badly: with every merchant seen during
    training it only has to memorise names. Holding out whole merchants measures
    what actually matters in production - what happens at a shop the model has
    never seen.
    """
    rng = random.Random(seed)
    merchants = sorted(set(dataset.frame["merchant"]))
    rng.shuffle(merchants)
    n_test = max(1, int(len(merchants) * test_fraction))
    test_merchants = set(merchants[:n_test])

    is_test = dataset.frame["merchant"].isin(test_merchants)
    train = dataset.frame.loc[~is_test].reset_index(drop=True)
    test = dataset.frame.loc[is_test].reset_index(drop=True)

    return (
        LabeledDataset(train, meta={**dataset.meta, "split": "train"}),
        LabeledDataset(test, meta={**dataset.meta, "split": "test_unseen_merchants"}),
    )


__all__ = [
    "CATEGORY_AMOUNTS",
    "CATEGORY_KEYWORDS",
    "CATEGORY_MODES",
    "MERCHANT_PREFIXES",
    "MERCHANT_SUFFIXES",
    "UNKNOWN_MERCHANT_TEMPLATES",
    "LabeledDataset",
    "build_synthetic_dataset",
    "build_text_feature",
    "compose_merchant_name",
    "dataset_from_transactions",
    "split_by_merchant",
]
