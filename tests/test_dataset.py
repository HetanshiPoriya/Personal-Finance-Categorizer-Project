"""Training-data construction.

No public dataset of Indian bank narrations exists, so these tests check the
properties that make a generated dataset usable: full category coverage, every
bank format represented, and - most importantly - that holding out merchants
really does keep them out of training.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.categorize.dataset import (
    CATEGORY_AMOUNTS,
    CATEGORY_MODES,
    UNKNOWN_MERCHANT_TEMPLATES,
    LabeledDataset,
    build_synthetic_dataset,
    build_text_feature,
    dataset_from_transactions,
    split_by_merchant,
)
from fincat.config import load_categories, load_merchants


@pytest.fixture(scope="module")
def dataset() -> LabeledDataset:
    return build_synthetic_dataset(
        n_per_merchant=6,
        seed=51,
        include_people=120,
        include_unknown_merchants=120,
        include_atm=80,
    )


class TestTextFeature:
    def test_combines_the_structured_fields_with_the_narration(self):
        text = build_text_feature(
            "UPI/DR/412345/SWIGGY/YESB/swiggy.food@ybl/Pay",
            mode="UPI",
            merchant="SWIGGY",
            amount=450,
            is_person=False,
        )
        assert "mode=UPI" in text
        assert "merchant=SWIGGY" in text
        assert "amount=small" in text
        assert "person=no" in text
        assert "SWIGGY" in text

    def test_derives_missing_fields_from_the_narration(self):
        """At inference time only the narration may be available."""
        text = build_text_feature("UPI-NETFLIX-netflix@hdfcbank-412345", amount=649)
        assert "merchant=NETFLIX" in text
        assert "mode=UPI" in text

    def test_amount_bucket_separates_rent_from_coffee(self):
        coffee = build_text_feature("UPI-CHAI POINT-chai@ybl", amount=40)
        rent = build_text_feature("UPI-NOBROKER-nobroker@ybl", amount=18500)
        assert "amount=tiny" in coffee
        assert "amount=very_large" in rent

    def test_marks_a_peer_transfer(self):
        text = build_text_feature("UPI/P2A/412345/rahul1992@oksbi", amount=500, is_person=True)
        assert "person=yes" in text

    def test_upper_cases_and_collapses_whitespace(self):
        text = build_text_feature("  upi-swiggy   -  swiggy@ybl  ", amount=100)
        assert "UPI-SWIGGY - SWIGGY@YBL" in text

    def test_blank_narration_does_not_crash(self):
        assert "mode=OTHER" in build_text_feature("")


class TestSyntheticDataset:
    def test_covers_every_category_the_model_must_predict(self, dataset):
        """Only the fallback category may be missing: it is what the layered
        categorizer assigns when nothing else is confident, never a prediction
        the model needs to learn."""
        categories = load_categories()
        expected = set(categories.names) - {categories.fallback}
        assert expected <= set(dataset.frame["category"])

    def test_cash_is_present_despite_having_no_merchant(self, dataset):
        """A withdrawal has no counterparty, so Cash is reachable only from the
        rail. It still has to be in training or the model can never predict it."""
        assert (dataset.frame["category"] == "Cash").sum() > 0

    def test_covers_every_known_merchant(self, dataset):
        merchants = load_merchants()
        covered = set(dataset.frame["merchant"])
        assert set(merchants.categories) <= covered

    def test_covers_every_bank_format(self, dataset):
        from fincat.synthetic.narrations import BANK_NARRATION_TEMPLATES

        assert set(dataset.frame["bank"]) == set(BANK_NARRATION_TEMPLATES)

    def test_labels_are_real_categories(self, dataset):
        assert set(dataset.frame["category"]) <= set(load_categories().names)

    def test_text_column_is_populated(self, dataset):
        assert dataset.frame["text"].str.len().min() > 20

    def test_amounts_are_plausible_for_the_category(self, dataset):
        """Rent must not be generated at coffee prices, or the amount feature
        teaches the model nothing."""
        rent = dataset.frame[dataset.frame["category"] == "Rent & housing"]["amount"]
        low, high = CATEGORY_AMOUNTS["Rent & housing"]
        assert rent.min() >= low * 0.9
        assert rent.max() <= high * 1.1

    def test_cash_only_arrives_by_atm(self, dataset):
        cash = dataset.frame[dataset.frame["category"] == "Cash"]
        assert set(cash["mode"]) == {"ATM"}

    def test_includes_unlisted_merchants(self, dataset):
        """Without these the model can simply memorise the dictionary."""
        unknown = dataset.frame[dataset.frame["source"] == "synthetic_unknown"]
        assert len(unknown) > 0
        listed = set(load_merchants().categories)
        assert not set(unknown["merchant"]) & listed

    def test_includes_peer_transfers(self, dataset):
        people = dataset.frame[dataset.frame["source"] == "synthetic_person"]
        assert len(people) > 0
        assert (people["category"] == "Transfers (people)").all()
        assert people["is_person"].all()

    def test_unlisted_merchant_templates_use_real_categories(self):
        known = set(load_categories().names)
        assert set(UNKNOWN_MERCHANT_TEMPLATES) <= known

    def test_category_modes_use_real_categories(self):
        known = set(load_categories().names)
        assert set(CATEGORY_MODES) <= known

    def test_is_reproducible(self):
        a = build_synthetic_dataset(n_per_merchant=2, seed=99, include_people=10, include_unknown_merchants=10)
        b = build_synthetic_dataset(n_per_merchant=2, seed=99, include_people=10, include_unknown_merchants=10)
        pd.testing.assert_frame_equal(a.frame, b.frame)

    def test_describe(self, dataset):
        assert "examples across" in dataset.describe()

    def test_roundtrips_through_csv(self, dataset, tmp_path):
        path = dataset.to_csv(tmp_path / "train.csv")
        reloaded = LabeledDataset.from_csv(path)
        assert len(reloaded) == len(dataset)


class TestDatasetValidation:
    def test_rejects_a_frame_without_the_required_columns(self):
        with pytest.raises(ValueError, match="missing columns"):
            LabeledDataset(pd.DataFrame({"text": ["x"]}))


class TestFromTransactions:
    def test_builds_from_generator_output(self):
        from fincat.synthetic.statements import SyntheticProfile, generate_statement

        df = generate_statement(SyntheticProfile(months=2, seed=52))
        dataset = dataset_from_transactions(df, category_column="true_category")
        assert len(dataset) == len(df)
        assert set(dataset.frame["category"]) <= set(load_categories().names)

    def test_requires_a_label_column(self):
        from fincat.synthetic.statements import SyntheticProfile, generate_statement

        df = generate_statement(SyntheticProfile(months=1, seed=53))
        with pytest.raises(ValueError, match="column to use as the label"):
            dataset_from_transactions(df, category_column="nope")


class TestSplitByMerchant:
    """A random row split flatters the model: with every merchant seen in
    training it only has to memorise names. These tests pin the honest split."""

    def test_test_merchants_never_appear_in_training(self, dataset):
        train, test = split_by_merchant(dataset, test_fraction=0.2, seed=61)
        assert not set(train.frame["merchant"]) & set(test.frame["merchant"])

    def test_both_sides_are_non_empty(self, dataset):
        train, test = split_by_merchant(dataset, seed=61)
        assert len(train) > 0
        assert len(test) > 0

    def test_nothing_is_lost(self, dataset):
        train, test = split_by_merchant(dataset, seed=61)
        assert len(train) + len(test) == len(dataset)

    def test_the_split_is_reproducible(self, dataset):
        a, _ = split_by_merchant(dataset, seed=61)
        b, _ = split_by_merchant(dataset, seed=61)
        assert a.frame["merchant"].tolist() == b.frame["merchant"].tolist()

    def test_a_different_seed_moves_merchants(self, dataset):
        _, a = split_by_merchant(dataset, seed=61)
        _, b = split_by_merchant(dataset, seed=62)
        assert set(a.frame["merchant"]) != set(b.frame["merchant"])

    def test_meta_records_which_split_it_is(self, dataset):
        train, test = split_by_merchant(dataset, seed=61)
        assert train.meta["split"] == "train"
        assert test.meta["split"] == "test_unseen_merchants"
