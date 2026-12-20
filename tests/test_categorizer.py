"""The ML categorizer: the model, its evaluation, and the layered predictor.

A small model is trained once per module and reused, so these stay fast enough
to run on every commit.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.categorize.dataset import (
    CATEGORY_KEYWORDS,
    LabeledDataset,
    build_synthetic_dataset,
    compose_merchant_name,
    split_by_merchant,
)
from fincat.categorize.evaluate import (
    calibration,
    confusion,
    evaluate,
    evaluate_seen_vs_unseen,
    review_queue_quality,
    text_report,
    top_confusions,
)
from fincat.categorize.models import (
    CategoryModel,
    build_tfidf_lr_pipeline,
    train_model,
    validate_classes,
)
from fincat.categorize.predict import Categorizer
from fincat.categorize.rules import MatchOn, UserRule
from fincat.config import load_categories
from fincat.schema import (
    DEBIT,
    SOURCE_FALLBACK,
    SOURCE_MERCHANT,
    SOURCE_MODEL,
    SOURCE_RULE,
    SOURCE_USER,
)


@pytest.fixture(scope="module")
def dataset() -> LabeledDataset:
    return build_synthetic_dataset(
        n_per_merchant=3,
        seed=71,
        include_people=150,
        include_unknown_merchants=1500,
        include_atm=120,
    )


@pytest.fixture(scope="module")
def splits(dataset):
    return split_by_merchant(dataset, test_fraction=0.2, seed=71)


@pytest.fixture(scope="module")
def model(splits) -> CategoryModel:
    train_set, _ = splits
    return train_model(train_set, random_state=71)


class TestPipeline:
    def test_uses_character_ngrams(self):
        """Character n-grams are the reason misspelled brands still resolve:
        SWIGGY, SWIGY and SWIGGYINSTAMART share most of their 3-grams."""
        pipeline = build_tfidf_lr_pipeline()
        char_vectorizer = dict(pipeline.named_steps["features"].transformer_list)["char"]
        assert char_vectorizer.analyzer == "char_wb"
        assert char_vectorizer.ngram_range == (2, 5)

    def test_also_uses_word_ngrams(self):
        pipeline = build_tfidf_lr_pipeline()
        word_vectorizer = dict(pipeline.named_steps["features"].transformer_list)["word"]
        assert word_vectorizer.analyzer == "word"

    def test_balances_classes(self):
        """Macro-F1 is the metric, so small categories must not be ignored."""
        pipeline = build_tfidf_lr_pipeline(calibrate=False)
        assert pipeline.named_steps["clf"].class_weight == "balanced"

    def test_is_picklable(self, tmp_path):
        """A lambda in the pipeline would make the fitted model unsaveable."""
        import joblib

        pipeline = build_tfidf_lr_pipeline(calibrate=False, min_df=1)
        pipeline.fit(
            ["mode=UPI merchant=SWIGGY food", "mode=ATM merchant=ATM cash"],
            ["Food & dining", "Cash"],
        )
        path = tmp_path / "p.joblib"
        joblib.dump(pipeline, path)
        assert joblib.load(path).predict(["mode=ATM merchant=ATM cash"])[0] == "Cash"


class TestTraining:
    def test_learns_the_categories(self, model):
        assert len(model.classes) >= 12
        assert set(model.classes) <= set(load_categories().names)

    def test_records_training_metadata(self, model):
        assert model.meta["n_training_examples"] > 0
        assert model.trained_at

    def test_rejects_an_empty_dataset(self, dataset):
        empty = LabeledDataset(dataset.frame.head(0))
        with pytest.raises(ValueError, match="empty dataset"):
            train_model(empty)

    def test_rejects_a_single_class(self, dataset):
        one = dataset.frame[dataset.frame["category"] == "Groceries"].head(20)
        with pytest.raises(ValueError, match="at least two categories"):
            train_model(LabeledDataset(one.reset_index(drop=True)))

    def test_falls_back_when_a_class_is_too_small_to_calibrate(self, dataset):
        """Calibration needs cross-validation folds; a tiny class must degrade
        rather than crash."""
        small = pd.concat(
            [
                dataset.frame[dataset.frame["category"] == "Groceries"].head(30),
                dataset.frame[dataset.frame["category"] == "Cash"].head(2),
            ]
        ).reset_index(drop=True)
        trained = train_model(LabeledDataset(small))
        assert trained.meta["calibrated"] is False


class TestPrediction:
    def test_predicts_a_category_and_confidence(self, model):
        prediction = model.predict_one("UPI-SHREE GANESH MEDICAL STORE-medical@ybl", amount=450)
        assert prediction.category in model.classes
        assert 0.0 <= prediction.confidence <= 1.0

    def test_offers_alternatives(self, model):
        prediction = model.predict_one("UPI-CITY PHARMACY-pharma@ybl", amount=300)
        assert len(prediction.alternatives) >= 1
        assert prediction.alternatives[0][1] <= prediction.confidence

    def test_probabilities_sum_to_one(self, model):
        frame = model.predict_proba_frame(["mode=UPI | merchant=X | amount=small | person=no | X"])
        assert frame.sum(axis=1).iloc[0] == pytest.approx(1.0, abs=1e-6)

    def test_empty_input(self, model):
        assert model.predict([]) == []

    @pytest.mark.parametrize(
        ("narration", "expected"),
        [
            ("UPI-SHREE GANESH MEDICAL STORE-shop@ybl-412345", "Health"),
            ("UPI-NEW BALAJI KIRANA STORE-kirana@ybl-412345", "Groceries"),
            ("UPI-CITY PETROL PUMP-fuel@ybl-412345", "Transport"),
            ("UPI-SHREE SAI RESTAURANT-food@ybl-412345", "Food & dining"),
            ("UPI-JAI COACHING CLASSES-classes@ybl-412345", "Education"),
        ],
    )
    def test_generalises_to_unseen_small_businesses(self, model, narration, expected):
        """The real job: a shop the model has never seen, whose words say the
        category. Brand names are the dictionary's job, not the model's."""
        prediction = model.predict_one(narration, amount=800)
        assert prediction.category == expected, (
            f"{narration} -> {prediction.category} ({prediction.confidence:.2f})"
        )


class TestComposedNames:
    def test_composes_a_plausible_name(self):
        import random

        name = compose_merchant_name("Health", random.Random(1))
        assert any(keyword in name for keyword in CATEGORY_KEYWORDS["Health"])

    def test_every_keyword_category_is_real(self):
        assert set(CATEGORY_KEYWORDS) <= set(load_categories().names)

    def test_produces_many_distinct_names(self):
        import random

        rng = random.Random(2)
        names = {compose_merchant_name("Groceries", rng) for _ in range(300)}
        assert len(names) > 50, "the model must not be able to memorise the list"


class TestPersistence:
    def test_round_trips(self, model, tmp_path):
        model.save(tmp_path)
        reloaded = CategoryModel.load(tmp_path)
        assert reloaded.classes == model.classes
        text = "mode=UPI | merchant=CITY PHARMACY | amount=small | person=no | UPI-CITY PHARMACY"
        assert reloaded.predict([text])[0].category == model.predict([text])[0].category

    def test_exists(self, model, tmp_path):
        assert not CategoryModel.exists(tmp_path)
        model.save(tmp_path)
        assert CategoryModel.exists(tmp_path)

    def test_load_without_a_model_explains_how_to_train(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="train_categorizer"):
            CategoryModel.load(tmp_path)

    def test_validate_classes_detects_a_stale_taxonomy(self, model):
        """Editing categories.yaml after training leaves the model predicting
        labels that no longer exist."""
        assert validate_classes(model) == []
        model.classes = [*model.classes, "A Removed Category"]
        assert validate_classes(model) == ["A Removed Category"]
        model.classes = model.classes[:-1]


class TestEvaluation:
    def test_reports_macro_f1_and_per_category_scores(self, model, splits):
        _, unseen = splits
        result = evaluate(model, unseen)
        assert 0.0 <= result.macro_f1 <= 1.0
        assert "precision" in result.per_category.columns
        assert result.n == len(unseen)

    def test_includes_categories_the_model_never_predicts(self, model, splits):
        """Otherwise a category the model ignores vanishes from the average and
        macro-F1 silently flatters it."""
        _, unseen = splits
        result = evaluate(model, unseen)
        assert set(unseen.y) <= set(result.per_category.index)

    def test_collects_errors_for_inspection(self, model, splits):
        _, unseen = splits
        result = evaluate(model, unseen)
        if not result.errors.empty:
            assert {"true_category", "predicted", "confidence"} <= set(result.errors.columns)

    def test_rejects_an_empty_dataset(self, model, dataset):
        with pytest.raises(ValueError, match="empty dataset"):
            evaluate(model, LabeledDataset(dataset.frame.head(0)))

    def test_text_report_is_readable(self, model, splits):
        _, unseen = splits
        assert "macro-F1" in text_report(evaluate(model, unseen))

    def test_seen_and_unseen_are_scored_separately(self, model, splits, dataset):
        train_set, _ = splits
        results = evaluate_seen_vs_unseen(
            model, dataset, training_merchants=set(train_set.frame["merchant"])
        )
        assert "seen_merchants" in results
        assert "unseen_merchants" in results

    def test_confusion_matrix_is_square_and_labeled(self, model, splits):
        _, unseen = splits
        matrix = confusion(model, unseen)
        assert list(matrix.index) == list(matrix.columns)

    def test_top_confusions(self, model, splits):
        _, unseen = splits
        pairs = top_confusions(model, unseen, k=5)
        assert set(pairs.columns) == {"true_category", "predicted", "count"}
        if not pairs.empty:
            assert (pairs["true_category"] != pairs["predicted"]).all()


class TestCalibration:
    def test_reports_an_error_figure(self, model, splits):
        _, unseen = splits
        result = calibration(model, unseen)
        assert 0.0 <= result.ece <= 1.0
        assert "calibration error" in result.describe()

    def test_bins_hold_confidence_against_accuracy(self, model, splits):
        _, unseen = splits
        bins = calibration(model, unseen).bins
        assert {"mean_confidence", "accuracy", "count"} <= set(bins.columns)

    def test_the_review_threshold_sorts_errors(self, model, dataset):
        """The queue is only worth a person's time if errors concentrate below
        the threshold."""
        quality = review_queue_quality(model, dataset)
        assert quality["error_rate_below"] >= quality["error_rate_above"]


class TestLayeredCategorizer:
    def test_a_known_merchant_never_reaches_the_model(self, model):
        categorizer = Categorizer(model=model)
        decision = categorizer.categorize(
            "UPI-NETFLIX-netflix@hdfcbank-412345", amount=649, direction=DEBIT
        )
        assert decision.source == SOURCE_MERCHANT
        assert decision.category == "Subscriptions & entertainment"
        assert not decision.needs_review

    def test_a_user_rule_beats_everything(self, model):
        categorizer = Categorizer(
            model=model,
            user_rules=[UserRule(MatchOn.MERCHANT, "NETFLIX", "Other")],
        )
        decision = categorizer.categorize("UPI-NETFLIX-netflix@hdfcbank", amount=649)
        assert decision.source == SOURCE_RULE
        assert decision.category == "Other"

    def test_an_unknown_merchant_reaches_the_model(self, model):
        categorizer = Categorizer(model=model)
        decision = categorizer.categorize(
            "UPI-SHREE GANESH MEDICAL STORE-shop@ybl-412345", amount=450, direction=DEBIT
        )
        assert decision.source == SOURCE_MODEL

    def test_low_confidence_is_flagged_for_review(self, model):
        categorizer = Categorizer(model=model, confidence_threshold=0.99)
        decision = categorizer.categorize("UPI-QQQ ZZZ-xx@ybl-412345", amount=100, direction=DEBIT)
        assert decision.needs_review
        assert "check it" in decision.reason

    def test_works_without_a_trained_model(self):
        """The app must be usable before anything is trained: the rule layers
        already handle known merchants."""
        categorizer = Categorizer(model=None)
        known = categorizer.categorize("UPI-SWIGGY-swiggy.food@ybl", amount=450, direction=DEBIT)
        assert known.category == "Food & dining"

        unknown = categorizer.categorize("UPI-QQQ-xx@ybl", amount=100, direction=DEBIT)
        assert unknown.source == SOURCE_FALLBACK
        assert unknown.needs_review

    def test_every_decision_has_a_reason(self, model):
        categorizer = Categorizer(model=model)
        for narration in (
            "UPI-SWIGGY-swiggy.food@ybl",
            "ATW-512345XXXXXX1234-MUMBAI",
            "UPI-SHREE GANESH PROVISION-shop@ybl",
        ):
            decision = categorizer.categorize(narration, amount=500, direction=DEBIT)
            assert len(decision.reason) > 10


class TestCategorizeFrame:
    @pytest.fixture
    def transactions(self):
        from fincat.synthetic.statements import SyntheticProfile, generate_statement

        return generate_statement(SyntheticProfile(months=2, seed=72))

    def test_categorizes_every_row(self, model, transactions):
        out = Categorizer(model=model).categorize_frame(transactions)
        assert out["category"].notna().all()
        assert out["category_source"].notna().all()

    def test_assigns_only_real_categories(self, model, transactions):
        out = Categorizer(model=model).categorize_frame(transactions)
        assert set(out["category"]) <= set(load_categories().names)

    def test_most_rows_are_settled_by_the_rules(self, model, transactions):
        """If the model were doing most of the work, the dictionary would be
        failing and accuracy would depend entirely on generalisation."""
        out = Categorizer(model=model).categorize_frame(transactions)
        rule_share = out["category_source"].isin([SOURCE_MERCHANT, "KEYWORD", SOURCE_RULE]).mean()
        assert rule_share > 0.8, f"only {rule_share:.1%} settled by rules"

    def test_a_user_correction_survives_recategorization(self, model, transactions):
        """Otherwise the feedback loop silently undoes itself."""
        out = Categorizer(model=model).categorize_frame(transactions)
        out.loc[0, "category"] = "Other"
        out.loc[0, "category_source"] = SOURCE_USER

        again = Categorizer(model=model).categorize_frame(out)
        assert again.loc[0, "category"] == "Other"
        assert again.loc[0, "category_source"] == SOURCE_USER

    def test_corrections_can_be_overridden_deliberately(self, model, transactions):
        out = Categorizer(model=model).categorize_frame(transactions)
        out.loc[0, "category"] = "Other"
        out.loc[0, "category_source"] = SOURCE_USER

        again = Categorizer(model=model).categorize_frame(out, respect_user_categories=False)
        assert again.loc[0, "category_source"] != SOURCE_USER

    def test_accuracy_against_the_generator_ground_truth(self, model, transactions):
        out = Categorizer(model=model).categorize_frame(transactions)
        accuracy = (out["category"] == out["true_category"]).mean()
        assert accuracy > 0.85, f"end-to-end accuracy {accuracy:.1%}"

    def test_empty_frame(self, model):
        out = Categorizer(model=model).categorize_frame(pd.DataFrame({"narration": []}))
        assert out.empty


class TestFeedbackLoop:
    def test_a_correction_becomes_an_immediate_rule(self, model):
        categorizer = Categorizer(model=model)
        before = categorizer.categorize("UPI-BLINKIT-blinkit@ybl-412345", direction=DEBIT)
        assert before.category == "Groceries"

        categorizer.apply_correction(
            category="Food & dining", merchant="BLINKIT", upi_handle="blinkit@ybl"
        )
        after = categorizer.categorize("UPI-BLINKIT-blinkit@ybl-412345", direction=DEBIT)
        assert after.category == "Food & dining"
        assert after.source == SOURCE_RULE

    def test_a_correction_on_a_generic_merchant_makes_no_rule(self, model):
        categorizer = Categorizer(model=model)
        assert categorizer.apply_correction(category="Health", merchant="PERSON") is None

    def test_the_review_queue_is_ordered_by_confidence(self, model):
        """Lowest confidence first is the active-learning part: correcting the
        least certain row teaches the model the most."""
        from fincat.synthetic.statements import SyntheticProfile, generate_statement

        df = generate_statement(SyntheticProfile(months=2, seed=73))
        out = Categorizer(model=model).categorize_frame(df)
        queue = Categorizer(model=model).review_queue(out, limit=10)
        assert len(queue) <= 10
        assert queue["confidence"].is_monotonic_increasing

    def test_the_queue_excludes_rows_the_user_already_fixed(self, model):
        from fincat.synthetic.statements import SyntheticProfile, generate_statement

        df = generate_statement(SyntheticProfile(months=1, seed=74))
        out = Categorizer(model=model).categorize_frame(df)
        out["category_source"] = SOURCE_USER
        assert Categorizer(model=model).review_queue(out).empty
