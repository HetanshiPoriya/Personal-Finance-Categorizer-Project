"""Layer 3: the machine-learning categorizer.

The baseline is TF-IDF over **character n-grams** plus logistic regression, and
the character part is the point. Merchant names reach the statement misspelled,
abbreviated and concatenated - ``SWIGGY``, ``SWIGY``, ``SWIGGYINSTAMART``,
``SWIGGY*ORDER`` - and word-level features treat all of those as different
tokens. Character 2-5 grams share ``SWI``, ``WIG``, ``IGG`` across every
variant, so the model generalises to spellings it has never seen.

Word n-grams are kept alongside, because some categories are decided by whole
words ("SALARY", "HOUSE RENT") rather than by a brand.

Calibration matters as much as accuracy here: the UI routes anything below a
confidence threshold to a review queue, so a model that says 0.9 when it is
right 60% of the time would quietly fill the table with wrong categories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from fincat.categorize.dataset import LabeledDataset, build_text_feature
from fincat.config import load_categories, load_settings


@dataclass
class Prediction:
    """One model prediction."""

    category: str
    confidence: float
    #: Runner-up, shown in the review queue so a correction is one click away.
    alternatives: list[tuple[str, float]] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        threshold = float(load_settings().get("categorizer.confidence_threshold", 0.70))
        return self.confidence < threshold


def _lowercase(texts: Any) -> Any:
    """Lower-casing as a picklable top-level function.

    A lambda would make the fitted pipeline unpicklable, so the model could not
    be saved.
    """
    return pd.Series(texts).fillna("").astype(str).str.lower().to_numpy()


def build_tfidf_lr_pipeline(
    *,
    char_ngram_range: tuple[int, int] | None = None,
    word_ngram_range: tuple[int, int] | None = None,
    min_df: int | None = None,
    max_features: int | None = None,
    C: float = 4.0,
    calibrate: bool = True,
    random_state: int = 20261220,
) -> Pipeline:
    """The baseline pipeline: char + word TF-IDF into logistic regression."""
    settings = load_settings()
    tfidf_cfg = settings.section("categorizer").get("tfidf", {})

    char_range = tuple(char_ngram_range or tfidf_cfg.get("char_ngram_range", (2, 5)))
    word_range = tuple(word_ngram_range or tfidf_cfg.get("word_ngram_range", (1, 2)))
    min_df = min_df if min_df is not None else int(tfidf_cfg.get("min_df", 2))
    max_features = (
        max_features if max_features is not None else int(tfidf_cfg.get("max_features", 200_000))
    )

    from sklearn.pipeline import FeatureUnion

    vectorizer = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    # char_wb keeps n-grams inside word boundaries, so padding
                    # does not create spurious cross-word features.
                    analyzer="char_wb",
                    ngram_range=char_range,  # type: ignore[arg-type]
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=word_range,  # type: ignore[arg-type]
                    min_df=min_df,
                    sublinear_tf=True,
                    token_pattern=r"[A-Za-z0-9@._=]+",
                ),
            ),
        ]
    )

    classifier: Any = LogisticRegression(
        C=C,
        max_iter=2000,
        class_weight="balanced",  # small categories matter; macro-F1 is the metric
        random_state=random_state,
        # n_jobs is deliberately not passed. It was set to None, which is the
        # default, so it did nothing except create a compatibility surface -
        # and scikit-learn removed it from LogisticRegression, which broke
        # training entirely on a newer version than the one developed against.
        # CI caught it; a local run never could, because the local install was
        # older.
    )
    if calibrate:
        # Logistic regression is already reasonably calibrated, but class
        # weighting distorts it, and the review queue depends on the number.
        classifier = CalibratedClassifierCV(classifier, method="sigmoid", cv=3)

    return Pipeline(
        [
            ("lower", FunctionTransformer(_lowercase, validate=False)),
            ("features", vectorizer),
            ("clf", classifier),
        ]
    )


@dataclass
class CategoryModel:
    """A fitted categorizer, with everything needed to use and audit it."""

    pipeline: Pipeline
    classes: list[str]
    model_name: str = "tfidf_lr"
    trained_at: str = ""
    #: Training-set size, metrics and anything else worth reporting.
    meta: dict[str, Any] = field(default_factory=dict)

    MODEL_FILE = "categorizer.joblib"
    META_FILE = "categorizer.meta.json"

    # -- prediction --------------------------------------------------------

    def predict_proba_frame(self, texts: list[str] | pd.Series) -> pd.DataFrame:
        """Class probabilities as a DataFrame, columns named by category."""
        probabilities = self.pipeline.predict_proba(list(texts))
        return pd.DataFrame(probabilities, columns=self.classes)

    def predict(self, texts: list[str] | pd.Series, *, top_k: int = 2) -> list[Prediction]:
        """Predict a category and confidence for each text."""
        if len(texts) == 0:
            return []
        probabilities = self.pipeline.predict_proba(list(texts))
        classes = np.asarray(self.classes)

        out: list[Prediction] = []
        for row in probabilities:
            order = np.argsort(row)[::-1]
            best = int(order[0])
            alternatives = [
                (str(classes[int(i)]), float(row[int(i)])) for i in order[1 : top_k + 1]
            ]
            out.append(
                Prediction(
                    category=str(classes[best]),
                    confidence=float(row[best]),
                    alternatives=alternatives,
                )
            )
        return out

    def predict_one(self, narration: str, **kwargs: Any) -> Prediction:
        """Predict for a single raw narration, building the text feature here."""
        return self.predict([build_text_feature(narration, **kwargs)])[0]

    # -- persistence -------------------------------------------------------

    def save(self, directory: str | Path) -> Path:
        """Save the fitted pipeline and its metadata."""
        import joblib

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        model_path = directory / self.MODEL_FILE
        joblib.dump({"pipeline": self.pipeline, "classes": self.classes}, model_path)

        meta = {
            "model_name": self.model_name,
            "trained_at": self.trained_at,
            "classes": self.classes,
            **self.meta,
        }
        (directory / self.META_FILE).write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
        return model_path

    @classmethod
    def load(cls, directory: str | Path) -> CategoryModel:
        """Load a saved model."""
        import joblib

        directory = Path(directory)
        model_path = directory / cls.MODEL_FILE
        if not model_path.is_file():
            raise FileNotFoundError(
                f"No trained categorizer at {model_path}. "
                "Run: python scripts/train_categorizer.py"
            )
        payload = joblib.load(model_path)

        meta: dict[str, Any] = {}
        meta_path = directory / cls.META_FILE
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        return cls(
            pipeline=payload["pipeline"],
            classes=list(payload["classes"]),
            model_name=meta.get("model_name", "tfidf_lr"),
            trained_at=meta.get("trained_at", ""),
            meta=meta,
        )

    @classmethod
    def exists(cls, directory: str | Path) -> bool:
        return (Path(directory) / cls.MODEL_FILE).is_file()


def train_model(
    dataset: LabeledDataset,
    *,
    model_name: str = "tfidf_lr",
    random_state: int = 20261220,
    calibrate: bool = True,
    **pipeline_kwargs: Any,
) -> CategoryModel:
    """Fit a categorizer on a labeled dataset."""
    if len(dataset) == 0:
        raise ValueError("Cannot train on an empty dataset")

    counts = dataset.class_counts()
    if len(counts) < 2:
        raise ValueError(
            f"Training needs at least two categories, found: {list(counts.index)}"
        )

    # Calibration uses cross-validation, which needs enough examples of every
    # class in every fold; fall back rather than fail on a tiny dataset.
    smallest = int(counts.min())
    if calibrate and smallest < 3:
        calibrate = False

    if model_name == "lightgbm":
        pipeline = _build_lightgbm_pipeline(random_state=random_state, **pipeline_kwargs)
    else:
        pipeline = build_tfidf_lr_pipeline(
            calibrate=calibrate, random_state=random_state, **pipeline_kwargs
        )

    pipeline.fit(dataset.X, dataset.y)

    classes = [str(c) for c in pipeline.named_steps["clf"].classes_]

    return CategoryModel(
        pipeline=pipeline,
        classes=classes,
        model_name=model_name,
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        meta={
            "n_training_examples": len(dataset),
            "n_classes": len(classes),
            "smallest_class": smallest,
            "calibrated": calibrate,
            "class_counts": {str(k): int(v) for k, v in counts.items()},
            **{f"dataset_{k}": v for k, v in dataset.meta.items()},
        },
    )


def _build_lightgbm_pipeline(*, random_state: int = 20261220, **kwargs: Any) -> Pipeline:
    """TF-IDF into LightGBM, for comparison against the linear baseline."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "LightGBM is not installed. Install it with: pip install 'fincat[ml]'"
        ) from exc

    base = build_tfidf_lr_pipeline(calibrate=False, random_state=random_state, **kwargs)
    return Pipeline(
        [
            ("lower", base.named_steps["lower"]),
            ("features", base.named_steps["features"]),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.1,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=random_state,
                    verbose=-1,
                ),
            ),
        ]
    )


def model_dir() -> Path:
    """Where trained models are stored."""
    return load_settings().path("models_dir")


def load_default_model() -> CategoryModel | None:
    """Load the trained categorizer, or None when there is none yet.

    The app must work before a model is trained: the rule layers alone already
    categorize most transactions, so a missing model degrades the result rather
    than breaking the page.
    """
    directory = model_dir()
    if not CategoryModel.exists(directory):
        return None
    try:
        return CategoryModel.load(directory)
    except Exception:
        return None


def validate_classes(model: CategoryModel) -> list[str]:
    """Categories the model predicts that are not in the taxonomy.

    Editing ``categories.yaml`` after training leaves a model predicting labels
    that no longer exist; this is how the UI notices it must be retrained.
    """
    known = set(load_categories().names)
    return [c for c in model.classes if c not in known]


__all__ = [
    "CategoryModel",
    "Prediction",
    "build_tfidf_lr_pipeline",
    "load_default_model",
    "model_dir",
    "train_model",
    "validate_classes",
]
