"""Model page: the feedback loop, made visible.

Corrections are only worth collecting if they get back into the model, and the
person making them should be able to see that happen. This page shows how stale
the model is, retrains it on the synthetic set plus every correction, and
manages the rules that bypass the model entirely.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_APP = Path(__file__).resolve().parents[1]
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from fincat.categorize.dataset import (  # noqa: E402
    LabeledDataset,
    build_synthetic_dataset,
    dataset_from_transactions,
    split_by_merchant,
)
from fincat.categorize.evaluate import evaluate, text_report  # noqa: E402
from fincat.categorize.models import model_dir, train_model  # noqa: E402
from fincat.categorize.rules import MatchOn, UserRule  # noqa: E402
from fincat.config import load_settings  # noqa: E402
from fincat.schema import SOURCE_MODEL, SOURCE_RULE, SOURCE_USER  # noqa: E402
from state import (  # noqa: E402
    category_options,
    clear_caches,
    get_database,
    get_model,
    page_setup,
    reload_model,
    sidebar,
    transactions,
)

page_setup("Model", "🧠")
sidebar()

st.title("Model and rules")

database = get_database()
model = get_model()
frame = transactions()
settings = load_settings()


# --------------------------------------------------------------------------- #
# How the three layers are actually dividing the work
# --------------------------------------------------------------------------- #

st.subheader("Where categories come from")
st.caption(
    "Most transactions should never reach the model. A merchant dictionary "
    "lookup is exact and free; the model exists for the shop that is not in any "
    "dictionary."
)

if frame.empty:
    st.info("No transactions yet, so there is nothing to measure.")
else:
    sources = frame["category_source"].fillna("UNKNOWN").value_counts()
    labels = {
        SOURCE_RULE: "Rule or dictionary",
        SOURCE_MODEL: "Model",
        SOURCE_USER: "Corrected by you",
    }
    columns = st.columns(len(sources))
    for column, (source, count) in zip(columns, sources.items(), strict=False):
        column.metric(
            labels.get(source, str(source)),
            f"{count:,}",
            delta=f"{count / len(frame):.0%}",
            delta_color="off",
        )


# --------------------------------------------------------------------------- #
# Staleness
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("Current model")

threshold = int(settings.get("categorizer.retrain_after_corrections", 50))
pending = database.corrections_since_training(model.trained_at if model else None)

status = st.columns(4)
if model is None:
    status[0].metric("Status", "Not trained")
else:
    status[0].metric("Status", "Trained")
    status[1].metric("Categories", len(model.classes))
    status[2].metric(
        "Trained",
        model.trained_at[:10] if model.trained_at else "unknown",
    )
status[3].metric(
    "Corrections since",
    pending,
    help=f"The model is retrained automatically in the script once this passes {threshold}",
)

if model is None:
    st.warning(
        "No model is saved yet, so uncategorized merchants fall through to the "
        "fallback category. Train one below, or run "
        "`python scripts/train_categorizer.py`."
    )
elif pending >= threshold:
    st.warning(
        f"{pending} corrections have arrived since this model was trained, past "
        f"the threshold of {threshold}. Retraining will fold them in."
    )
elif pending:
    st.info(
        f"{pending} correction(s) waiting. Retraining now is fine, but the gain "
        f"is small until there are around {threshold}."
    )
else:
    st.success("The model has seen every correction.")


# --------------------------------------------------------------------------- #
# Retrain
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("Retrain")

st.caption(
    "Training uses the synthetic merchant set plus every transaction you have "
    "corrected by hand. Your corrections are weighted by being real: they are "
    "the only labels that came from a person looking at their own statement."
)

options = st.columns(3)
per_merchant = options[0].slider(
    "Renderings per merchant", min_value=4, max_value=24, value=14,
    help="How many narration variants to generate for each known merchant",
)
unknown_merchants = options[1].slider(
    "Unlisted merchant examples", min_value=500, max_value=8000, value=5000, step=500,
    help="Composed shop names like 'SHREE PHARMACY'. These teach the vocabulary "
    "that decides an unseen merchant's category, rather than memorised brands.",
)
include_corrections = options[2].checkbox(
    "Include my corrections", value=True, disabled=database.count_corrections() == 0
)

if st.button("Train now", type="primary"):
    with st.status("Training...", expanded=True) as box:
        st.write("Generating the synthetic training set...")
        dataset = build_synthetic_dataset(
            n_per_merchant=per_merchant,
            include_unknown_merchants=unknown_merchants,
        )
        st.write(f"{len(dataset):,} synthetic examples")

        if include_corrections:
            corrected = frame[frame["category_source"] == SOURCE_USER]
            if not corrected.empty:
                real = dataset_from_transactions(corrected, source="real")
                dataset = LabeledDataset(
                    frame=pd.concat([dataset.frame, real.frame], ignore_index=True),
                    meta={**dataset.meta, "real_examples": len(real)},
                )
                st.write(f"Added {len(real):,} of your own corrections")

        st.write("Splitting by merchant, so no merchant appears in both halves...")
        train, test = split_by_merchant(dataset, test_fraction=0.2)

        st.write(f"Fitting on {len(train):,} examples...")
        trained = train_model(train)

        st.write("Evaluating on merchants the model has never seen...")
        result = evaluate(trained, test)

        trained.save(model_dir())
        reload_model()
        box.update(label="Training complete", state="complete", expanded=False)

    st.success(
        f"Trained on {len(train):,} examples. Macro-F1 on held-out merchants: "
        f"**{result.macro_f1:.3f}**, accuracy **{result.accuracy:.3f}**."
    )
    st.caption(
        "Macro-F1 averages each category equally, so a category you rarely use "
        "counts as much as Food. Plain accuracy would hide a model that gets "
        "every rare category wrong."
    )
    st.code(text_report(result))

with st.expander("Why the split is by merchant, not by row"):
    st.markdown(
        """
        Splitting rows at random lets the same merchant appear in both the
        training and the test half. The model then scores brilliantly by
        memorising brand names, and collapses on the first shop it has not
        seen - which is the only case that actually needs a model, because a
        known brand is already handled by the dictionary.

        Holding out whole merchants measures the thing that matters: given a
        narration for a shop that is in no dictionary, can the category be
        inferred from the words? The first version of this model scored 0.999
        on seen merchants and 0.304 on unseen ones, which is a model that had
        learned nothing generalisable at all.
        """
    )


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("Your rules")
st.caption(
    "A rule is checked before the dictionary and before the model, so it always "
    "wins. Use one where the general answer is wrong for you: a gym membership "
    "that belongs under Health rather than Subscriptions, say."
)

rules = database.load_rules()

with st.form("new_rule", clear_on_submit=True):
    fields = st.columns([1, 2, 2, 1])
    match_on = fields[0].selectbox(
        "Match on",
        options=list(MatchOn),
        format_func=lambda m: {
            MatchOn.MERCHANT: "Merchant",
            MatchOn.UPI_HANDLE: "UPI handle",
            MatchOn.KEYWORD: "Keyword in narration",
        }[m],
    )
    pattern = fields[1].text_input("Pattern", placeholder="e.g. CULT FIT")
    category = fields[2].selectbox("Category", options=category_options())
    submitted = fields[3].form_submit_button("Add", type="primary")

    if submitted:
        if not pattern.strip():
            st.error("A rule needs something to match on.")
        else:
            try:
                database.save_rule(
                    UserRule(match_on=match_on, pattern=pattern, category=category)
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                clear_caches()
                st.success(f"Rule added: {pattern} to {category}.")
                st.rerun()

if not rules:
    st.caption("No rules yet.")
else:
    for rule in rules:
        row = st.columns([2, 3, 3, 1])
        row[0].write(rule.match_on.value.replace("_", " ").title())
        row[1].code(rule.normalized_pattern, language=None)
        row[2].write(rule.category)
        if row[3].button("Delete", key=f"delete_rule_{rule.rule_id}"):
            database.delete_rule(rule.rule_id)
            clear_caches()
            st.rerun()

    st.caption(
        "Deleting a rule does not change categories that are already stored. "
        "Re-import the statement to recategorize those rows."
    )


# --------------------------------------------------------------------------- #
# Correction history
# --------------------------------------------------------------------------- #

corrections = database.load_corrections()
if not corrections.empty:
    st.divider()
    st.subheader("Corrections you have made")
    st.dataframe(
        corrections.rename(
            columns={
                "corrected_at": "When",
                "old_category": "Was",
                "new_category": "Changed to",
            }
        )[["When", "Was", "Changed to"]],
        hide_index=True,
        use_container_width=True,
        height=300,
    )
