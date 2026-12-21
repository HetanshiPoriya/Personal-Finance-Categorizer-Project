"""Forecast page: what next month is likely to cost.

A forecast with no error bar and no stated method is a guess wearing a suit.
This page shows the interval, names the method that was chosen, and reports how
it did against a moving-average baseline in the backtest - including the cases
where the baseline won and was kept.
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
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from fincat.analytics.forecast import monthly_totals  # noqa: E402
from state import (  # noqa: E402
    analytics,
    empty_state,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

page_setup("Forecast", "🔮")
sidebar()

st.title("Next month")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a few months of statements to get a forecast.")
    st.stop()

result = analytics()
forecast = result.forecast
pacing = result.pacing

COLOUR = "#4C9A8F"
BAND = "rgba(76, 154, 143, 0.18)"

if forecast.caveat:
    st.warning(forecast.caveat)


# --------------------------------------------------------------------------- #
# The headline, with its interval
# --------------------------------------------------------------------------- #

st.subheader(f"Forecast for {forecast.month.strftime('%B %Y')}")

columns = st.columns(3)
columns[0].metric("Expected spend", rupees(forecast.total))
columns[1].metric(
    "Likely range",
    f"{rupees(forecast.lower)} - {rupees(forecast.upper)}",
    help="The band the total should fall inside. A wide band means your "
    "spending varies a lot month to month, not that the forecast is broken.",
)
if pacing:
    columns[2].metric(
        "This month at current pace",
        rupees(pacing["projected_total"]),
        help=f"{rupees(pacing['spent_so_far'])} spent over "
        f"{pacing['days_elapsed']} of {pacing['days_in_month']} days, "
        "projected forward in a straight line.",
    )


# --------------------------------------------------------------------------- #
# History and the forecast on one axis
# --------------------------------------------------------------------------- #

history = monthly_totals(frame)

if len(history) >= 2:
    months = [period.to_timestamp() for period in history.index]
    next_month = forecast.month.to_timestamp()

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=months,
            y=list(history.values),
            mode="lines+markers",
            name="Actual",
            line={"color": COLOUR, "width": 2.5},
            hovertemplate="%{x|%b %Y}: ₹%{y:,.0f}<extra></extra>",
        )
    )
    # The band is drawn as a closed shape so the uncertainty reads as a region
    # rather than as three competing predictions.
    figure.add_trace(
        go.Scatter(
            x=[months[-1], next_month, next_month, months[-1]],
            y=[
                history.values[-1],
                forecast.upper,
                forecast.lower,
                history.values[-1],
            ],
            fill="toself",
            fillcolor=BAND,
            line={"width": 0},
            name="Likely range",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[months[-1], next_month],
            y=[history.values[-1], forecast.total],
            mode="lines+markers",
            name="Forecast",
            line={"color": COLOUR, "width": 2.5, "dash": "dot"},
            hovertemplate="%{x|%b %Y}: ₹%{y:,.0f}<extra></extra>",
        )
    )
    figure.update_layout(
        height=380,
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.2, "title": None},
        yaxis_title=None,
        xaxis_title=None,
    )
    st.plotly_chart(figure, use_container_width=True)
else:
    st.info(
        "At least two complete months are needed to plot a trend. The forecast "
        "above is still shown, but treat it as a placeholder until more "
        "statements are imported."
    )


# --------------------------------------------------------------------------- #
# Per category
# --------------------------------------------------------------------------- #

if forecast.categories:
    st.divider()
    st.subheader("By category")

    table = pd.DataFrame(
        {
            "Category": [c.category for c in forecast.categories],
            "Forecast": [c.predicted for c in forecast.categories],
            "Low": [c.lower for c in forecast.categories],
            "High": [c.upper for c in forecast.categories],
            "Of which recurring": [c.recurring_component for c in forecast.categories],
            "Method": [c.method for c in forecast.categories],
            "Months of history": [c.history_months for c in forecast.categories],
        }
    ).sort_values("Forecast", ascending=False)

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Forecast": st.column_config.NumberColumn(format="₹%.0f"),
            "Low": st.column_config.NumberColumn(format="₹%.0f"),
            "High": st.column_config.NumberColumn(format="₹%.0f"),
            "Of which recurring": st.column_config.NumberColumn(
                format="₹%.0f",
                help="Subscriptions and bills whose amount and date are already "
                "known. These are added, not predicted.",
            ),
            "Method": st.column_config.TextColumn(
                help="The method that won the backtest for this category"
            ),
        },
    )

    rising = forecast.rising(top=3)
    if rising:
        st.caption(
            "Trending up: "
            + "; ".join(f"{c.category} ({rupees(c.predicted)})" for c in rising)
            + "."
        )


# --------------------------------------------------------------------------- #
# Did the forecast earn its keep?
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("How the method was chosen")

st.caption(
    "Every method was tested by walking forward through the history: predict a "
    "month using only the months before it, then compare with what actually "
    "happened. A method is only used instead of the moving-average baseline "
    "when it beats it by at least 5 percent, so complexity has to pay for "
    "itself."
)

if forecast.categories:
    comparison = pd.DataFrame(
        {
            "Category": [c.category for c in forecast.categories],
            "Method used": [c.method for c in forecast.categories],
            "Its error": [c.mae for c in forecast.categories],
            "Baseline error": [c.baseline_mae for c in forecast.categories],
            "Improvement": [c.improvement_over_baseline for c in forecast.categories],
            "Baseline kept": [c.used_baseline for c in forecast.categories],
        }
    ).sort_values("Improvement", ascending=False)

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Its error": st.column_config.NumberColumn(
                format="₹%.0f", help="Mean absolute error across the backtest months"
            ),
            "Baseline error": st.column_config.NumberColumn(format="₹%.0f"),
            "Improvement": st.column_config.NumberColumn(
                format="%.1f%%", help="How much better than the baseline, in percent"
            ),
            "Baseline kept": st.column_config.CheckboxColumn(
                help="Ticked where nothing beat the baseline by enough to be worth using"
            ),
        },
    )

    kept = sum(1 for c in forecast.categories if c.used_baseline)
    if kept:
        st.caption(
            f"The baseline was kept for {kept} of {len(forecast.categories)} "
            "categories. That is a result, not a failure: for spending that is "
            "essentially flat plus noise, the average of recent months is hard "
            "to improve on, and a fancier method would only fit the noise."
        )

with st.expander("What each method does"):
    st.markdown(
        """
        | Method | What it predicts |
        | --- | --- |
        | `moving_average` | The mean of the last few months. **This is the baseline.** |
        | `last_value` | Exactly what happened last month. |
        | `median` | The median of recent months, which ignores one-off spikes. |
        | `damped_trend` | Last month plus a fraction of the recent trend, so the trend fades rather than running away. |
        | `linear_trend` | A straight line fitted through the history and extended one month. |
        | `seasonal_naive` | The same month last year, for spending with an annual shape. |

        Category forecasts are summed for the total, and the intervals are
        combined in quadrature rather than added, because the categories do not
        all overshoot in the same month - adding the intervals would produce a
        band so wide it says nothing.
        """
    )
