"""
EarlyFlag: credit default risk app (CS4232 Machine Learning, Track A).

Loads the tuned XGBoost pipeline saved from the notebook and predicts whether
a borrower will default on next month's repayment.
"""

import __main__

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="EarlyFlag", page_icon=":triangular_flag_on_post:", layout="wide")


# The saved pipeline contains a FunctionTransformer that calls clean_categories.
# Pickle stores only the function's name (as __main__.clean_categories), so the
# same function must exist in __main__ before the model is loaded.
def clean_categories(X):
    X = X.copy()
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    return X


__main__.clean_categories = clean_categories


@st.cache_resource
def load_model():
    bundle = joblib.load("final_model.joblib")
    return bundle["model"], float(bundle["threshold"]), bundle["features"]


model, TUNED_THRESHOLD, FEATURES = load_model()

# ---------------------------------------------------------------- colours and style
NAVY, TEAL, RED, AMBER, GREEN, GREY = "#0B1F3A", "#0E9F8E", "#D64545", "#E8A33D", "#2E9E5B", "#8A94A6"

st.markdown(
    f"""
<style>
.block-container {{padding-top: 1.6rem; max-width: 1250px;}}
.hero {{
    background: linear-gradient(120deg, {NAVY} 0%, #16406B 60%, {TEAL} 130%);
    color: white; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
}}
.hero h1 {{color: white; margin: 0; font-size: 2.3rem; letter-spacing: -0.5px;}}
.hero p {{color: #D6E4F0; margin: 0.3rem 0 0 0; font-size: 1.05rem;}}
.card {{
    background: white; border: 1px solid #E4E8EF; border-radius: 14px;
    padding: 1.1rem 1.3rem; box-shadow: 0 1px 3px rgba(11,31,58,0.06);
}}
.verdict {{border-radius: 14px; padding: 1rem 1.3rem; color: white; margin-bottom: 0.8rem;}}
.verdict h3 {{color: white; margin: 0 0 0.2rem 0; font-size: 1.35rem;}}
.verdict p {{margin: 0; font-size: 0.95rem; opacity: 0.95;}}
.chip {{
    display: inline-block; padding: 0.25rem 0.6rem; margin: 0.15rem; border-radius: 999px;
    font-size: 0.8rem; font-weight: 600; color: white;
}}
.small {{color: {GREY}; font-size: 0.85rem;}}
div[data-testid="stMetricValue"] {{font-size: 1.6rem;}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- labels
SEX_OPTIONS = {1: "Male", 2: "Female"}
EDU_OPTIONS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Others"}
MAR_OPTIONS = {1: "Married", 2: "Single", 3: "Others"}
PAY_OPTIONS = {
    -2: "No balance", -1: "Paid in full", 0: "Minimum paid",
    1: "1 month late", 2: "2 months late", 3: "3 months late", 4: "4 months late",
    5: "5 months late", 6: "6 months late", 7: "7 months late", 8: "8+ months late",
}
MONTHS = ["Latest", "2 mo. ago", "3 mo. ago", "4 mo. ago", "5 mo. ago", "6 mo. ago"]
LONG_MONTHS = ["latest month", "2 months ago", "3 months ago", "4 months ago", "5 months ago", "6 months ago"]
SHORT_MONTHS = ["M-1", "M-2", "M-3", "M-4", "M-5", "M-6"]
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

FRIENDLY = {
    "LIMIT_BAL": "Credit limit", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status",
    "AGE": "Age",
    **{c: f"Repayment status, {m}" for c, m in zip(PAY_STATUS_COLS, LONG_MONTHS)},
    **{c: f"Bill, {m}" for c, m in zip(BILL_COLS, LONG_MONTHS)},
    **{c: f"Amount paid, {m}" for c, m in zip(PAY_AMT_COLS, LONG_MONTHS)},
}

# ---------------------------------------------------------------- example borrowers
EXAMPLES = {
    "Low risk": {
        "LIMIT_BAL": 300000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 38,
        **dict(zip(PAY_STATUS_COLS, [-1] * 6)),
        **dict(zip(BILL_COLS, [12000, 11500, 13000, 9000, 10000, 8500])),
        **dict(zip(PAY_AMT_COLS, [11500, 13000, 9000, 10000, 8500, 9000])),
    },
    "Borderline": {
        "LIMIT_BAL": 120000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 31,
        **dict(zip(PAY_STATUS_COLS, [0, 0, 0, 0, 0, 0])),
        **dict(zip(BILL_COLS, [85000, 82000, 79000, 76000, 72000, 70000])),
        **dict(zip(PAY_AMT_COLS, [3000, 3000, 2800, 3000, 2600, 2500])),
    },
    "High risk": {
        "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 27,
        **dict(zip(PAY_STATUS_COLS, [2, 2, 2, 2, 0, 0])),
        **dict(zip(BILL_COLS, [49000, 48000, 46500, 45000, 44000, 43000])),
        **dict(zip(PAY_AMT_COLS, [0, 0, 1000, 0, 1500, 1600])),
    },
}
DEFAULTS = EXAMPLES["Borderline"]


def load_values(values):
    for key, value in values.items():
        st.session_state[key] = value


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("threshold", TUNED_THRESHOLD)


# ---------------------------------------------------------------- model helpers
def predict(borrower):
    return float(model.predict_proba(borrower)[0, 1])


def contributions(borrower):
    """Per-feature contributions (log-odds) from XGBoost, summed back to the original 23 fields."""
    prep = model[:-1]
    Xt = prep.transform(borrower)
    booster = model.named_steps["model"].get_booster()
    contrib = booster.predict(xgb.DMatrix(np.asarray(Xt, dtype=float)), pred_contribs=True)[0][:-1]
    names = model.named_steps["prep"].get_feature_names_out()
    totals = {}
    for name, value in zip(names, contrib):
        raw = name.split("__", 1)[1]
        original = next((c for c in ("SEX", "EDUCATION", "MARRIAGE") if raw.startswith(c + "_")), raw)
        totals[original] = totals.get(original, 0.0) + float(value)
    return pd.Series(totals)


def risk_band(p, t):
    if p < t:
        return "Low risk", GREEN
    if p < 0.35:
        return "Moderate risk", AMBER
    if p < 0.6:
        return "High risk", RED
    return "Very high risk", "#A61E1E"


def gauge(p, t):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "font": {"size": 44, "color": NAVY}, "valueformat": ".1f"},
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": GREY},
            "bar": {"color": NAVY, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, t * 100], "color": "#D8F0E2"},
                {"range": [t * 100, 35], "color": "#FBEBD0"},
                {"range": [35, 60], "color": "#F6D2D2"},
                {"range": [60, 100], "color": "#EDB5B5"},
            ],
            "threshold": {"line": {"color": RED, "width": 4}, "thickness": 0.9, "value": t * 100},
        },
    ))
    fig.update_layout(height=250, margin=dict(l=25, r=25, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def driver_chart(contrib):
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
    colours = [RED if v > 0 else GREEN for v in top.values]
    fig = go.Figure(go.Bar(
        x=top.values, y=[FRIENDLY.get(i, i) for i in top.index], orientation="h",
        marker_color=colours,
        hovertemplate="%{y}<br>Effect on risk (log-odds): %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=GREY, line_width=1)
    fig.update_layout(
        height=330, margin=dict(l=10, r=10, t=10, b=30), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Pushes risk down  ←   →  Pushes risk up",
        xaxis=dict(gridcolor="#EEF1F5", zeroline=False), font=dict(size=12),
    )
    return fig


def history_chart(values):
    months = SHORT_MONTHS[::-1]
    bills = [values[c] for c in BILL_COLS][::-1]
    paid = [values[c] for c in PAY_AMT_COLS][::-1]
    fig = go.Figure()
    fig.add_bar(x=months, y=bills, name="Bill", marker_color="#C9D6E8")
    fig.add_bar(x=months, y=paid, name="Paid", marker_color=TEAL)
    fig.add_scatter(x=months, y=[values["LIMIT_BAL"]] * 6, name="Credit limit", mode="lines",
                    line=dict(color=NAVY, dash="dash", width=2))
    fig.update_layout(
        barmode="group", height=300, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.12, x=0), yaxis=dict(gridcolor="#EEF1F5"),
    )
    return fig


def status_chips(values):
    chips = []
    for c, m in zip(PAY_STATUS_COLS[::-1], SHORT_MONTHS[::-1]):
        v = values[c]
        colour = GREEN if v <= -1 else (TEAL if v == 0 else (AMBER if v == 1 else RED))
        chips.append(f"<span class='chip' style='background:{colour}'>{m}: {PAY_OPTIONS[v]}</span>")
    return "".join(chips)


# ---------------------------------------------------------------- header
st.markdown(
    """
<div class="hero">
  <h1>🚩 EarlyFlag</h1>
  <p>Spot borrowers at risk of default before they miss a payment, so loan officers can step in early.</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Load an example")
    for name, values in EXAMPLES.items():
        st.button(f"{name} borrower", on_click=load_values, args=(values,), width="stretch")

    st.markdown("### Officer capacity")
    st.slider(
        "Decision threshold", min_value=0.05, max_value=0.80, step=0.01, key="threshold",
        help="Borrowers whose probability of default is at or above this value are flagged.",
    )
    st.button("Reset to tuned threshold", on_click=lambda: st.session_state.update(threshold=TUNED_THRESHOLD),
              width="stretch")
    st.markdown(
        f"<p class='small'>The tuned threshold is <b>{TUNED_THRESHOLD:.2f}</b>, which maximised F2 on "
        "validation data (recall 86%, precision 32%). Raising it flags fewer borrowers: fewer wasted calls, "
        "but more defaulters missed.</p>",
        unsafe_allow_html=True,
    )

threshold = st.session_state["threshold"]
tab_assess, tab_about = st.tabs(["Assess a borrower", "About the model"])

# ---------------------------------------------------------------- assess tab
with tab_assess:
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown("#### Borrower profile")
        a, b = st.columns(2)
        a.number_input("Credit limit", min_value=0, step=10000, key="LIMIT_BAL")
        b.number_input("Age", min_value=18, max_value=100, step=1, key="AGE")
        a, b, c = st.columns(3)
        a.selectbox("Sex", list(SEX_OPTIONS), format_func=SEX_OPTIONS.get, key="SEX")
        b.selectbox("Education", list(EDU_OPTIONS), format_func=EDU_OPTIONS.get, key="EDUCATION")
        c.selectbox("Marital status", list(MAR_OPTIONS), format_func=MAR_OPTIONS.get, key="MARRIAGE")

        st.markdown("#### Last six months")
        h = st.columns([1.0, 2.0, 1.4, 1.4])
        for col, text in zip(h, ["Month", "Repayment status", "Bill", "Paid"]):
            col.markdown(f"<span class='small'><b>{text}</b></span>", unsafe_allow_html=True)
        for month, pay_col, bill_col, amt_col in zip(MONTHS, PAY_STATUS_COLS, BILL_COLS, PAY_AMT_COLS):
            row = st.columns([1.0, 2.0, 1.4, 1.4])
            row[0].markdown(f"<div style='padding-top:0.45rem'>{month}</div>", unsafe_allow_html=True)
            row[1].selectbox(month, list(PAY_OPTIONS), format_func=PAY_OPTIONS.get, key=pay_col,
                             label_visibility="collapsed")
            row[2].number_input(f"Bill {month}", step=1000, key=bill_col, label_visibility="collapsed")
            row[3].number_input(f"Paid {month}", min_value=0, step=1000, key=amt_col,
                                label_visibility="collapsed")

    values = {col: st.session_state[col] for col in FEATURES}
    borrower = pd.DataFrame([values])[FEATURES]
    p = predict(borrower)
    flagged = p >= threshold
    band, band_colour = risk_band(p, threshold)

    with right:
        st.markdown("#### Prediction")
        verdict_colour = RED if flagged else GREEN
        verdict_title = "Predicted class: DEFAULT (1)" if flagged else "Predicted class: NO DEFAULT (0)"
        verdict_text = (
            f"Risk is at or above the {threshold:.0%} threshold. Recommend an early call to review the repayment plan."
            if flagged else
            f"Risk is below the {threshold:.0%} threshold. No action needed this month."
        )
        st.markdown(
            f"<div class='verdict' style='background:{verdict_colour}'><h3>{verdict_title}</h3>"
            f"<p>{verdict_text}</p></div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(gauge(p, threshold), width="stretch", config={"displayModeBar": False})
        st.markdown(
            f"<div style='display:flex;gap:0.6rem;justify-content:center;margin-top:-0.5rem'>"
            f"<span class='chip' style='background:{band_colour};font-size:0.95rem;padding:0.4rem 0.9rem'>{band}</span>"
            f"<span class='chip' style='background:{NAVY};font-size:0.95rem;padding:0.4rem 0.9rem'>"
            f"Threshold {threshold:.2f}</span></div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Why this prediction?")
        st.plotly_chart(driver_chart(contributions(borrower)), width="stretch",
                        config={"displayModeBar": False})
        st.markdown(
            "<p class='small'>Each bar is how much that field moved <i>this</i> borrower's risk, from XGBoost's "
            "own contribution scores. Red bars raise the risk and green bars lower it.</p>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### Payment history")
    st.markdown(status_chips(values), unsafe_allow_html=True)
    st.plotly_chart(history_chart(values), width="stretch", config={"displayModeBar": False})
    st.caption(
        "A flag is a reason to check in with the borrower, not a verdict. At the tuned threshold roughly "
        "two in three flagged borrowers will in fact pay."
    )

# ---------------------------------------------------------------- about tab
with tab_about:
    st.markdown("#### How EarlyFlag works")
    st.markdown(
        """
EarlyFlag predicts whether a credit card client will **default on next month's repayment**. It was trained on the
UCI *Default of Credit Card Clients* dataset (Yeh & Lien, 2009): 30,000 clients from Taiwan, with 22% defaulting.

**Pipeline:** undocumented category codes are cleaned, numeric fields are standardised, categorical fields are
one-hot encoded, and the result goes into a tuned **XGBoost** model (600 trees of depth 3, learning rate 0.03).
All of these steps were fitted on training data only.

**Why the threshold is low:** missing a defaulter costs the lender the loan, while flagging a good borrower costs
one phone call. The model was therefore tuned for the **F2-score**, which weights recall more than precision, and
the threshold that maximised F2 on validation data was 0.12.
"""
    )
    st.markdown("#### Results on the held-out test set")
    st.dataframe(
        pd.DataFrame({
            "Model": ["Logistic regression (baseline)", "XGBoost", "XGBoost (EarlyFlag)"],
            "Threshold": [0.50, 0.50, 0.12],
            "F2": [0.296, 0.394, 0.631],
            "Recall": [0.258, 0.358, 0.842],
            "Precision": [0.728, 0.664, 0.314],
            "ROC-AUC": [0.718, 0.772, 0.772],
        }),
        hide_index=True, width="stretch",
    )
    st.markdown("#### Limitations")
    st.markdown(
        """
- The data comes from Taiwan in 2005, not from the client's own borrowers. The model should be retrained on local data before real use.
- At the tuned threshold about 59% of clients are flagged. If officers cannot reach that many, raise the threshold with the slider.
- Error rates differ by sex: female defaulters were missed more often (17% vs 11% on validation). This should be monitored and mitigated before deployment.
"""
    )