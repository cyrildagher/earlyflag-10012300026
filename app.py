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
BG, CARD, BORDER = "#09090B", "#121215", "#26262B"
TEXT, MUTED, GREY = "#F2F2F3", "#9A9AA3", "#6B6B74"
ORANGE, ORANGE_SOFT, GREEN, AMBER, RED = "#FF6B1A", "#FF9A5C", "#3FB984", "#F5B544", "#FF4D4D"
NAVY = TEXT

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, p, label, input, button, div {{font-family: 'Inter', sans-serif;}}
.stApp {{
    background:
      radial-gradient(900px 420px at 50% -120px, rgba(255,107,26,0.28), transparent 70%),
      {BG};
}}
.block-container {{padding-top: 2.2rem; max-width: 1240px;}}
header[data-testid="stHeader"] {{background: transparent;}}
section[data-testid="stSidebar"] {{background: #0D0D10; border-right: 1px solid {BORDER};}}

.hero {{text-align: center; padding: 1.2rem 0 1.6rem 0;}}
.pill {{
    display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.3rem 0.8rem;
    border: 1px solid {BORDER}; border-radius: 999px; background: rgba(255,255,255,0.03);
    color: {MUTED}; font-size: 0.78rem; font-weight: 500; letter-spacing: 0.2px;
}}
.pill .dot {{width: 7px; height: 7px; border-radius: 50%; background: {ORANGE}; box-shadow: 0 0 10px {ORANGE};}}

.hero .title {{
    color: {TEXT}; font-size: 3.1rem; font-weight: 700; letter-spacing: -1.5px; line-height: 1.05;
    margin: 0.9rem 0 0.5rem 0;
}}
.hero .title span {{
    background: linear-gradient(90deg, {ORANGE} 0%, {ORANGE_SOFT} 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}}
.hero p {{color: {MUTED}; font-size: 1.02rem; max-width: 620px; margin: 0 auto;}}

.stats {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.8rem; margin: 0.4rem 0 1.6rem 0;}}
.stat {{
    background: linear-gradient(180deg, rgba(255,255,255,0.035), rgba(255,255,255,0.01));
    border: 1px solid {BORDER}; border-radius: 14px; padding: 0.85rem 1rem;
}}
.stat .v {{color: {TEXT}; font-size: 1.45rem; font-weight: 700; letter-spacing: -0.5px;}}
.stat .l {{color: {MUTED}; font-size: 0.78rem;}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.008));
    border: 1px solid {BORDER} !important; border-radius: 18px !important;
}}
.section-label {{color: {TEXT}; font-size: 1.05rem; font-weight: 600; margin: 0.1rem 0 0.15rem 0;}}
.section-sub {{color: {MUTED}; font-size: 0.82rem; margin-bottom: 0.6rem;}}
.small {{color: {MUTED}; font-size: 0.82rem;}}

.verdict {{
    border-radius: 16px; padding: 1rem 1.2rem; margin-bottom: 0.4rem;
    border: 1px solid; background: rgba(255,255,255,0.02);
}}
.verdict .k {{font-size: 0.75rem; letter-spacing: 1.2px; text-transform: uppercase; font-weight: 600;}}
.verdict h3 {{color: {TEXT}; margin: 0.15rem 0 0.25rem 0; font-size: 1.4rem; font-weight: 700; padding: 0;}}
.verdict p {{color: {MUTED}; margin: 0; font-size: 0.9rem;}}

.chip {{
    display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.28rem 0.7rem; margin: 0.18rem;
    border-radius: 999px; font-size: 0.78rem; font-weight: 500; color: {TEXT};
    border: 1px solid {BORDER}; background: rgba(255,255,255,0.03);
}}
.chip .dot {{width: 7px; height: 7px; border-radius: 50%;}}

div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stNumberInput input {{
    background: #17171B !important; border-color: {BORDER} !important;
}}
.stButton > button {{
    background: rgba(255,255,255,0.03); border: 1px solid {BORDER}; color: {TEXT}; border-radius: 10px;
}}
.stButton > button:hover {{border-color: {ORANGE}; color: {ORANGE};}}
button[data-baseweb="tab"] p {{font-size: 0.92rem; font-weight: 500;}}
.footer {{text-align: center; color: {GREY}; font-size: 0.78rem; margin-top: 2rem;}}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {{
    background: rgba(255,107,26,0.14) !important; border: 1px solid {ORANGE} !important;
    color: {ORANGE} !important; font-weight: 600; box-shadow: 0 0 18px rgba(255,107,26,0.25);
}}
.author {{
    display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;
    margin-top: 1.4rem; padding: 1rem 1.3rem; border: 1px solid {BORDER}; border-radius: 16px;
    background: linear-gradient(90deg, rgba(255,107,26,0.08), rgba(255,255,255,0.01));
}}
.author-name {{color: {TEXT}; font-weight: 600; font-size: 0.98rem;}}
.author-meta {{color: {MUTED}; font-size: 0.8rem; margin-top: 0.15rem;}}
.author-info {{flex: 1 1 480px;}}
.author-links {{display: flex; flex-direction: column; align-items: flex-end; gap: 0.2rem; flex: 0 0 auto; white-space: nowrap;}}
.author-links a {{color: {ORANGE}; font-size: 0.85rem; font-weight: 500; text-decoration: none;}}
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
MONTHS = ["Latest", "2 mo ago", "3 mo ago", "4 mo ago", "5 mo ago", "6 mo ago"]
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
        "LIMIT_BAL": 100000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 31,
        **dict(zip(PAY_STATUS_COLS, [1, 0, 0, 0, 0, 0])),
        **dict(zip(BILL_COLS, [94000, 91000, 88000, 85000, 82000, 80000])),
        **dict(zip(PAY_AMT_COLS, [3200, 3300, 3100, 3200, 3000, 3000])),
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
        return "High risk", ORANGE
    return "Very high risk", RED


def dark_layout(fig, height, **kw):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=MUTED, size=12), **kw,
    )
    return fig


def gauge(p, t):
    bar_colour = ORANGE if p >= t else GREEN
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "font": {"size": 46, "color": TEXT}, "valueformat": ".1f"},
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": GREY, "tickfont": {"color": GREY}},
            "bar": {"color": bar_colour, "thickness": 0.3},
            "bgcolor": "#18181C",
            "borderwidth": 0,
            "steps": [
                {"range": [0, t * 100], "color": "rgba(63,185,132,0.18)"},
                {"range": [t * 100, 100], "color": "#1C1C21"},
            ],
            "threshold": {"line": {"color": TEXT, "width": 3}, "thickness": 0.95, "value": t * 100},
        },
    ))
    return dark_layout(fig, 240, margin=dict(l=30, r=30, t=15, b=0))


def driver_chart(contrib):
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(7)[::-1]
    colours = [ORANGE if v > 0 else GREEN for v in top.values]
    fig = go.Figure(go.Bar(
        x=top.values, y=[FRIENDLY.get(i, i) for i in top.index], orientation="h",
        marker=dict(color=colours, line=dict(width=0)),
        hovertemplate="%{y}<br>Effect on risk (log-odds): %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=GREY, line_width=1)
    return dark_layout(
        fig, 300, margin=dict(l=10, r=10, t=5, b=35), bargap=0.35,
        xaxis=dict(title="← lowers risk     raises risk →", gridcolor="#1E1E23", zeroline=False),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=TEXT)),
    )


def history_chart(values):
    months = SHORT_MONTHS[::-1]
    bills = [values[c] for c in BILL_COLS][::-1]
    paid = [values[c] for c in PAY_AMT_COLS][::-1]
    fig = go.Figure()
    fig.add_bar(x=months, y=bills, name="Bill", marker_color="#34343B")
    fig.add_bar(x=months, y=paid, name="Paid", marker_color=ORANGE)
    fig.add_scatter(x=months, y=[values["LIMIT_BAL"]] * 6, name="Credit limit", mode="lines",
                    line=dict(color=TEXT, dash="dot", width=1.5))
    return dark_layout(
        fig, 290, barmode="group", bargap=0.35, margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=1.14, x=0, font=dict(color=TEXT)),
        yaxis=dict(gridcolor="#1E1E23"), xaxis=dict(tickfont=dict(color=TEXT)),
    )


def status_chips(values):
    chips = []
    for c, m in zip(PAY_STATUS_COLS[::-1], SHORT_MONTHS[::-1]):
        v = values[c]
        colour = GREEN if v <= -1 else (MUTED if v == 0 else (AMBER if v == 1 else RED))
        chips.append(f"<span class='chip'><span class='dot' style='background:{colour}'></span>"
                     f"{m} · {PAY_OPTIONS[v]}</span>")
    return "".join(chips)


def section(title, sub=None):
    st.markdown(f"<div class='section-label'>{title}</div>"
                + (f"<div class='section-sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


# ---------------------------------------------------------------- header
st.markdown(
    """
<div class="hero">
  <span class="pill"><span class="dot"></span>Credit risk early warning · CS4232 Track A</span>
  <div class="title">Catch defaults <span>before</span><br>they happen.</div>
  <p>EarlyFlag scores each borrower's risk of missing next month's repayment,
     so loan officers know who to call first.</p>
</div>
<div class="stats">
  <div class="stat"><div class="v">84%</div><div class="l">of defaulters caught on unseen test data</div></div>
  <div class="stat"><div class="v">0.631</div><div class="l">F2-score on the test set</div></div>
  <div class="stat"><div class="v">0.772</div><div class="l">ROC-AUC</div></div>
  <div class="stat"><div class="v">2.1×</div><div class="l">F2 vs the logistic regression baseline</div></div>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("<div class='section-label'>Load an example</div>", unsafe_allow_html=True)
    active = next((name for name, ex in EXAMPLES.items()
                   if all(st.session_state.get(k) == v for k, v in ex.items())), None)
    for name, values in EXAMPLES.items():
        is_active = name == active
        st.button(f"{'● ' if is_active else ''}{name} borrower", on_click=load_values, args=(values,),
                  width="stretch", type="primary" if is_active else "secondary", key=f"ex_{name}")
    st.markdown(
        f"<p class='small' style='margin-top:0.3rem'>Showing: <b style='color:{TEXT}'>"
        f"{(active + ' example') if active else 'Custom borrower (edited)'}</b></p>",
        unsafe_allow_html=True,
    )

    st.markdown("<br><div class='section-label'>Officer capacity</div>", unsafe_allow_html=True)
    st.slider(
        "Decision threshold", min_value=0.05, max_value=0.80, step=0.01, key="threshold",
        help="Borrowers whose probability of default is at or above this value are flagged.",
    )
    st.button("Reset to tuned threshold", on_click=lambda: st.session_state.update(threshold=TUNED_THRESHOLD),
              width="stretch")
    st.markdown(
        f"<p class='small'>The tuned threshold is <b style='color:{TEXT}'>{TUNED_THRESHOLD:.2f}</b>, which "
        "maximised F2 on validation data (recall 86%, precision 32%). Raising it flags fewer borrowers: "
        "fewer wasted calls, but more defaulters missed.</p>",
        unsafe_allow_html=True,
    )

threshold = st.session_state["threshold"]
tab_assess, tab_about = st.tabs(["Assess a borrower", "About the model"])

# ---------------------------------------------------------------- assess tab
with tab_assess:
    left, right = st.columns([1.05, 1], gap="medium")

    with left:
        with st.container(border=True):
            section("Borrower profile", "Who the borrower is and how much credit they have.")
            a, b = st.columns(2)
            a.number_input("Credit limit", min_value=0, step=10000, key="LIMIT_BAL")
            b.number_input("Age", min_value=18, max_value=100, step=1, key="AGE")
            a, b, c = st.columns(3)
            a.selectbox("Sex", list(SEX_OPTIONS), format_func=SEX_OPTIONS.get, key="SEX")
            b.selectbox("Education", list(EDU_OPTIONS), format_func=EDU_OPTIONS.get, key="EDUCATION")
            c.selectbox("Marital status", list(MAR_OPTIONS), format_func=MAR_OPTIONS.get, key="MARRIAGE")

        with st.container(border=True):
            section("Last six months", "Repayment status, statement and amount paid for each month.")
            h = st.columns([1.15, 2.0, 1.35, 1.35])
            for col, text in zip(h, ["Month", "Status", "Bill", "Paid"]):
                col.markdown(f"<span class='small'>{text}</span>", unsafe_allow_html=True)
            for month, pay_col, bill_col, amt_col in zip(MONTHS, PAY_STATUS_COLS, BILL_COLS, PAY_AMT_COLS):
                row = st.columns([1.15, 2.0, 1.35, 1.35])
                row[0].markdown(f"<div style='padding-top:0.45rem;color:{TEXT};white-space:nowrap'>{month}</div>",
                                unsafe_allow_html=True)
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
        with st.container(border=True):
            section("Prediction", "Updates live as you edit the borrower.")
            accent = ORANGE if flagged else GREEN
            kicker = "Flag for early contact" if flagged else "No action needed"
            title = "Predicted class: DEFAULT (1)" if flagged else "Predicted class: NO DEFAULT (0)"
            body = (f"Risk is at or above the {threshold:.0%} threshold. Call to review the repayment plan."
                    if flagged else f"Risk is below the {threshold:.0%} threshold.")
            st.markdown(
                f"<div class='verdict' style='border-color:{accent}55;box-shadow:0 0 40px {accent}22 inset'>"
                f"<div class='k' style='color:{accent}'>{kicker}</div><h3>{title}</h3><p>{body}</p></div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(gauge(p, threshold), width="stretch", config={"displayModeBar": False})
            st.markdown(
                f"<div style='text-align:center;margin-top:-0.6rem'>"
                f"<span class='chip'><span class='dot' style='background:{band_colour}'></span>{band}</span>"
                f"<span class='chip'><span class='dot' style='background:{TEXT}'></span>"
                f"Threshold {threshold:.2f}</span></div>",
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            section("Why this prediction?",
                    "How much each field moved this borrower's risk, from XGBoost's own contribution scores.")
            st.plotly_chart(driver_chart(contributions(borrower)), width="stretch",
                            config={"displayModeBar": False})

    with st.container(border=True):
        section("Payment history", "Oldest month on the left. Bills against payments, with the credit limit.")
        st.markdown(status_chips(values), unsafe_allow_html=True)
        st.plotly_chart(history_chart(values), width="stretch", config={"displayModeBar": False})

    st.markdown(
        "<div class='footer'>A flag is a reason to check in with the borrower, not a verdict. "
        "At the tuned threshold roughly two in three flagged borrowers will in fact pay.</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- about tab
with tab_about:
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            section("How EarlyFlag works")
            st.markdown(
                """
EarlyFlag predicts whether a credit card client will **default on next month's repayment**. It was trained on
the UCI *Default of Credit Card Clients* dataset (Yeh & Lien, 2009): 30,000 clients from Taiwan, 22% of whom defaulted.

**Pipeline:** undocumented category codes are cleaned, numeric fields are standardised, categorical fields are
one-hot encoded, and the result goes into a tuned **XGBoost** model (600 trees of depth 3, learning rate 0.03).
Every step was fitted on training data only.
"""
            )
    with c2:
        with st.container(border=True):
            section("Why the threshold is low")
            st.markdown(
                """
Missing a defaulter costs the lender the loan, while flagging a good borrower costs one phone call. The model
was therefore tuned for the **F2-score**, which weights recall twice as much as precision. The threshold that
maximised F2 on validation data was **0.12**. Use the slider in the sidebar to raise it if officers cannot
reach every flagged borrower.
"""
            )
    with st.container(border=True):
        section("Results on the held-out test set", "Used once, after every modelling decision was fixed.")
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
    with st.container(border=True):
        section("Limitations")
        st.markdown(
            """
- The data comes from Taiwan in 2005, not from the client's own borrowers. Retrain on local data before real use.
- At the tuned threshold about 59% of clients are flagged. Raise the threshold if officers cannot reach that many.
- Error rates differ by sex: female defaulters were missed more often (17% vs 11% on validation). This needs monitoring and mitigation before deployment.
"""
        )

# ---------------------------------------------------------------- author
st.markdown(
    f"""
<div class="author">
  <div class="author-info">
    <div class="author-name">Built by Cyril Dagher</div>
    <div class="author-meta">Index number 10012300026 · Academic City University</div>
    <div class="author-meta">CS4232 Machine Learning · End of First Semester Examination 2026/2027 ·
      Track A: Credit Risk · Lecturer: Dr. Peter Tettey Yamak</div>
  </div>
  <div class="author-links">
    <a href="https://github.com/cyrildagher/earlyflag-10012300026" target="_blank">GitHub repository ↗</a>
    <span class="author-meta">Data: UCI Default of Credit Card Clients (Yeh &amp; Lien, 2009)</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)