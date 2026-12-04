"""
EarlyFlag: credit default risk app (CS4232 Machine Learning, Track A).

Loads the tuned XGBoost pipeline saved from the notebook and predicts whether
a borrower will default on next month's repayment.
"""

import __main__

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="EarlyFlag", page_icon=":bar_chart:", layout="wide")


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
    return bundle["model"], bundle["threshold"], bundle["features"]


model, THRESHOLD, FEATURES = load_model()

# ---------------------------------------------------------------- labels
SEX_OPTIONS = {1: "Male", 2: "Female"}
EDU_OPTIONS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Others"}
MAR_OPTIONS = {1: "Married", 2: "Single", 3: "Others"}
PAY_OPTIONS = {
    -2: "No balance to pay",
    -1: "Paid in full",
    0: "Paid the minimum",
    1: "1 month late",
    2: "2 months late",
    3: "3 months late",
    4: "4 months late",
    5: "5 months late",
    6: "6 months late",
    7: "7 months late",
    8: "8 or more months late",
}
MONTHS = ["Last month", "2 months ago", "3 months ago", "4 months ago", "5 months ago", "6 months ago"]
PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# ---------------------------------------------------------------- example borrowers
EXAMPLES = {
    "Low-risk example": {
        "LIMIT_BAL": 300000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 38,
        **{c: -1 for c in PAY_STATUS_COLS},
        **{c: v for c, v in zip(BILL_COLS, [12000, 11500, 13000, 9000, 10000, 8500])},
        **{c: v for c, v in zip(PAY_AMT_COLS, [11500, 13000, 9000, 10000, 8500, 9000])},
    },
    "High-risk example": {
        "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 27,
        **{c: v for c, v in zip(PAY_STATUS_COLS, [2, 2, 2, 2, 0, 0])},
        **{c: v for c, v in zip(BILL_COLS, [49000, 48000, 46500, 45000, 44000, 43000])},
        **{c: v for c, v in zip(PAY_AMT_COLS, [0, 0, 1000, 0, 1500, 1600])},
    },
}
DEFAULTS = {
    "LIMIT_BAL": 140000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 34,
    **{c: 0 for c in PAY_STATUS_COLS},
    **{c: 20000 for c in BILL_COLS},
    **{c: 2000 for c in PAY_AMT_COLS},
}


def load_values(values):
    for key, value in values.items():
        st.session_state[key] = value


for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

# ---------------------------------------------------------------- page
st.title("EarlyFlag")
st.markdown("##### Spot borrowers at risk of default before they miss a payment")
st.caption(
    "Predicts whether a borrower will miss next month's repayment, so loan officers can "
    "step in early. Model: tuned XGBoost trained on the UCI Default of Credit Card Clients dataset."
)

with st.sidebar:
    st.header("About the model")
    st.markdown(
        f"""
- **Model:** XGBoost (600 shallow trees), inside a scikit-learn pipeline with cleaning, scaling and one-hot encoding
- **Decision threshold:** {THRESHOLD:.2f}, chosen to maximise F2 on validation data
- **Test set:** F2 0.631, recall 84%, precision 31%, ROC-AUC 0.772

The threshold is low on purpose. Missing a defaulter costs far more than an extra phone call,
so the model flags anyone whose risk is above {THRESHOLD:.0%}.
"""
    )
    st.header("Try an example")
    for name, values in EXAMPLES.items():
        st.button(name, on_click=load_values, args=(values,), use_container_width=True)
    st.button("Reset form", on_click=load_values, args=(DEFAULTS,), use_container_width=True)

with st.form("borrower"):
    st.subheader("Borrower profile")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.number_input("Credit limit", min_value=0, step=10000, key="LIMIT_BAL")
    c2.number_input("Age", min_value=18, max_value=100, step=1, key="AGE")
    c3.selectbox("Sex", list(SEX_OPTIONS), format_func=SEX_OPTIONS.get, key="SEX")
    c4.selectbox("Education", list(EDU_OPTIONS), format_func=EDU_OPTIONS.get, key="EDUCATION")
    c5.selectbox("Marital status", list(MAR_OPTIONS), format_func=MAR_OPTIONS.get, key="MARRIAGE")

    st.subheader("Last six months")
    header = st.columns([1.2, 2, 1.5, 1.5])
    header[0].markdown("**Month**")
    header[1].markdown("**Repayment status**")
    header[2].markdown("**Bill amount**")
    header[3].markdown("**Amount paid**")
    for month, pay_col, bill_col, amt_col in zip(MONTHS, PAY_STATUS_COLS, BILL_COLS, PAY_AMT_COLS):
        row = st.columns([1.2, 2, 1.5, 1.5])
        row[0].markdown(f"<div style='padding-top:0.5rem'>{month}</div>", unsafe_allow_html=True)
        row[1].selectbox(month, list(PAY_OPTIONS), format_func=PAY_OPTIONS.get, key=pay_col,
                         label_visibility="collapsed")
        row[2].number_input(f"Bill {month}", step=1000, key=bill_col, label_visibility="collapsed")
        row[3].number_input(f"Paid {month}", min_value=0, step=1000, key=amt_col,
                            label_visibility="collapsed")

    submitted = st.form_submit_button("Predict default risk", type="primary", use_container_width=True)

if submitted:
    borrower = pd.DataFrame([{col: st.session_state[col] for col in FEATURES}])[FEATURES]
    probability = float(model.predict_proba(borrower)[0, 1])
    will_default = probability >= THRESHOLD

    st.divider()
    st.subheader("Prediction")
    left, right = st.columns([1, 2])
    left.metric("Probability of default next month", f"{probability:.1%}")
    left.progress(min(probability, 1.0))
    if will_default:
        right.error(
            f"**Predicted class: DEFAULT (1).** The risk is above the {THRESHOLD:.0%} threshold. "
            "Recommend an early call to review the repayment plan."
        )
    else:
        right.success(
            f"**Predicted class: NO DEFAULT (0).** The risk is below the {THRESHOLD:.0%} threshold. "
            "No action needed."
        )
    right.caption(
        "The threshold favours catching defaulters, so roughly two in three flagged borrowers "
        "will in fact pay. Treat a flag as a reason to check in, not as a verdict on the borrower."
    )
