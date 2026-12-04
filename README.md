# EarlyFlag

A Streamlit web app that predicts whether a credit card client will default on next month's repayment, so loan officers can step in early.

Built for the CS4232 Machine Learning end-of-semester project (Track A: Credit Risk), Academic City University.

## How it works
- **Data:** UCI Default of Credit Card Clients dataset (Yeh & Lien, 2009), 30,000 clients from Taiwan.
- **Model:** XGBoost inside a scikit-learn pipeline (category cleaning, standard scaling, one-hot encoding), tuned with stratified 5-fold cross-validation.
- **Metric:** F2-score on the default class, which weights catching defaulters more heavily than avoiding false alarms.
- **Decision threshold:** 0.12, chosen on validation data to maximise F2.
- **Test set results:** F2 0.631, recall 84%, precision 31%, ROC-AUC 0.772.

## Files
| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `final_model.joblib` | Saved pipeline and decision threshold |
| `requirements.txt` | Pinned library versions (scikit-learn 1.6.1, xgboost 3.4.1) |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
