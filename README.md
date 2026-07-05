# Diabetes & Breast Cancer Risk Predictor

A Flask web app that predicts diabetes and breast-cancer risk from patient clinical features, served through a lightweight chatbot-style UI.

## What it does

- Two trained scikit-learn models served behind a single `/predict` API:
  - **Breast cancer** — Logistic Regression, trained on the Wisconsin breast cancer dataset (`breast_cancer_bd.csv`). ~96% accuracy on the held-out test set.
  - **Diabetes** — Linear Discriminant Analysis (LDA) with feature standardisation and k-fold cross-validation, evaluated on sensitivity/specificity rather than raw accuracy (`Diabetes Classification.csv`).
- A rule-based fallback (feature-range midpoint scoring) kicks in if a model file fails to load, so the API degrades gracefully instead of erroring out.
- Simple chatbot-style front end (`static/index.html`) collects patient features conversationally and calls the API.

## Tech stack

Python · Flask · scikit-learn · pandas / numpy · joblib/pickle for model persistence · vanilla JS/HTML front end.

## Project structure

```
app.py                                    # Flask app + /predict route
models.py                                 # Model loading + prediction/fallback logic
validation.py                             # Input feature validation
lr_model.pkl, lda_model.pkl               # Trained, pickled models
model_Diabetes.ipynb                      # Diabetes model training (LDA, k-fold CV)
logistic-regression-for-cancer-diagnosis.ipynb   # Cancer model training (Logistic Regression + SVM comparison)
static/index.html                         # Chatbot-style front end
```

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:5000`.

## API

`POST /predict`

```json
{
  "disease": "cancer",           // or "diabetes"
  "features": { "Clump Thickness": 5, "...": "..." }
}
```

Returns `{ "result": "...", "message": "..." }`.

## Notes

This was built as a personal exploration of applying classical ML (logistic regression, LDA, SVM) to real clinical datasets and wrapping it in a usable API — not a medical device, and not validated for clinical use.
