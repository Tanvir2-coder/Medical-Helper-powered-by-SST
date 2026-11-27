# Medical Helper — Powered by SST

A Streamlit academic machine-learning project for exploring the Wisconsin Diagnostic Breast Cancer dataset.

## Features
- Five classifiers: Logistic Regression, KNN, Decision Tree, Random Forest, Soft Voting Ensemble
- Automatic best-model selection using mean 5-fold stratified CV ROC-AUC
- Single-sample assessment with 30 measurements
- CSV batch prediction, class counts, probabilities, and downloadable output
- Model comparison, ROC curve, confusion matrix, cross-validation, feature importance
- Separate Linear / Polynomial Regression study
- Session-based assessment history

## Requirements
- Python 3.10–3.12 recommended (Python 3.13/3.14 may not yet be compatible with every dependency version on all systems)
- Windows, macOS, or Linux

## Windows installation
Open Command Prompt in this folder and run:

```bat
py -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

If `py` is unavailable, use `python` instead. If pip is not recognized, use `python -m pip` rather than `pip`.

Open the local URL shown in the terminal (usually http://localhost:8501).

## How to use
1. This ZIP includes the trained model bundle and evaluation artifacts. You can start the app directly.
2. To retrain the five classifiers, run `python train_model.py` first.
3. Start Streamlit using `python -m streamlit run app.py`.
3. Use **Single Assessment** for one sample. Enter all 30 measurements.
4. Use **Batch Assessment** for a CSV with one sample per row and all 30 feature columns.
5. Download the prediction results CSV.

A template CSV is available inside the Batch Assessment page.

## CSV format
Column names must exactly match the Wisconsin dataset feature names. The app validates missing, non-numeric, and non-finite values. An optional diagnosis column is not used as an input feature.

## Methodology
- Stratified 80/20 train/test split (random_state=42)
- 5-fold Stratified CV on training data
- Best model selected by mean CV ROC-AUC
- Positive class is Malignant (label 1); Benign is label 0
- Logistic Regression and KNN use feature scaling inside pipelines
- Soft Voting uses Logistic Regression, KNN, and Random Forest

## Important medical disclaimer
This is an educational demonstration, not a medical diagnostic device. Predictions and probabilities are model outputs and must not be used for clinical decisions. Consult a qualified healthcare professional for medical concerns.
