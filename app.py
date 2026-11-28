from pathlib import Path
import io
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "artifacts" / "medical_helper_models.joblib"

st.set_page_config(
    page_title="Medical Helper | Powered by SST",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Theme ----------
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#173b46; --muted:#71838b; --teal:#176b70; --line:#e3ebee; --surface:#ffffff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f4f7f9; }
[data-testid="stAppViewContainer"] .main .block-container {
  max-width: 1500px; padding-top: 2rem; padding-bottom: 3rem;
}
[data-testid="stSidebar"] { background:linear-gradient(180deg,#102b36 0%,#143b46 100%); border-right:1px solid #244954; }
[data-testid="stSidebar"] * { color:#eef6f7 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 { font-family:'Manrope',sans-serif; font-size:1.25rem; }
[data-testid="stSidebar"] .stRadio > label { color:#a9c2c8 !important; font-size:.76rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap:5px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding:9px 11px; border-radius:10px; transition:background .15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:#204653; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background:#245360; border:1px solid #3b7781;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p { font-weight:600; font-size:.91rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif; color:var(--ink); letter-spacing:-.02em; }
h2 { margin-top:1.35rem; }
.hero {
  background:linear-gradient(118deg,#123743 0%,#17616b 62%,#25818a 100%);
  color:white; padding:27px 30px; border-radius:18px; margin:0 0 20px 0;
  box-shadow:0 8px 24px rgba(16,55,67,.12);
}
.hero h1 { color:white; margin:5px 0 0 0; font-size:2rem; line-height:1.2; }
.hero p { color:#dcebed; margin:8px 0 0 0; font-size:.96rem; max-width:900px; }
.brand-small { letter-spacing:2px; font-size:10px; font-weight:800; color:#b9d9d9; }
.metric-card {
  background:var(--surface); border:1px solid var(--line); border-radius:15px;
  padding:18px 19px; min-height:118px; box-shadow:0 3px 14px rgba(16,42,53,.045);
}
.metric-label { color:var(--muted); font-size:11px; font-weight:800; text-transform:uppercase; letter-spacing:.8px; }
.metric-value { color:var(--ink); font-size:25px; line-height:1.25; font-weight:800; margin-top:9px; font-family:'Manrope'; overflow-wrap:anywhere; }
.metric-note { color:#819199; font-size:11px; margin-top:5px; line-height:1.4; }
.section-card { background:white; border:1px solid var(--line); border-radius:15px; padding:20px; box-shadow:0 3px 14px rgba(16,42,53,.035); }
.small-note { color:var(--muted); font-size:12px; }
div.stButton > button, div.stDownloadButton > button, button[kind="primary"] {
  border-radius:10px; font-weight:700; min-height:2.65rem;
}
div[data-testid="stFileUploader"] { background:white; border:1px dashed #9fb7bd; border-radius:12px; padding:12px; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:12px; }
.js-plotly-plot .plotly .modebar { opacity:.45; }
hr { border-color:#e2eaed; }
@media (max-width: 900px) {
  [data-testid="stAppViewContainer"] .main .block-container { padding-left:1rem; padding-right:1rem; }
  .hero { padding:22px; }
  .hero h1 { font-size:1.65rem; }
}
</style>
""", unsafe_allow_html=True)

FEATURES = [
    "mean radius","mean texture","mean perimeter","mean area","mean smoothness",
    "mean compactness","mean concavity","mean concave points","mean symmetry","mean fractal dimension",
    "radius error","texture error","perimeter error","area error","smoothness error",
    "compactness error","concavity error","concave points error","symmetry error","fractal dimension error",
    "worst radius","worst texture","worst perimeter","worst area","worst smoothness",
    "worst compactness","worst concavity","worst concave points","worst symmetry","worst fractal dimension"
]
GROUPS = {
    "Mean measurements": FEATURES[:10],
    "Standard error measurements": FEATURES[10:20],
    "Worst measurements": FEATURES[20:30],
}
LABELS = {
    "mean radius":"Mean radius","mean texture":"Mean texture","mean perimeter":"Mean perimeter","mean area":"Mean area",
    "mean smoothness":"Mean smoothness","mean compactness":"Mean compactness","mean concavity":"Mean concavity",
    "mean concave points":"Mean concave points","mean symmetry":"Mean symmetry","mean fractal dimension":"Mean fractal dimension",
    "radius error":"Radius standard error","texture error":"Texture standard error","perimeter error":"Perimeter standard error",
    "area error":"Area standard error","smoothness error":"Smoothness standard error","compactness error":"Compactness standard error",
    "concavity error":"Concavity standard error","concave points error":"Concave points standard error",
    "symmetry error":"Symmetry standard error","fractal dimension error":"Fractal dimension standard error",
    "worst radius":"Worst radius","worst texture":"Worst texture","worst perimeter":"Worst perimeter","worst area":"Worst area",
    "worst smoothness":"Worst smoothness","worst compactness":"Worst compactness","worst concavity":"Worst concavity",
    "worst concave points":"Worst concave points","worst symmetry":"Worst symmetry","worst fractal dimension":"Worst fractal dimension"
}

@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        return None
    return joblib.load(BUNDLE_PATH)

bundle = load_bundle()

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="brand-small">MEDICAL HELPER · POWERED BY SST</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def require_bundle():
    if bundle is None:
        st.error("Trained models were not found. First run:  `python train_model.py`")
        st.stop()

def predict_row(model, values):
    x = pd.DataFrame([values], columns=FEATURES)
    prediction = int(model.predict(x)[0])
    probabilities = model.predict_proba(x)[0]
    # Class order is [0=Benign, 1=Malignant].
    classes = list(model.classes_)
    benign_prob = float(probabilities[classes.index(0)])
    malignant_prob = float(probabilities[classes.index(1)])
    return prediction, benign_prob, malignant_prob

def show_prediction_card(title, prediction, benign, malignant):
    label = "Malignant" if prediction == 1 else "Benign"
    color = "#b42332" if prediction == 1 else "#187653"
    st.markdown(f"""
    <div class="section-card">
      <div style="font-size:12px;color:#71818a;font-weight:700;text-transform:uppercase">{title}</div>
      <div style="font-size:27px;font-weight:800;color:{color};margin:8px 0">{label}</div>
      <div style="display:flex;justify-content:space-between;font-size:13px"><span>Benign probability</span><b>{benign:.1%}</b></div>
      <div style="background:#e9eff1;border-radius:20px;height:9px;margin:6px 0 12px"><div style="background:#23916d;width:{benign*100:.1f}%;height:9px;border-radius:20px"></div></div>
      <div style="display:flex;justify-content:space-between;font-size:13px"><span>Malignant probability</span><b>{malignant:.1%}</b></div>
      <div style="background:#e9eff1;border-radius:20px;height:9px;margin:6px 0"><div style="background:#c94e5a;width:{malignant*100:.1f}%;height:9px;border-radius:20px"></div></div>
    </div>""", unsafe_allow_html=True)

def load_history():
    if "history" not in st.session_state:
        st.session_state.history = []

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🩺 Medical Helper")
    st.markdown("**Powered by SST**")
    st.caption("Breast health · Analysis workspace")
    st.divider()
    pages = [
        "🏠  Home",
        "🧾  Single Assessment",
        "📊  Model Comparison",
        "📈  ROC & Confusion Matrix",
        "🔁  Cross-Validation",
        "🧬  Feature Analysis",
        "📂  Batch Assessment",
        "🕘  Assessment History",
        "📉  Regression Study",
        "ℹ️  About & Guidance",
    ]
    page = st.radio("Navigation", pages, label_visibility="collapsed")
    st.divider()
    st.caption("Academic decision-support demonstration")
    st.caption("Not a medical diagnostic device.")

if bundle is None:
    st.warning("Model files are not available yet. Open the project folder in Command Prompt and run `python train_model.py`, then restart the app.")
    st.stop()

results = pd.DataFrame(bundle["results"])
best_name = bundle["best_model_name"]
models = bundle["models"]
load_history()

# ---------- Home ----------
if page.startswith("🏠"):
    hero("Medical Helper", "A structured workspace for exploring breast-mass measurements and machine-learning model outputs.")
    st.info("Academic demonstration only. Model predictions are not medical diagnoses. Please consult a qualified healthcare professional for clinical interpretation.")
    best_row = results.loc[results.model == best_name].iloc[0]
    c = st.columns(4)
    with c[0]: metric("Best model", best_name, "Selected by mean 5-fold CV ROC-AUC")
    with c[1]: metric("Test accuracy", f"{best_row.accuracy:.1%}", "Held-out test samples")
    with c[2]: metric("Malignant recall", f"{best_row.recall:.1%}", "Held-out test samples")
    with c[3]: metric("Test ROC-AUC", f"{best_row.roc_auc:.3f}", "Held-out test samples")
    st.subheader("Model overview")
    chart_df = results.melt(id_vars="model", value_vars=["accuracy","precision","recall","f1","roc_auc"], var_name="metric", value_name="score")
    metric_names = {"accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1 Score","roc_auc":"ROC-AUC"}
    chart_df["metric"] = chart_df["metric"].map(metric_names)
    fig = px.bar(chart_df, x="model", y="score", color="metric", barmode="group",
                 range_y=[0,1.05], title="Held-out model performance",
                 category_orders={"metric":["Accuracy","Precision","Recall","F1 Score","ROC-AUC"]})
    fig.update_layout(
        height=390, margin=dict(l=18,r=18,t=58,b=70),
        plot_bgcolor="white", paper_bgcolor="white", legend_title_text="",
        font=dict(family="DM Sans", color="#526872"),
        xaxis_title="", yaxis_title="Score",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_xaxes(tickangle=-12, showgrid=False)
    fig.update_yaxes(gridcolor="#e7eef1", zeroline=False)
    st.plotly_chart(fig, use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.markdown('<div class="section-card"><h3>Dataset details</h3><p><b>Samples</b> · 569<br><b>Measurement variables</b> · 30<br><b>Classification methods</b> · 5<br><b>Classes</b> · Benign / Malignant</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="section-card"><h3>Getting started</h3><p>Use <b>Single Assessment</b> to enter one set of 30 measurements, or <b>Batch Assessment</b> to upload a CSV file containing multiple samples.</p></div>', unsafe_allow_html=True)

# ---------- Single assessment ----------
elif page.startswith("🧾"):
    hero("Single Assessment", "Enter all 30 diagnostic measurements to compare the selected model and the ensemble output.")
    st.warning("Use measurement values from an appropriate laboratory report or a supplied dataset row. Do not use guessed values for health decisions.")
    col1, col2 = st.columns([1,2])
    with col1:
        selected = st.selectbox("Prediction model", ["Best CV model", "Soft Voting Ensemble"] + list(models.keys()))
        actual_model = best_name if selected == "Best CV model" else ("Soft Voting Ensemble" if selected == "Soft Voting Ensemble" else selected)
        st.caption(f"Best model selected by cross-validation: **{best_name}**")
    # Dataset means are convenient demo defaults, not patient measurements.
    dataset = load_breast_cancer()
    defaults = dict(zip(FEATURES, dataset.data.mean(axis=0)))
    input_values = {}
    with st.form("single_prediction_form"):
        for group, features in GROUPS.items():
            st.markdown(f"#### {group}")
            cols = st.columns(2)
            for i, feat in enumerate(features):
                with cols[i % 2]:
                    input_values[feat] = st.number_input(
                        LABELS[feat], min_value=0.0, value=float(defaults[feat]),
                        step=0.01, format="%.5f", key=f"single_{feat}"
                    )
        submitted = st.form_submit_button("▶  Run Assessment", type="primary", use_container_width=True)
    if submitted:
        model = models[actual_model]
        pred, benign, malignant = predict_row(model, [input_values[f] for f in FEATURES])
        st.subheader("Assessment result")
        show_prediction_card(actual_model, pred, benign, malignant)
        # Show independent ensemble result alongside selected model if selected isn't already ensemble.
        if actual_model != "Soft Voting Ensemble":
            ep, eb, em = predict_row(models["Soft Voting Ensemble"], [input_values[f] for f in FEATURES])
            st.markdown("#### Ensemble cross-check")
            show_prediction_card("Soft Voting Ensemble", ep, eb, em)
        st.caption("Probabilities represent model outputs, not the clinical probability that a person has cancer.")
        st.session_state.history.insert(0, {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type": "Single",
            "model": actual_model,
            "prediction": "Malignant" if pred else "Benign",
            "malignant_probability": malignant
        })

# ---------- Model comparison ----------
elif page.startswith("📊"):
    hero("Model Comparison", "Compare five classification approaches on the same held-out test set.")
    display = results[["model","accuracy","precision","recall","f1","roc_auc","cv_auc_mean","cv_auc_std"]].copy()
    display.columns = ["Model","Accuracy","Precision","Recall","F1","Test ROC-AUC","Mean CV AUC","CV AUC Std"]
    st.dataframe(display.style.format({c:"{:.3f}" for c in display.columns[1:]}), use_container_width=True, hide_index=True)
    st.markdown(f"**Best model:** {best_name} — selected using the highest mean 5-fold cross-validation ROC-AUC.")
    fig = px.bar(results, x="model", y="cv_auc_mean", error_y="cv_auc_std", color="model", title="Mean 5-fold CV ROC-AUC")
    fig.update_layout(showlegend=False, yaxis_range=[0,1.05], plot_bgcolor="white",
                      height=380, margin=dict(l=15,r=15,t=55,b=65),
                      font=dict(family="DM Sans", color="#526872"))
    st.plotly_chart(fig, use_container_width=True)

# ---------- ROC and confusion matrix ----------
elif page.startswith("📈"):
    hero("ROC & Confusion Matrix", "Review class discrimination and held-out classification errors.")
    selected = st.selectbox("Choose model", results.model.tolist(), key="roc_model")
    row = next(r for r in bundle["results"] if r["model"] == selected)
    roc = row["roc_curve"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f'{selected} (AUC {row["roc_auc"]:.3f})'))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance", line=dict(dash="dash", color="gray")))
    fig.update_layout(title="Receiver Operating Characteristic", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", xaxis_range=[0,1], yaxis_range=[0,1.02], plot_bgcolor="white", height=390, margin=dict(l=18,r=18,t=55,b=45), font=dict(family="DM Sans", color="#526872"))
    st.plotly_chart(fig, use_container_width=True)
    cm = np.array(row["confusion_matrix"])
    fig2 = px.imshow(cm, text_auto=True, x=["Predicted Benign","Predicted Malignant"], y=["Actual Benign","Actual Malignant"], color_continuous_scale="Blues", title="Confusion matrix")
    fig2.update_layout(height=390, margin=dict(l=18,r=18,t=55,b=45), font=dict(family="DM Sans", color="#526872"))
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Positive class is Malignant. Confusion matrix rows are actual classes and columns are predicted classes.")

# ---------- CV ----------
elif page.startswith("🔁"):
    hero("Cross-Validation", "Five-fold stratified validation on the training partition.")
    st.write("The training partition is split into five folds. Each fold is used once for validation while the other four folds train the model. The held-out test partition is kept separate.")
    cvdf = results[["model","cv_auc_mean","cv_auc_std"]].sort_values("cv_auc_mean", ascending=False)
    fig = px.bar(cvdf, x="model", y="cv_auc_mean", error_y="cv_auc_std", title="5-fold ROC-AUC (mean ± standard deviation)")
    fig.update_layout(yaxis_range=[0,1.05], plot_bgcolor="white", height=380,
                      margin=dict(l=15,r=15,t=55,b=65),
                      font=dict(family="DM Sans", color="#526872"))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(cvdf.rename(columns={"model":"Model","cv_auc_mean":"Mean CV ROC-AUC","cv_auc_std":"Standard deviation"}).style.format({"Mean CV ROC-AUC":"{:.4f}","Standard deviation":"{:.4f}"}), use_container_width=True, hide_index=True)

# ---------- Feature analysis ----------
elif page.startswith("🧬"):
    hero("Feature Analysis", "Explore which measurements influence the fitted models.")
    rf = models["Random Forest"].named_steps["model"]
    imp = pd.DataFrame({"Feature": FEATURES, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False).head(15)
    fig = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h", title="Random Forest · Top 15 feature importances")
    fig.update_layout(plot_bgcolor="white", height=430, margin=dict(l=15,r=15,t=55,b=35),
                      font=dict(family="DM Sans", color="#526872"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Feature importance indicates how the fitted Random Forest used variables in this dataset. It does not establish causation or clinical importance.")

# ---------- Batch ----------
elif page.startswith("📂"):
    hero("Batch Assessment", "Upload a CSV with one sample per row and all 30 measurement columns.")
    st.write("Required columns use the exact scikit-learn Wisconsin dataset feature names, for example `mean radius`, `mean texture`, and `worst area`.")
    sample = pd.DataFrame([load_breast_cancer().data[0]], columns=FEATURES)
    st.download_button("⬇ Download CSV template", sample.to_csv(index=False).encode("utf-8"), "medical_helper_template.csv", "text/csv")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    model_choice = st.selectbox("Prediction model", ["Best CV model","Soft Voting Ensemble"] + list(models.keys()), key="batch_model")
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            missing = [f for f in FEATURES if f not in df.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            elif len(df) == 0:
                st.error("The uploaded CSV contains no data rows.")
            else:
                X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
                invalid = X.isna().sum()
                if invalid.sum() > 0:
                    st.error("Some required cells are blank or non-numeric. Please correct the CSV. Affected columns: " + ", ".join(invalid[invalid>0].index.tolist()))
                elif not np.isfinite(X.to_numpy()).all():
                    st.error("The CSV contains infinite or non-finite values.")
                elif len(df) > 10000:
                    st.error("Please upload no more than 10,000 rows at a time.")
                else:
                    actual_model = best_name if model_choice == "Best CV model" else ("Soft Voting Ensemble" if model_choice == "Soft Voting Ensemble" else model_choice)
                    model = models[actual_model]
                    preds = model.predict(X)
                    probs = model.predict_proba(X)
                    classes = list(model.classes_)
                    benign = probs[:, classes.index(0)]
                    malignant = probs[:, classes.index(1)]
                    out = df.copy()
                    out["Predicted Diagnosis"] = np.where(preds == 1, "Malignant", "Benign")
                    out["Benign Probability"] = benign
                    out["Malignant Probability"] = malignant
                    st.success(f"Successfully processed {len(out):,} samples.")
                    benign_count = int((preds == 0).sum())
                    malignant_count = int((preds == 1).sum())
                    c = st.columns(3)
                    with c[0]: metric("Total samples", f"{len(out):,}")
                    with c[1]: metric("Benign predictions", f"{benign_count:,}")
                    with c[2]: metric("Malignant predictions", f"{malignant_count:,}")
                    st.dataframe(out, use_container_width=True, hide_index=True)
                    st.download_button("⬇ Download prediction results", out.to_csv(index=False).encode("utf-8"), "medical_helper_predictions.csv", "text/csv")
                    st.session_state.history.insert(0, {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "type": f"Batch ({len(out)} rows)",
                        "model": actual_model,
                        "prediction": f"{benign_count} Benign / {malignant_count} Malignant",
                        "malignant_probability": float(np.mean(malignant))
                    })
        except Exception as e:
            st.error(f"Could not read the CSV: {e}")

# ---------- History ----------
elif page.startswith("🕘"):
    hero("Assessment History", "Review assessments performed during this browser session.")
    history = st.session_state.history
    if not history:
        st.info("No assessments have been recorded in this session yet.")
    else:
        hdf = pd.DataFrame(history)
        st.dataframe(hdf, use_container_width=True, hide_index=True)
        st.download_button("⬇ Export history", hdf.to_csv(index=False).encode("utf-8"), "assessment_history.csv", "text/csv")
        if st.button("Clear session history"):
            st.session_state.history = []
            st.rerun()

# ---------- Regression study ----------
elif page.startswith("📉"):
    hero("Regression Study", "An additional educational regression experiment using continuous measurements.")
    st.info("Regression predicts a continuous measurement; it is not used to decide Benign vs Malignant. The classification models above perform the diagnostic-label demonstration.")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    target = "mean area"
    features = [c for c in X.columns if c != target]
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    Xtr, Xte, ytr, yte = train_test_split(X[features], X[target], test_size=.2, random_state=42)
    linear = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
    poly = make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), LinearRegression()).fit(Xtr, ytr)
    chosen = st.selectbox("Regression method", ["Linear Regression","Polynomial Regression (degree 2)"])
    model = linear if chosen.startswith("Linear") else poly
    pred = model.predict(Xte)
    a,b,c = st.columns(3)
    with a: metric("MAE", f"{mean_absolute_error(yte,pred):.2f}", "Mean absolute error")
    with b: metric("RMSE", f"{mean_squared_error(yte,pred)**.5:.2f}", "Root mean squared error")
    with c: metric("R²", f"{r2_score(yte,pred):.3f}", "Explained variance score")
    plot = pd.DataFrame({"Actual mean area":yte.values,"Predicted mean area":pred})
    fig = px.scatter(plot, x="Actual mean area", y="Predicted mean area", title=f"{chosen}: actual vs predicted")
    fig.add_trace(go.Scatter(x=[plot.min().min(),plot.max().max()], y=[plot.min().min(),plot.max().max()], mode="lines", name="Ideal"))
    st.plotly_chart(fig, use_container_width=True)

# ---------- About ----------
elif page.startswith("ℹ️"):
    hero("About & Guidance", "Project methodology, dataset notes, and responsible-use information.")
    st.subheader("Project overview")
    st.write("Medical Helper is an academic machine-learning demonstration built with Python, scikit-learn, and Streamlit. It uses the Wisconsin Diagnostic Breast Cancer dataset to classify digitized breast-mass measurements as Benign or Malignant.")
    st.subheader("Methodology")
    st.markdown("""
    - Dataset: Wisconsin Diagnostic Breast Cancer (569 samples, 30 numeric features).
    - Split: stratified 80% training and 20% held-out testing.
    - Models: Logistic Regression, KNN, Decision Tree, Random Forest, and Soft Voting Ensemble.
    - Validation: 5-fold Stratified Cross-Validation on the training partition.
    - Best model: highest mean cross-validation ROC-AUC.
    - Positive class: Malignant.
    """)
    st.subheader("Responsible use")
    st.error("This application is not a medical device and must not be used to diagnose, screen, rule out, or guide treatment for breast cancer. Predictions and probabilities are model outputs from a public educational dataset. Consult a qualified healthcare professional for any medical concern.")
    st.caption("Powered by SST · Academic project")

st.markdown("---")
st.caption("Medical Helper · Powered by SST | Academic decision-support demonstration | Not for clinical diagnosis")
