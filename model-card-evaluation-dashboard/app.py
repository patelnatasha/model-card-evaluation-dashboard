from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data import load_data
from evaluation import evaluate_models

st.set_page_config(page_title="Model Card Evaluation Dashboard", page_icon="📊", layout="wide")
st.title("📊 Model Card Evaluation Dashboard")
st.caption("Real-world imbalanced classification · UCI Bank Marketing dataset")
st.markdown("""
This dashboard compares two classifiers predicting whether a bank customer subscribes to a term deposit.
The positive class (`yes`) is the minority class, so accuracy alone can hide missed subscribers.
Both models use class weighting to make minority-class errors matter during training.
""")

@st.cache_data(show_spinner="Downloading and preparing the UCI dataset…")
def get_dataset():
    return load_data()

@st.cache_resource(show_spinner="Training and evaluating classifiers…")
def get_models():
    X_train, X_test, y_train, y_test, prep, frame, target = get_dataset()
    results, table = evaluate_models(X_train, X_test, y_train, y_test, prep)
    return results, table, y_test, frame, target, len(X_train), len(X_test)

try:
    results, metrics, y_test, frame, target, train_n, test_n = get_models()
except Exception as exc:
    st.error(f"Could not load/train the project. Check your internet connection and try again. Details: {exc}")
    st.stop()

positive_rate = target.mean()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total records", f"{len(frame):,}")
c2.metric("Training records", f"{train_n:,}")
c3.metric("Test records", f"{test_n:,}")
c4.metric("Positive class", f"{positive_rate:.1%}")
st.info("Dataset choice: UCI Bank Marketing contains real direct-marketing campaign records. Only about one in nine outcomes is a subscription, making it a useful imbalanced binary-classification example. The split is stratified to preserve the class ratio.")

st.subheader("Model metrics comparison")
st.dataframe(metrics.style.format("{:.3f}"), use_container_width=True)

model_names = list(results)
left, right = st.columns(2)
for col, name in zip((left, right), model_names):
    with col:
        st.markdown(f"**{name} — confusion matrix**")
        fig, ax = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(results[name]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Predicted no", "Predicted yes"],
                    yticklabels=["Actual no", "Actual yes"], ax=ax)
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Actual")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

st.subheader("ROC curve comparison")
fig, ax = plt.subplots(figsize=(8, 5))
for name in model_names:
    fpr, tpr, _ = results[name]["roc"]
    ax.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['metrics']['ROC-AUC']:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random baseline")
ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Receiver Operating Characteristic")
ax.legend(loc="lower right")
ax.grid(alpha=.2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.subheader("Model cards & decision guidance")
selected = st.selectbox("Inspect model card", model_names)
item = results[selected]
cm = item["confusion_matrix"]
tn, fp, fn, tp = cm.ravel()
st.markdown(f"**Model:** {selected}  \n**Positive label:** subscription = yes  \n**Training strategy:** class-weighted classifier  \n**Evaluation split:** stratified 75/25 holdout  \n**Threshold:** default classifier threshold (0.50 for these estimators)")
st.write(f"On the holdout set this model produced **{tp:,} true positives**, **{fn:,} false negatives**, **{fp:,} false positives**, and **{tn:,} true negatives**.")

recall_winner = metrics["Recall"].idxmax()
f1_winner = metrics["F1-score"].idxmax()
auc_winner = metrics["ROC-AUC"].idxmax()
st.markdown(f"**Dashboard interpretation:** {recall_winner} has the higher recall; {f1_winner} has the higher F1-score; {auc_winner} has the higher ROC-AUC. For a campaign where missing likely subscribers is costly, prefer the model with higher recall, provided the extra false positives are operationally acceptable. If outreach cost matters more, compare precision and the confusion matrices before choosing. There is no universally best model—the business cost of false positives versus false negatives determines the choice.")

st.subheader("Metric definitions")
st.markdown("- **Precision:** Of customers predicted to subscribe, the fraction who did.  \n- **Recall:** Of actual subscribers, the fraction identified.  \n- **F1-score:** Harmonic mean of precision and recall.  \n- **ROC-AUC:** How well scores rank positive cases above negative cases across thresholds.  \n- **Confusion matrix:** Counts true/false positives and negatives.")

st.download_button("Download metrics as CSV", data=metrics.to_csv().encode("utf-8"),
                   file_name="model_metrics.csv", mime="text/csv")
st.caption("Data source: UCI Machine Learning Repository — Bank Marketing. Use this dashboard for educational model comparison, not as a production targeting system.")
