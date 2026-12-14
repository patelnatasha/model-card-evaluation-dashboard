"""Train classifiers and create reproducible model evaluation artifacts."""
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             accuracy_score, confusion_matrix, roc_curve)


def evaluate_models(X_train, X_test, y_train, y_test, preprocessor):
    candidates = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1500, solver="liblinear", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=42
        ),
    }
    results, predictions = {}, {}
    for name, estimator in candidates.items():
        model = Pipeline([("preprocess", clone(preprocessor)), ("classifier", estimator)])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "model": model,
            "metrics": {
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1-score": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, probabilities),
                "Accuracy": accuracy_score(y_test, pred),
            },
            "confusion_matrix": confusion_matrix(y_test, pred),
            "roc": roc_curve(y_test, probabilities),
            "predictions": pred,
            "probabilities": probabilities,
        }
        predictions[name] = pred
    table = pd.DataFrame({name: item["metrics"] for name, item in results.items()}).T
    return results, table
