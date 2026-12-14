import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from src.evaluation import evaluate_models


def test_models_return_required_metrics():
    X, y = make_classification(n_samples=500, n_features=6, weights=[0.88, 0.12],
                               random_state=7, flip_y=0.01)
    X_train, X_test = X[:350], X[350:]
    y_train, y_test = y[:350], y[350:]
    prep = ColumnTransformer([("scale", StandardScaler(), list(range(X.shape[1])))])
    results, table = evaluate_models(X_train, X_test, y_train, y_test, prep)
    assert set(results) == {"Logistic Regression", "Random Forest"}
    assert {"Precision", "Recall", "F1-score", "ROC-AUC"}.issubset(table.columns)
    assert np.isfinite(table[["Precision", "Recall", "F1-score", "ROC-AUC"]].to_numpy()).all()
