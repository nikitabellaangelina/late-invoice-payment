from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 2026
DATA_PATH = Path("data/raw/invoices_dummy.csv")

TARGET = "is_late"
CATEGORICAL = ["customer_segment"]
NUMERIC = [
    "invoice_amount_idr",
    "payment_terms_days",
    "prior_late_count_12m",
    "customer_tenure_months",
]
# days_late, payment_date and is_late are outcomes. They are excluded from features to avoid leakage.
FEATURES = CATEGORICAL + NUMERIC


def build_preprocessor():
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


def build_models():
    return {
        "logistic_regression": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, class_weight="balanced"),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    thresholds = np.arange(0.05, 0.95, 0.01)

    for name, model in build_models().items():
        # Choose the decision threshold on training data only, using out-of-fold predictions.
        oof_proba = cross_val_predict(
            model, X_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        f1_scores = [f1_score(y_train, oof_proba >= t) for t in thresholds]
        best_threshold = thresholds[int(np.argmax(f1_scores))]

        model.fit(X_train, y_train)
        test_proba = model.predict_proba(X_test)[:, 1]
        test_pred = (test_proba >= best_threshold).astype(int)

        print(f"\n=== {name} ===")
        print(f"Threshold chosen on training CV: {best_threshold:.2f}")
        print(f"ROC-AUC:   {roc_auc_score(y_test, test_proba):.3f}")
        print(f"Precision: {precision_score(y_test, test_pred):.3f}")
        print(f"Recall:    {recall_score(y_test, test_pred):.3f}")
        print(f"F1:        {f1_score(y_test, test_pred):.3f}")
        print(classification_report(y_test, test_pred, digits=3))


if __name__ == "__main__":
    main()