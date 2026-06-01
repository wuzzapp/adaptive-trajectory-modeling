import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

from .config import MODEL_DIR, RANDOM_STATE

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None


@dataclass
class ModelResult:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None = None
    pr_auc: float | None = None


def _pipeline_for_model(model, num_cols, cat_cols):
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("clf", model)])


def _binary_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan,
        "pr_auc": average_precision_score(y_true, y_prob) if y_prob is not None else np.nan,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _multi_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def build_model_zoo(task: str, fast_mode: bool = False):
    n_estimators = 80 if fast_mode else 300
    if task == "binary":
        models = {
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "RandomForest": RandomForestClassifier(n_estimators=n_estimators, random_state=RANDOM_STATE, class_weight="balanced"),
            "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        }
        if XGBClassifier is not None:
            models["XGBoost"] = XGBClassifier(n_estimators=n_estimators, max_depth=5, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=RANDOM_STATE, eval_metric="logloss")
        if LGBMClassifier is not None:
            models["LightGBM"] = LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, random_state=RANDOM_STATE, verbosity=-1)
        if fast_mode:
            models.pop("SVM", None)
        return models

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=n_estimators, random_state=RANDOM_STATE),
        "SVM": SVC(probability=False, random_state=RANDOM_STATE),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(n_estimators=n_estimators, max_depth=5, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=RANDOM_STATE, eval_metric="mlogloss")
    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, random_state=RANDOM_STATE, verbosity=-1)
    if fast_mode:
        models.pop("SVM", None)
    return models


def train_evaluate_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    task: str,
    fast_mode: bool = False,
    cv_splits: int = 5,
) -> tuple[pd.DataFrame, dict]:
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    label_encoder = None
    if task == "multiclass":
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index, name=target_col)
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    artifacts = {}
    for name, model in build_model_zoo(task, fast_mode=fast_mode).items():
        pipe = _pipeline_for_model(model, num_cols, cat_cols)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1] if task == "binary" and hasattr(pipe, "predict_proba") else None

        if task == "binary":
            m = _binary_metrics(y_test, y_pred, y_prob)
            rows.append({"model": name, **m})
        else:
            m = _multi_metrics(y_test, y_pred)
            rows.append({"model": name, **m})

        cv_pred = cross_val_predict(pipe, X, y, cv=skf)
        artifacts[name] = {
            "pipeline": pipe,
            "y_test": y_test,
            "y_pred": y_pred,
            "X_test": X_test,
            "cv_pred": cv_pred,
            "label_encoder": label_encoder,
        }
        joblib.dump(pipe, MODEL_DIR / f"{task}_{name}.joblib")

    return pd.DataFrame(rows), artifacts
