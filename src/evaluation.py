import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate

RANDOM_STATE = 42
PRIMARY_METRIC = "PR-AUC"

SCORING = {
    "PR-AUC": "average_precision",
    "F1": "f1",
    "Recall": "recall",
    "ROC-AUC": "roc_auc",
}


def get_cv(n_splits=5):
    """Tüm ekip üyeleri için ortak 5 katlı tabakalı çapraz doğrulama nesnesi."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def evaluate_cv(pipeline, X_train, y_train, model_name, feature_subset_label, cv=None):
    """
    Bir Pipeline'ı ortak 5 katlı ÇD ile değerlendirir.
    Ortalama ± ss, eğitim-ÇD aşırı öğrenme farkı ve toplam çalışma süresini döndürür.
    """
    if cv is None:
        cv = get_cv()

    start = time.perf_counter()
    cv_res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
    )
    elapsed = time.perf_counter() - start

    row = {
        "Model": model_name,
        "Öznitelik Alt Kümesi": feature_subset_label,
    }
    for metric in SCORING:
        mean_val = cv_res[f"test_{metric}"].mean()
        std_val = cv_res[f"test_{metric}"].std()
        row[f"ÇD {metric}"] = f"{mean_val:.4f} ± {std_val:.4f}"
        row[f"_cv_{metric}_mean"] = mean_val

    train_pr = float(cv_res["train_PR-AUC"].mean())
    val_pr = float(cv_res["test_PR-AUC"].mean())
    overfit_gap = round(train_pr - val_pr, 4)

    row["Eğitim PR-AUC"] = round(train_pr, 4)
    row["Aşırı Öğrenme Farkı (Eğt-ÇD)"] = 0.0 if abs(overfit_gap) < 1e-9 else overfit_gap
    row["ÇD Süresi (sn)"] = round(elapsed, 2)
    return row


def evaluate_on_test(fitted_pipeline, X_test, y_test):
    """
    Kilitli test kümesinde EN SONDA YALNIZCA BİR KEZ çağrılır.
    """
    y_pred = fitted_pipeline.predict(X_test)
    if hasattr(fitted_pipeline, "predict_proba"):
        y_score = fitted_pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(fitted_pipeline, "decision_function"):
        y_score = fitted_pipeline.decision_function(X_test)
    else:
        y_score = y_pred

    return {
        "Test PR-AUC": round(average_precision_score(y_test, y_score), 4),
        "Test F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "Test Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "Test ROC-AUC": round(roc_auc_score(y_test, y_score), 4),
    }


def extract_oob_score(fitted_pipeline):
    """Bootstrap + oob_score=True olan modellerden OOB doğruluk skorunu çeker."""
    model = fitted_pipeline.named_steps.get("model", fitted_pipeline)
    if hasattr(model, "oob_score_"):
        return round(float(model.oob_score_), 4)
    return None


def format_results_table(rows):
    """Sıralı, gizli yardımcı sütunlardan arındırılmış temiz karşılaştırma tablosu üretir."""
    df = pd.DataFrame(rows)
    df = df.sort_values("_cv_PR-AUC_mean", ascending=False).reset_index(drop=True)
    visible_cols = [c for c in df.columns if not c.startswith("_")]
    return df[visible_cols]
