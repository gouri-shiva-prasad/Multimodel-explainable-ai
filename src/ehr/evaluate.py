import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, recall_score, classification_report


def evaluate(model, X_test, y_test, label: str):
    y_pred = model.predict(X_test)
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc = np.nan
    f1 = f1_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    print(f"\n=== {label} ===")
    if not np.isnan(roc):
        print(f"ROC-AUC: {roc:.4f} | F1: {f1:.4f} | Recall: {rec:.4f}")
    else:
        print(f"F1: {f1:.4f} | Recall: {rec:.4f}")
    print(classification_report(y_test, y_pred))
    return {"label": label, "roc_auc": float(roc) if not np.isnan(roc) else None,
            "f1": float(f1), "recall": float(rec)}


def summarize(results):
    df = pd.DataFrame(results)
    df = df.sort_values(by=["roc_auc", "recall", "f1"], ascending=False)
    print("\n===== Top results (by ROC-AUC) =====")
    print(df.head(10).to_string(index=False))
    return df