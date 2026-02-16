import numpy as np
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold


def param_spaces():
    return {
        "LR": {"clf__C": np.logspace(-3, 2, 20), "clf__solver": ["lbfgs", "liblinear"]},
        "SVC": {"clf__C": np.logspace(-3, 2, 20), "clf__gamma": ["scale", "auto"]},
        "RF": {
            "clf__n_estimators": np.arange(150, 501, 50),
            "clf__max_depth": [None] + list(np.arange(4, 16, 2)),
            "clf__min_samples_split": np.arange(2, 11),
            "clf__min_samples_leaf": np.arange(1, 6),
            "clf__max_features": ["sqrt", "log2", None],
        },
        "BRF": {
            "clf__n_estimators": np.arange(150, 501, 50),
            "clf__max_depth": [None] + list(np.arange(4, 16, 2)),
            "clf__min_samples_split": np.arange(2, 11),
            "clf__min_samples_leaf": np.arange(1, 6),
            "clf__max_features": ["sqrt", "log2", None],
        },
        "EasyEnsemble": {"clf__n_estimators": np.arange(10, 61, 10)},
        "RUSBoost": {"clf__n_estimators": np.arange(50, 301, 50)},
    }


def make_search(pipe, model_name: str, n_iter: int = 10):
    space = param_spaces().get(model_name, {})
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    if model_name in ("RF", "BRF"):
        n_iter = max(n_iter, 15)
    return RandomizedSearchCV(
        estimator=pipe,
        param_distributions=space,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )