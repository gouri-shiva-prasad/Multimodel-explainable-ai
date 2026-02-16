from imblearn.pipeline import Pipeline as ImbPipeline

from .data import ensure_target, split
from .preprocessing import build_preprocessor
from .sampling import get_strategies
from .models import get_models
from .optimize import make_search
from .evaluate import evaluate, summarize


def _run_internal(X_train, X_test, y_train, y_test, X_for_preproc, quick: bool = False):
    preprocessor = build_preprocessor(X_for_preproc)
    strategies = get_strategies()
    models = get_models()

    # Optionally trim combos for quick checkpoints
    if quick:
        strategies = {k: strategies[k] for k in ["None", "SMOTE", "SMOTE+Tomek"]}
        models = {k: models[k] for k in ["LR", "RF"]}

    results = []

    for mname, clf in models.items():
        for sname, sampler in strategies.items():
            label = f"{sname} + {mname}"
            if sampler is None:
                pipe = ImbPipeline([("prep", preprocessor), ("clf", clf)])
            elif hasattr(sampler, "steps"):
                pipe = ImbPipeline([("prep", preprocessor), ("hybrid", sampler), ("clf", clf)])
            else:
                pipe = ImbPipeline([("prep", preprocessor), ("sampler", sampler), ("clf", clf)])

            search = make_search(pipe, mname)
            print(f"\n>>> Tuning & training: {label}")
            search.fit(X_train, y_train)
            print(f"Best params: {search.best_params_}")
            best = search.best_estimator_
            metrics = evaluate(best, X_test, y_test, label)
            results.append({**metrics, "best_params": search.best_params_})

    summarize(results)


def run_df(df, quick: bool = False):
    # Accept a pre-built combined DataFrame with a 'target' column
    df = ensure_target(df)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = split(df)
    _run_internal(X_train, X_test, y_train, y_test, X_for_preproc=X, quick=quick)