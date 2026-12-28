import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORIES, FEATURES, NUMBERS, YES_NO, load

ROOT = Path(__file__).parent


def make_model(numbers=NUMBERS, categories=CATEGORIES):
    one_hot = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    columns = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), numbers),
        ("yes_no", SimpleImputer(strategy="most_frequent"), YES_NO),
        ("categories", one_hot, categories),
    ])
    pipeline = make_pipeline(columns, StandardScaler(), LogisticRegression(max_iter=5000))
    return GridSearchCV(
        pipeline,
        {"logisticregression__C": np.logspace(-3, 2, 16)},
        scoring="neg_log_loss",
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
    )


def score(y, risk):
    predicted = risk >= 0.5
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "sensitivity": float(recall_score(y, predicted)),
        "specificity": float(recall_score(y, predicted, pos_label=0)),
        "auc": float(roc_auc_score(y, risk)),
    }


def cross_validate_once(X, y, seed, **columns):
    risk = np.zeros(len(y))
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    for train, test in folds.split(X, y):
        # make_model tunes C with its own folds, so the test patients aren't used for that either
        model = make_model(**columns).fit(X.iloc[train], y.iloc[train])
        risk[test] = model.predict_proba(X.iloc[test])[:, 1]
    return score(y, risk)


def cross_validate(X, y, repeats=10, **columns):
    # With 303 patients the score moves by a few points depending on the split
    # One thread per worker, or they compete for the processor and it takes several minutes
    with parallel_config("loky", n_jobs=4, inner_max_num_threads=1):
        runs = Parallel()(
            delayed(cross_validate_once)(X, y, seed, **columns) for seed in range(repeats)
        )
    accuracies = [run["accuracy"] for run in runs]
    result = {name: float(np.mean([run[name] for run in runs])) for name in runs[0]}
    result["accuracy_range"] = [min(accuracies), max(accuracies)]
    return result


def describe(y):
    share = float(y.mean())
    return {
        "patients": len(y),
        "with_disease": int(y.sum()),
        "always_guess_commonest": max(share, 1 - share),
    }


def export_model(model, X):
    """The weights and scaling, for web/model.js to use."""
    columns, scaler, logistic = model.best_estimator_
    one_hot = columns.named_transformers_["categories"][-1]

    names = [(feature, None) for feature in NUMBERS + YES_NO]
    for feature, levels in zip(CATEGORIES, one_hot.categories_):
        names += [(feature, float(level)) for level in levels]

    terms = []
    for i, (feature, level) in enumerate(names):
        terms.append({
            "feature": feature,
            "level": level,
            "mean": float(scaler.mean_[i]),
            "scale": float(scaler.scale_[i]),
            "weight": float(logistic.coef_[0][i]),
        })
    return {
        "intercept": float(logistic.intercept_[0]),
        "terms": terms,
        "range": {name: [float(X[name].min()), float(X[name].max())] for name in NUMBERS},
    }


def save(path, data):
    (ROOT / path).write_text(json.dumps(data, indent=2) + "\n")


def main():
    X, y = load("cleveland")
    results = {
        "cleveland": describe(y) | cross_validate(X[FEATURES], y),
        "cleveland_with_imaging": cross_validate(
            X, y, numbers=NUMBERS + ["ca"], categories=CATEGORIES + ["slope", "thal"]
        ),
        "other_hospitals": {},
    }

    model = make_model().fit(X[FEATURES], y)
    for hospital in ["hungarian", "switzerland", "va"]:
        X_other, y_other = load(hospital)
        risk = model.predict_proba(X_other[FEATURES])[:, 1]
        results["other_hospitals"][hospital] = describe(y_other) | score(y_other, risk)

    save("results.json", results)
    save("web/model.json", export_model(model, X) | {"results": results})

    # The JavaScript tests compare the page's answers with these
    risk = model.predict_proba(X[FEATURES])[:, 1]
    patients = X[FEATURES].to_dict("records")
    save("tests/expected.json", [
        {"patient": patient, "risk": float(r)} for patient, r in zip(patients, risk)
    ])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
