import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MIN_TEST_RECALL = 0.95


def build_models(p):
    seed = p["seed"]
    m = p["models"]
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=seed, **m["logistic_regression"])),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(random_state=seed, **m["random_forest"])),
        ]),
    }


def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n. Behaves sensibly for small n and k near n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def evaluate(y, proba, threshold):
    """Metrics for one set of predicted malignant probabilities at one decision threshold.
    Class 1 is malignant, the positive class."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    n_pos = tp + fn
    lo, hi = wilson_interval(tp, n_pos)
    return {
        "threshold": float(threshold),
        "malignant_recall": tp / n_pos if n_pos else 0.0,
        "malignant_recall_ci95": [lo, hi],
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def select_threshold(y, proba, target_recall):
    """Pick the decision threshold from predictions made on data the model did not train on.

    Among thresholds whose malignant recall is at least `target_recall`, take the one with the
    best precision (ties go to the higher threshold). The returned value sits halfway between
    that candidate and the next lower predicted probability, so it does not hinge on one case.
    """
    y = np.asarray(y)
    proba = np.asarray(proba)
    uniq = np.unique(proba)
    n_pos = int(y.sum())
    best_t, best_prec = None, -1.0
    for t in uniq:
        pred = proba >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        recall = tp / n_pos if n_pos else 0.0
        if recall < target_recall:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        if prec > best_prec or (prec == best_prec and best_t is not None and t > best_t):
            best_t, best_prec = float(t), prec
    if best_t is None:          # cannot happen for target <= 1 (lowest threshold catches everything)
        return 0.5
    lower = uniq[uniq < best_t]
    mid = (best_t + float(lower.max())) / 2 if lower.size else best_t
    return round(float(min(max(mid, 0.0), 1.0)), 4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-version", default="dev")
    ap.add_argument("--params", default="params.yaml")
    a = ap.parse_args(argv)

    p = yaml.safe_load(open(a.params))
    seed = p["seed"]
    target_recall = p.get("target_recall", 0.98)

    df = pd.read_csv(a.data_path)
    features = [c for c in df.columns if c != "target"]
    X = df[features].to_numpy()
    y = (df["target"] == 0).astype(int).to_numpy()   # 1 = malignant (positive class)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=p["test_size"], stratify=y, random_state=seed)

    cv = StratifiedKFold(n_splits=p["cv_folds"], shuffle=True, random_state=seed)
    scoring = {"recall": "recall", "accuracy": "accuracy", "roc_auc": "roc_auc"}

    results = {}
    models = build_models(p)
    for name, model in models.items():
        cvr = cross_validate(model, X_tr, y_tr, cv=cv, scoring=scoring)
        cv_m = {
            "malignant_recall": float(np.mean(cvr["test_recall"])),
            "accuracy": float(np.mean(cvr["test_accuracy"])),
            "roc_auc": float(np.mean(cvr["test_roc_auc"])),
        }
        model.fit(X_tr, y_tr)
        proba_te = model.predict_proba(X_te)[:, 1]          # class 1 = malignant
        results[name] = {"cv": cv_m, "test": evaluate(y_te, proba_te, 0.5)}

    best = max(results, key=lambda n: (results[n]["cv"]["malignant_recall"],
                                       results[n]["cv"]["roc_auc"]))

    # Decision threshold: chosen from out-of-fold predictions on the training set only,
    # so the test set stays untouched until the final report.
    oof = cross_val_predict(models[best], X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold = select_threshold(y_tr, oof, target_recall)
    proba_te = models[best].predict_proba(X_te)[:, 1]
    decision = {
        "threshold": threshold,
        "target_recall": target_recall,
        "selected_on": "out-of-fold predictions on the training set",
        "oof": evaluate(y_tr, oof, threshold),
        "test": evaluate(y_te, proba_te, threshold),
        "test_at_0.5": evaluate(y_te, proba_te, 0.5),
    }

    print(f"{'model':22s} {'cv_recall':>9s} {'cv_auc':>7s} | {'te_recall@.5':>12s} {'te_auc':>7s}")
    for n, r in results.items():
        star = " <== selected" if n == best else ""
        print(f"{n:22s} {r['cv']['malignant_recall']:9.4f} {r['cv']['roc_auc']:7.4f} | "
              f"{r['test']['malignant_recall']:12.4f} {r['test']['roc_auc']:7.4f}{star}")
    d = decision["test"]
    print(f"threshold {threshold} (target OOF recall {target_recall}): test recall "
          f"{d['malignant_recall']:.4f} CI95 [{d['malignant_recall_ci95'][0]:.3f}, "
          f"{d['malignant_recall_ci95'][1]:.3f}], precision {d['precision']:.4f}, "
          f"confusion {d['confusion']}")

    if d["malignant_recall"] < MIN_TEST_RECALL:
        print(f"FAIL: test malignant recall below {MIN_TEST_RECALL} at the chosen threshold",
              file=sys.stderr)
        sys.exit(1)

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[best], out / "model.joblib")
    card = {
        "model_version": a.model_version,
        "model_family": best,
        "feature_names": features,
        "positive_class": "malignant",
        "decision_threshold": threshold,
        "threshold_target_recall": target_recall,
        "metrics": {"cv": results[best]["cv"], "test": decision["test"],
                    "test_at_0.5": decision["test_at_0.5"]},
        "seed": seed,
        "sklearn_version": sklearn.__version__,
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    (out / "metrics.json").write_text(json.dumps(
        {"selected": best, "candidates": results, "decision": decision}, indent=2))
    print(f"Saved model + card to {out}")


if __name__ == "__main__":
    main()
