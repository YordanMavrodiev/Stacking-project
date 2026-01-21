#!/usr/bin/env python3
import argparse
import sys
import numpy as np
import pandas as pd
from joblib import dump, load

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)


def _make_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _normalize_binary_target(y: pd.Series, positive: str | None):
    if pd.api.types.is_bool_dtype(y):
        return y.astype(int).to_numpy(), "True"

    if pd.api.types.is_numeric_dtype(y):
        vals = sorted(pd.unique(y.dropna()))
        if len(vals) != 2:
            raise ValueError(f"Target must be binary; got values: {vals}")
        mapping = {vals[0]: 0, vals[1]: 1}
        return y.map(mapping).astype(int).to_numpy(), str(vals[1])

    y_str = y.astype(str).str.strip()
    vals = sorted(pd.unique(y_str.dropna()))
    if len(vals) != 2:
        raise ValueError(f"Target must be binary; got values: {vals}")

    if positive is None:
        for cand in ["Yes", "yes", "1", "True", "true", "Churn", "churn", ">50K", ">50K."]:
            if cand in vals:
                positive = cand
                break
        if positive is None:
            positive = vals[1]

    if positive not in vals:
        raise ValueError(f"--positive '{positive}' not in target values: {vals}")

    mapping = {vals[0]: 0, vals[1]: 0}
    mapping[positive] = 1
    return y_str.map(mapping).astype(int).to_numpy(), positive


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    other_cols = [c for c in X.columns if c not in cat_cols and c not in num_cols]
    cat_cols += other_cols

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", _make_onehot()),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _base_models():
    return [
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ("rf", RandomForestClassifier(
            n_estimators=400, random_state=42, n_jobs=-1, class_weight="balanced_subsample"
        )),
        ("gb", GradientBoostingClassifier(random_state=42)),
        ("svm", SVC(probability=True, class_weight="balanced", random_state=42)),
    ]


def _build_pipeline():
    final_est = LogisticRegression(max_iter=2000, class_weight="balanced")

    stack = StackingClassifier(
        estimators=_base_models(),
        final_estimator=final_est,
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1
    )

    return Pipeline([
        ("prep", None),
        ("model", stack),
    ])


def _evaluate_binary(y_true, proba_pos, threshold=0.5):
    pred = (proba_pos >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba_pos)),
        "pr_auc": float(average_precision_score(y_true, proba_pos)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        "threshold": float(threshold),
    }


def _load_xy(args):
    df = pd.read_csv(args.csv)

    drop_cols = [c.strip() for c in (args.drop or "").split(",") if c.strip()]
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])

    if args.target not in df.columns:
        raise ValueError(f"Target '{args.target}' not found. Columns: {list(df.columns)}")

    X = df.drop(columns=[args.target])
    y, pos_used = _normalize_binary_target(df[args.target], args.positive)
    return X, y, drop_cols, pos_used


def cmd_compare(args):
    X, y, drop_cols, pos_used = _load_xy(args)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    pre = _build_preprocessor(X_train)

    results = []
    for name, est in _base_models():
        pipe = Pipeline([("prep", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        m = _evaluate_binary(y_test, proba, threshold=args.threshold)
        results.append((f"base:{name}", m["roc_auc"], m["pr_auc"], m["f1"]))

    stack_pipe = _build_pipeline()
    stack_pipe.set_params(prep=pre)
    stack_pipe.fit(X_train, y_train)
    proba_s = stack_pipe.predict_proba(X_test)[:, 1]
    ms = _evaluate_binary(y_test, proba_s, threshold=args.threshold)
    results.append(("STACKING", ms["roc_auc"], ms["pr_auc"], ms["f1"]))

    results.sort(key=lambda r: r[1], reverse=True)
    print("\n=== COMPARE RESULTS ===")
    print(f"Positive label used: {pos_used}")
    print(f"Dropped columns: {drop_cols}\n")
    print(f"{'model':<12}  {'ROC-AUC':>7}  {'PR-AUC':>7}  {'F1':>7}")
    print("-" * 40)
    for r in results:
        print(f"{r[0]:<12}  {r[1]:7.3f}  {r[2]:7.3f}  {r[3]:7.3f}")


def cmd_train(args):
    X, y, drop_cols, pos_used = _load_xy(args)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    pre = _build_preprocessor(X_train)

    model = _build_pipeline()
    model.set_params(prep=pre)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    metrics = _evaluate_binary(y_test, proba, threshold=args.threshold)
    metrics["positive_label_used"] = pos_used

    bundle = {
        "pipeline": model,
        "feature_cols": list(X.columns),
        "target": args.target,
        "positive_label": pos_used,
        "drop_cols": drop_cols,
        "metrics": metrics,
    }
    dump(bundle, args.model_out)

    print("\n=== TRAIN DONE ===")
    print(f"Saved model: {args.model_out}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


def cmd_predict(args):
    bundle = load(args.model)
    model = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    drop_cols = bundle.get("drop_cols", [])

    df = pd.read_csv(args.csv)
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in predict CSV: {missing}")

    X = df[feature_cols]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= args.threshold).astype(int)

    out = df.copy()
    out["stack_proba_pos"] = proba
    out[f"stack_pred@{args.threshold}"] = pred

    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Wrote: {args.out}")
    else:
        print(out[["stack_proba_pos", f"stack_pred@{args.threshold}"]].head(10).to_string(index=False))


def main():
    p = argparse.ArgumentParser("Stacking methods app (compare/train/predict)")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--csv", required=True)
    common.add_argument("--target", required=True)
    common.add_argument("--positive", default=None)
    common.add_argument("--drop", default="")
    common.add_argument("--test-size", type=float, default=0.30)
    common.add_argument("--threshold", type=float, default=0.50)

    c = sub.add_parser("compare", parents=[common])
    c.set_defaults(func=cmd_compare)

    t = sub.add_parser("train", parents=[common])
    t.add_argument("--model-out", required=True)
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict")
    pr.add_argument("--model", required=True)
    pr.add_argument("--csv", required=True)
    pr.add_argument("--out", default=None)
    pr.add_argument("--threshold", type=float, default=0.50)
    pr.set_defaults(func=cmd_predict)

    args = p.parse_args()
    try:
        args.func(args)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
