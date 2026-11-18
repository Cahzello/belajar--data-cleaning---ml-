import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC


def format_c_tag(c_value):
    mapping = {0.01: "0p01", 0.1: "0p1", 1.0: "1", 10.0: "10"}
    return mapping.get(float(c_value), str(c_value).replace(".", "p"))


def prepare_target(series_or_df):
    if isinstance(series_or_df, pd.DataFrame):
        series_or_df = series_or_df.iloc[:, 0]
    return series_or_df.squeeze().astype(int)


os.makedirs("./result", exist_ok=True)

X_train = pd.read_csv("./result/training.csv")
X_test = pd.read_csv("./result/testing.csv")
y_train = prepare_target(pd.read_csv("./result/train_y.csv"))
y_test = prepare_target(pd.read_csv("./result/test_y.csv"))

bool_cols_train = X_train.select_dtypes(include=["bool"]).columns
bool_cols_test = X_test.select_dtypes(include=["bool"]).columns
if len(bool_cols_train) > 0:
    X_train[bool_cols_train] = X_train[bool_cols_train].astype(int)
if len(bool_cols_test) > 0:
    X_test[bool_cols_test] = X_test[bool_cols_test].astype(int)

X_train = X_train.astype(float)
X_test = X_test.astype(float)

print("Dataset:")
print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_test :", X_test.shape, "| y_test :", y_test.shape)
print("\nClass Distribution (train):")
print(y_train.value_counts().sort_index())
print(y_train.value_counts(normalize=True).sort_index())
print("\nClass Distribution (test):")
print(y_test.value_counts().sort_index())
print(y_test.value_counts(normalize=True).sort_index())

C_VALUES = [0.01, 0.1, 1.0, 10.0]
overview_rows = []

for c_value in C_VALUES:
    c_tag = format_c_tag(c_value)
    print("\n" + "=" * 80)
    print(f"SVC linear kernel | C={c_value}")
    print("=" * 80)

    clf = SVC(kernel="linear", C=c_value, class_weight="balanced", random_state=42)
    t0 = time.time()
    clf.fit(X_train, y_train)
    train_seconds = time.time() - t0
    print(f"Training time: {train_seconds:.2f} seconds")

    t1 = time.time()
    y_pred = clf.predict(X_test)
    predict_seconds = time.time() - t1
    decision_test = clf.decision_function(X_test)
    print(f"Prediction time: {predict_seconds:.2f} seconds")

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Evaluasi")
    print(f"Accuracy : {acc:.6f}")
    print(f"Precision: {prec:.6f}")
    print(f"Recall   : {rec:.6f}")
    print(f"F1-Score : {f1:.6f}")

    # Top 5 first and last classifications in test order
    test_positions = list(range(5)) + list(range(len(X_test) - 5, len(X_test)))
    segments = ["first"] * 5 + ["last"] * 5
    first_last_df = X_test.iloc[test_positions].copy().reset_index(drop=True)
    first_last_df.insert(0, "segment", segments)
    first_last_df.insert(1, "test_index", test_positions)
    first_last_df.insert(2, "y_true", y_test.iloc[test_positions].to_numpy())
    first_last_df.insert(3, "y_pred", pd.Series(y_pred).iloc[test_positions].to_numpy())
    first_last_df.insert(4, "decision_score", pd.Series(decision_test).iloc[test_positions].to_numpy())

    print("\nTop 5 first classifications (test order):")
    print(first_last_df[first_last_df["segment"] == "first"].to_string(index=False))
    print("\nTop 5 last classifications (test order):")
    print(first_last_df[first_last_df["segment"] == "last"].to_string(index=False))

    # Support vectors
    n_support = clf.n_support_
    classes = clf.classes_
    total_sv = int(np.sum(n_support))
    print("\nSupport Vectors:")
    for cls, nsv in zip(classes, n_support):
        print(f"  Class {cls}: {int(nsv)} support vectors")
    print(f"  Total  : {total_sv} support vectors")

    sv_indices = clf.support_
    sv_df = X_train.iloc[sv_indices].copy().reset_index(drop=True)
    sv_df.insert(0, "train_index", sv_indices)
    sv_df.insert(1, "y_train", y_train.iloc[sv_indices].to_numpy())
    if hasattr(clf, "decision_function"):
        sv_decision = clf.decision_function(X_train.iloc[sv_indices])
        sv_df.insert(2, "decision_function", sv_decision)

    print("\nSupport vector data preview (first 5 rows):")
    preview_cols = ["train_index", "y_train"] + (["decision_function"] if "decision_function" in sv_df.columns else []) + list(X_train.columns[:4])
    preview_cols = [c for c in preview_cols if c in sv_df.columns]
    print(sv_df[preview_cols].head(5).to_string(index=False))

    # Write outputs
    first_last_path = f"./result/svm_svc_C{c_tag}_first_last.csv"
    sv_path = f"./result/svm_svc_C{c_tag}_support_vectors.csv"
    summary_path = f"./result/svm_svc_C{c_tag}_summary.txt"

    first_last_df.to_csv(first_last_path, index=False)
    sv_df.to_csv(sv_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"SVC linear kernel\n")
        f.write(f"C: {c_value}\n")
        f.write(f"Parameters: kernel=linear, class_weight=balanced, random_state=42\n")
        f.write(f"Training time (s): {train_seconds:.6f}\n")
        f.write(f"Prediction time (s): {predict_seconds:.6f}\n")
        f.write(f"Classes: {classes.tolist()}\n")
        f.write(f"n_support per class: {n_support.tolist()}\n")
        f.write(f"Total support vectors: {total_sv}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm) + "\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_test, y_pred, zero_division=0))
        f.write("\nEvaluasi:\n")
        f.write(f"Accuracy : {acc:.6f}\n")
        f.write(f"Precision: {prec:.6f}\n")
        f.write(f"Recall   : {rec:.6f}\n")
        f.write(f"F1-Score : {f1:.6f}\n")
        f.write("\nOutput files:\n")
        f.write(f"- {first_last_path}\n")
        f.write(f"- {sv_path}\n")
        f.write(f"- {summary_path}\n")

    print(f"\nSaved: {first_last_path}")
    print(f"Saved: {sv_path}")
    print(f"Saved: {summary_path}")

    overview_rows.append(
        {
            "C": c_value,
            "classes": str(classes.tolist()),
            "n_support_class_0": int(n_support[0]) if len(n_support) > 0 else np.nan,
            "n_support_class_1": int(n_support[1]) if len(n_support) > 1 else np.nan,
            "total_support_vectors": total_sv,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "train_seconds": train_seconds,
        }
    )

overview_df = pd.DataFrame(overview_rows)
overview_path = "./result/svm_svc_c_sweep_overview.csv"
overview_df.to_csv(overview_path, index=False)

print("\n" + "=" * 80)
print("C sweep overview")
print("=" * 80)
print(overview_df.to_string(index=False))
print(f"\nSaved: {overview_path}")

