import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 42
MAX_ITER = 100
DATA_PATH = Path("./data/ecommerce_customer_data_large.csv")
RESULT_DIR = Path("./result/neural_network")


class BalancedMLPClassifier(MLPClassifier):
    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


def load_and_preprocess(path):
    df = pd.read_csv(path)
    rows_before_outlier = len(df)

    df = df.drop_duplicates()
    df = df.drop(columns=["Age"])
    df["Purchase Date"] = pd.to_datetime(df["Purchase Date"])
    df["Returns"] = df["Returns"].fillna(0)
    df["Total Purchase Amount"] = df["Product Price"] * df["Quantity"]
    df = df.drop(columns=["Customer ID", "Customer Name", "Purchase Date"])

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    train_df = X.sample(frac=0.8, random_state=RANDOM_STATE).copy()
    test_df = X.drop(train_df.index).copy()
    train_y = y.loc[train_df.index]
    test_y = y.loc[test_df.index]

    numeric_features = [
        "Product Price",
        "Quantity",
        "Total Purchase Amount",
        "Customer Age",
    ]

    for col in numeric_features:
        q1 = train_df[col].quantile(0.25)
        q3 = train_df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        train_df = train_df[
            (train_df[col] >= lower_bound) & (train_df[col] <= upper_bound)
        ]
        test_df = test_df[
            (test_df[col] >= lower_bound) & (test_df[col] <= upper_bound)
        ]

    train_y = train_y.loc[train_df.index]
    test_y = test_y.loc[test_df.index]

    for col in numeric_features:
        mean_val = train_df[col].mean()
        std_val = train_df[col].std()
        train_df[col] = (train_df[col] - mean_val) / std_val
        test_df[col] = (test_df[col] - mean_val) / std_val

    categorical_features = ["Product Category", "Payment Method", "Gender"]
    train_encoded = pd.get_dummies(
        train_df, columns=categorical_features, drop_first=True
    )
    test_encoded = pd.get_dummies(
        test_df, columns=categorical_features, drop_first=True
    )
    train_encoded, test_encoded = train_encoded.align(
        test_encoded, join="left", axis=1, fill_value=0
    )

    bool_cols_train = train_encoded.select_dtypes(include=["bool"]).columns
    bool_cols_test = test_encoded.select_dtypes(include=["bool"]).columns
    if len(bool_cols_train) > 0:
        train_encoded[bool_cols_train] = train_encoded[bool_cols_train].astype(int)
    if len(bool_cols_test) > 0:
        test_encoded[bool_cols_test] = test_encoded[bool_cols_test].astype(int)

    X_train = train_encoded.astype(float)
    X_test = test_encoded.astype(float)
    y_train = train_y.astype(int)
    y_test = test_y.astype(int)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        rows_before_outlier,
    )


def print_class_distribution(label, target):
    print(f"\n{label}:")
    total = len(target)
    counts = target.value_counts().sort_index()
    for class_value in [0, 1]:
        count = int(counts.get(class_value, 0))
        print(f"  Kelas {class_value}: {count} ({count / total * 100:.2f}%)")


RESULT_DIR.mkdir(parents=True, exist_ok=True)

X_train, X_test, y_train, y_test, rows_before_outlier = load_and_preprocess(
    DATA_PATH
)

print("Dataset e-commerce - Neural Network (MLP)")
print(f"Jumlah baris sebelum hapus outlier: {rows_before_outlier}")
print(f"Jumlah baris setelah hapus outlier: {len(X_train) + len(X_test)}")
print("\nUkuran data hasil preprocessing:")
print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_test :", X_test.shape, "| y_test :", y_test.shape)
print("Fitur:", list(X_train.columns))

print_class_distribution("Distribusi kelas data latih (80%)", y_train)
print_class_distribution("Distribusi kelas data uji (20%)", y_test)

print("\nModel: MLPClassifier")
print("Metrik penilaian untuk cross-validation: F1-score (pos_label=1)")
print("Strategi penanganan imbalance: sample_weight balanced")

param_grid = {
    "hidden_layer_sizes": [(32,), (64,), (64, 32)],
    "alpha": [0.0001, 0.01],
    "learning_rate_init": [0.001, 0.01],
}

mlp = BalancedMLPClassifier(
    activation="relu",
    solver="adam",
    batch_size=256,
    max_iter=MAX_ITER,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    random_state=RANDOM_STATE,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scorer = make_scorer(f1_score, pos_label=1, zero_division=0)
train_sample_weight = compute_sample_weight("balanced", y_train)

n_configs = (
    len(param_grid["hidden_layer_sizes"])
    * len(param_grid["alpha"])
    * len(param_grid["learning_rate_init"])
)
print(f"\nJumlah konfigurasi grid: {n_configs}")
print(
    f"StratifiedKFold: n_splits=5, shuffle=True, random_state={RANDOM_STATE}"
)
print(
    "Bobot kelas (sample_weight) unik: "
    f"{np.unique(train_sample_weight).round(4)}"
)

grid_search = GridSearchCV(
    estimator=mlp,
    param_grid=param_grid,
    scoring=scorer,
    cv=cv,
    refit=True,
    return_train_score=True,
    n_jobs=1,
)

print("\nMemulai tuning hyperparameter...")
tuning_start = time.time()
with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always", ConvergenceWarning)
    grid_search.fit(X_train, y_train)
tuning_seconds = time.time() - tuning_start
convergence_warning_count = sum(
    issubclass(warning.category, ConvergenceWarning) for warning in caught_warnings
)
print(f"Tuning selesai dalam {tuning_seconds:.2f} detik")

results_df = pd.DataFrame(grid_search.cv_results_)
summary_df = pd.DataFrame(
    {
        "hidden_layer_sizes": results_df["param_hidden_layer_sizes"].astype(str),
        "alpha": results_df["param_alpha"],
        "learning_rate_init": results_df["param_learning_rate_init"],
        "rata2_f1_latih": results_df["mean_train_score"],
        "std_f1_latih": results_df["std_train_score"],
        "rata2_f1_cv": results_df["mean_test_score"],
        "std_f1_cv": results_df["std_test_score"],
        "peringkat": results_df["rank_test_score"],
        "rata2_detik_fit": results_df["mean_fit_time"],
    }
)
summary_df = summary_df.sort_values("peringkat").reset_index(drop=True)

print("\nPerforma setiap konfigurasi grid (diurutkan berdasarkan peringkat F1 CV):")
print(summary_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

grid_results_path = RESULT_DIR / "grid_search_results.csv"
summary_df.to_csv(grid_results_path, index=False)
print(f"\nDisimpan: {grid_results_path}")

best_params = grid_search.best_params_
best_cv_std = float(results_df.loc[grid_search.best_index_, "std_test_score"])
best_model = grid_search.best_estimator_

print("\nKonfigurasi grid terbaik:")
for param_name, param_value in best_params.items():
    print(f"  {param_name}: {param_value}")
print(f"  Rata-rata F1 CV terbaik: {grid_search.best_score_:.4f}")
print(f"  Std F1 CV: {best_cv_std:.4f}")

y_pred = best_model.predict(X_test)

print("\nConfusion Matrix (konfigurasi terbaik, data uji 20%):")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification Report (konfigurasi terbaik, data uji 20%):")
print(classification_report(y_test, y_pred, zero_division=0))

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
print("Performance Metrics (konfigurasi terbaik, data uji 20%):")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")

loss_curve = np.asarray(best_model.loss_curve_, dtype=float)
validation_scores = np.asarray(
    getattr(best_model, "validation_scores_", []), dtype=float
)
n_epochs = len(loss_curve)
if len(validation_scores) != n_epochs:
    raise ValueError(
        "Panjang validation_scores_ tidak sama dengan loss_curve_ "
        f"({len(validation_scores)} vs {n_epochs})."
    )

epochs = np.arange(1, n_epochs + 1)
history_df = pd.DataFrame(
    {
        "epoch": epochs,
        "train_loss": loss_curve,
        "validation_accuracy": validation_scores,
    }
)
history_path = RESULT_DIR / "training_history.csv"
history_df.to_csv(history_path, index=False)

best_epoch = int(np.argmax(validation_scores)) + 1
best_validation_accuracy = float(np.max(validation_scores))
final_validation_accuracy = float(validation_scores[-1])
final_training_loss = float(loss_curve[-1])
n_iter = int(best_model.n_iter_)
early_stopped = bool(best_model.early_stopping and n_iter < MAX_ITER)

best_params_json = {
    key: list(value) if isinstance(value, tuple) else value
    for key, value in best_params.items()
}
convergence_info = {
    "model": "MLPClassifier",
    "best_hyperparameters": best_params_json,
    "max_iter": MAX_ITER,
    "n_iter": n_iter,
    "early_stopping": bool(best_model.early_stopping),
    "early_stopped": early_stopped,
    "validation_fraction": float(best_model.validation_fraction),
    "n_iter_no_change": int(best_model.n_iter_no_change),
    "final_training_loss": final_training_loss,
    "best_epoch": best_epoch,
    "best_validation_accuracy": best_validation_accuracy,
    "final_validation_accuracy": final_validation_accuracy,
    "epochs_after_best": n_iter - best_epoch,
    "best_cv_f1": float(grid_search.best_score_),
    "cv_f1_std": best_cv_std,
    "tuning_seconds": float(tuning_seconds),
    "convergence_warning_count": int(convergence_warning_count),
}

convergence_path = RESULT_DIR / "convergence_info.json"
with open(convergence_path, "w", encoding="utf-8") as file:
    json.dump(convergence_info, file, indent=2, ensure_ascii=False)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(
    epochs,
    loss_curve,
    color="#1f77b4",
    linewidth=1.5,
    marker="o",
    markersize=3,
    label="Training loss",
)
ax.axvline(
    best_epoch,
    color="#2ca02c",
    linestyle="--",
    linewidth=1.2,
    label=f"Epoch validasi terbaik ({best_epoch})",
)
ax.set_xlabel("Epoch")
ax.set_ylabel("Training Loss")
ax.set_title("Kurva Training Loss Model Terbaik")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
loss_curve_path = RESULT_DIR / "training_loss_curve.png"
fig.savefig(loss_curve_path, dpi=150)
plt.close(fig)

print("\nRiwayat training model terbaik:")
print("Epoch | Training Loss | Validation Accuracy")
for row in history_df.itertuples(index=False):
    print(f"{row.epoch:5d} | {row.train_loss:13.6f} | {row.validation_accuracy:19.6f}")

print("\nInformasi konvergensi model terbaik:")
print(f"  hidden_layer_sizes     : {best_params['hidden_layer_sizes']}")
print(f"  alpha                  : {best_params['alpha']}")
print(f"  learning_rate_init     : {best_params['learning_rate_init']}")
print(f"  Epoch selesai (n_iter) : {n_iter} dari maksimum {MAX_ITER}")
print(f"  Berhenti lebih awal    : {early_stopped}")
print(f"  Epoch terbaik          : {best_epoch}")
print(f"  Training loss akhir    : {final_training_loss:.6f}")
print(f"  Validasi akurasi terbaik: {best_validation_accuracy:.6f}")
print(f"  Validasi akurasi akhir : {final_validation_accuracy:.6f}")
print(f"  Epoch setelah terbaik  : {n_iter - best_epoch}")
print(f"  Convergence warning    : {convergence_warning_count}")

print("\nFile output:")
for path in [
    grid_results_path,
    history_path,
    loss_curve_path,
    convergence_path,
]:
    print(f"  {path}")
