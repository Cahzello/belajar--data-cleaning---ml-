import pandas as pd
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
DATA_PATH = "./data/ecommerce_customer_data_large.csv"


class BalancedMLPClassifier(MLPClassifier):
    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


def load_and_preprocess(path):
    df = pd.read_csv(path)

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

    return X_train, X_test, y_train, y_test


X_train, X_test, y_train, y_test = load_and_preprocess(DATA_PATH)

print(f"Ukuran X_train: {X_train.shape} | y_train: {y_train.shape}")
print(f"Ukuran X_test : {X_test.shape} | y_test : {y_test.shape}")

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

grid_search = GridSearchCV(
    estimator=mlp,
    param_grid=param_grid,
    scoring=scorer,
    cv=cv,
    refit=True,
    return_train_score=True,
    n_jobs=1,
)

grid_search.fit(X_train, y_train)

results_df = pd.DataFrame(grid_search.cv_results_)
summary_df = pd.DataFrame(
    {
        "hidden_layer_sizes": results_df["param_hidden_layer_sizes"].astype(str),
        "alpha": results_df["param_alpha"],
        "learning_rate_init": results_df["param_learning_rate_init"],
        "rata2_f1_latih": results_df["mean_train_score"],
        "rata2_f1_cv": results_df["mean_test_score"],
        "std_f1_cv": results_df["std_test_score"],
        "peringkat": results_df["rank_test_score"],
    }
).sort_values("peringkat").reset_index(drop=True)

print("\n=== Tabel Hasil Grid Search ===")
print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("\n=== Konfigurasi & Performa Terbaik ===")
print("Parameter terbaik:", grid_search.best_params_)
print(f"F1-Score CV terbaik: {grid_search.best_score_:.4f}")

print("\nConfusion Matrix (Data Uji 20%):")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification Report (Data Uji 20%):")
print(classification_report(y_test, y_pred, zero_division=0))

print("Ringkasan Metrik Data Uji (20%):")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}")
print(f"F1-Score : {f1_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}")