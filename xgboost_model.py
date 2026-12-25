import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA_DIR = './result/xgboost'

X_train = pd.read_csv(f'{DATA_DIR}/training.csv')
X_test = pd.read_csv(f'{DATA_DIR}/testing.csv')
y_train = pd.read_csv(f'{DATA_DIR}/train_y.csv').squeeze().astype(int)
y_test = pd.read_csv(f'{DATA_DIR}/test_y.csv').squeeze().astype(int)

print('Model: XGBoost')
print('\nUkuran data hasil preprocessing:')
print('X_train:', X_train.shape, '| y_train:', y_train.shape)
print('X_test :', X_test.shape, '| y_test :', y_test.shape)
print('Fitur:', list(X_train.columns))


def print_class_counts(label, target):
    counts = target.value_counts().sort_index()
    total = len(target)
    print(f'\n{label}:')
    print(f'  Total sampel: {total}')
    for class_value, count in counts.items():
        percentage = count / total * 100
        print(f'  Kelas {class_value}: {count} ({percentage:.2f}%)')


all_y = pd.concat([y_train, y_test])
print_class_counts('Jumlah sampel per kelas - Seluruh data hasil preprocessing', all_y)
print_class_counts('Jumlah sampel per kelas - Data latih (70%)', y_train)
print_class_counts('Jumlah sampel per kelas - Data uji (30%)', y_test)

print('\nMetrik penilaian untuk cross-validation: F1-score (pos_label=1)')

neg_count = int((y_train == 0).sum())
pos_count = int((y_train == 1).sum())
balanced_scale_pos_weight = round(neg_count / pos_count, 4)

param_grid = {
    'n_estimators': [100, 300],
    'max_depth': [3, 6],
    'learning_rate': [0.05, 0.1],
    'scale_pos_weight': [1.0, balanced_scale_pos_weight],
}

xgb_model = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    tree_method='hist',
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scorer = make_scorer(f1_score, pos_label=1, zero_division=0)

print('\nJumlah konfigurasi grid:', len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['learning_rate']) * len(param_grid['scale_pos_weight']))
print(f'StratifiedKFold: n_splits=5, shuffle=True, random_state={RANDOM_STATE}')
print(f'Nilai scale_pos_weight seimbang: {balanced_scale_pos_weight}')

grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    scoring=scorer,
    cv=cv,
    refit=True,
    return_train_score=True,
    n_jobs=1,
)

print('\nMemulai tuning hyperparameter...')
tuning_start = time.time()
grid_search.fit(X_train, y_train)
tuning_seconds = time.time() - tuning_start
print(f'Tuning selesai dalam {tuning_seconds:.2f} detik')

results_df = pd.DataFrame(grid_search.cv_results_)
summary_columns = [
    'param_n_estimators',
    'param_max_depth',
    'param_learning_rate',
    'param_scale_pos_weight',
    'mean_train_score',
    'std_train_score',
    'mean_test_score',
    'std_test_score',
    'rank_test_score',
    'mean_fit_time',
]
summary_df = results_df[summary_columns].copy()
summary_df = summary_df.rename(columns={
    'param_n_estimators': 'n_estimators',
    'param_max_depth': 'max_depth',
    'param_learning_rate': 'learning_rate',
    'param_scale_pos_weight': 'scale_pos_weight',
    'mean_train_score': 'rata2_f1_latih',
    'std_train_score': 'std_f1_latih',
    'mean_test_score': 'rata2_f1_cv',
    'std_test_score': 'std_f1_cv',
    'rank_test_score': 'peringkat',
    'mean_fit_time': 'rata2_detik_fit',
})
summary_df = summary_df.sort_values('peringkat').reset_index(drop=True)
print('\nPerforma setiap konfigurasi grid (diurutkan berdasarkan peringkat F1 CV):')
print(summary_df.to_string(index=False, float_format=lambda value: f'{value:.4f}'))

print('\nKonfigurasi grid terbaik:')
for param_name, param_value in grid_search.best_params_.items():
    print(f'  {param_name}: {param_value}')
print(f'  Rata-rata F1 CV terbaik: {grid_search.best_score_:.4f}')
print(f'  Std F1 CV: {results_df.loc[grid_search.best_index_, "std_test_score"]:.4f}')

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

print('\nConfusion Matrix (konfigurasi terbaik, data uji 30%):')
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print('\nClassification Report (konfigurasi terbaik, data uji 30%):')
print(classification_report(y_test, y_pred, zero_division=0))

print('Performance Metrics (konfigurasi terbaik, data uji 30%):')
print(f'Accuracy : {accuracy_score(y_test, y_pred):.4f}')
print(f'Precision: {precision_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}')
print(f'Recall   : {recall_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}')
print(f'F1-Score : {f1_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}')

print('\nMetrik Berbasis Probabilitas (konfigurasi terbaik, data uji 30%):')
print(f'ROC-AUC : {roc_auc_score(y_test, y_proba):.4f}')
print(f'PR-AUC  : {average_precision_score(y_test, y_proba):.4f}')
print(f'Baseline PR-AUC (proporsi positif): {y_test.mean():.4f}')
