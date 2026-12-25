import time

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
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA_DIR = './result/xgboost'

X_train = pd.read_csv(f'{DATA_DIR}/training.csv')
X_test = pd.read_csv(f'{DATA_DIR}/testing.csv')
y_train = pd.read_csv(f'{DATA_DIR}/train_y.csv').squeeze().astype(int)
y_test = pd.read_csv(f'{DATA_DIR}/test_y.csv').squeeze().astype(int)

print('Model: XGBoost')
print('\nProcessed data shapes:')
print('X_train:', X_train.shape, '| y_train:', y_train.shape)
print('X_test :', X_test.shape, '| y_test :', y_test.shape)
print('Features:', list(X_train.columns))


def print_class_counts(label, target):
    counts = target.value_counts().sort_index()
    total = len(target)
    print(f'\n{label}:')
    print(f'  Total samples: {total}')
    for class_value, count in counts.items():
        percentage = count / total * 100
        print(f'  Class {class_value}: {count} ({percentage:.2f}%)')


all_y = pd.concat([y_train, y_test])
print_class_counts('Number of samples per class - Entire processed dataset', all_y)
print_class_counts('Number of samples per class - Training set (70%)', y_train)
print_class_counts('Number of samples per class - Test set (30%)', y_test)

print('\nScoring metric for cross-validation: F1-score (pos_label=1)')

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

print('\nGrid configurations:', len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['learning_rate']) * len(param_grid['scale_pos_weight']))
print(f'StratifiedKFold: n_splits=5, shuffle=True, random_state={RANDOM_STATE}')
print(f'scale_pos_weight balanced value: {balanced_scale_pos_weight}')

grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    scoring=scorer,
    cv=cv,
    refit=True,
    return_train_score=True,
    n_jobs=1,
)

print('\nStarting hyperparameter tuning...')
tuning_start = time.time()
grid_search.fit(X_train, y_train)
tuning_seconds = time.time() - tuning_start
print(f'Tuning completed in {tuning_seconds:.2f} seconds')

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
    'mean_train_score': 'train_f1_mean',
    'std_train_score': 'train_f1_std',
    'mean_test_score': 'cv_f1_mean',
    'std_test_score': 'cv_f1_std',
    'rank_test_score': 'rank',
    'mean_fit_time': 'fit_seconds_mean',
})
summary_df = summary_df.sort_values('rank').reset_index(drop=True)
print('\nPerformance of every grid configuration (sorted by CV F1 rank):')
print(summary_df.to_string(index=False, float_format=lambda value: f'{value:.4f}'))

print('\nBest grid configuration:')
for param_name, param_value in grid_search.best_params_.items():
    print(f'  {param_name}: {param_value}')
print(f'  Best mean CV F1: {grid_search.best_score_:.4f}')
print(f'  CV F1 std: {results_df.loc[grid_search.best_index_, "std_test_score"]:.4f}')

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print('\nConfusion Matrix (best configuration, 30% test set):')
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print('\nClassification Report (best configuration, 30% test set):')
print(classification_report(y_test, y_pred, zero_division=0))

print('Performance Metrics (best configuration, 30% test set):')
print(f'Accuracy : {accuracy_score(y_test, y_pred):.4f}')
print(f'Precision: {precision_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}')
print(f'Recall   : {recall_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}')
print(f'F1-Score : {f1_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}')
