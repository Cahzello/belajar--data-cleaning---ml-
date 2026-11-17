import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

X_train = pd.read_csv('./result/training.csv')
X_test = pd.read_csv('./result/testing.csv')
y_train = pd.read_csv('./result/train_y.csv').squeeze()
y_test = pd.read_csv('./result/test_y.csv').squeeze()

if isinstance(y_train, pd.DataFrame):
    y_train = y_train.iloc[:, 0]
if isinstance(y_test, pd.DataFrame):
    y_test = y_test.iloc[:, 0]

bool_cols_train = X_train.select_dtypes(include=['bool']).columns
bool_cols_test = X_test.select_dtypes(include=['bool']).columns
if len(bool_cols_train) > 0:
    X_train[bool_cols_train] = X_train[bool_cols_train].astype(int)
if len(bool_cols_test) > 0:
    X_test[bool_cols_test] = X_test[bool_cols_test].astype(int)

X_train = X_train.astype(float)
X_test = X_test.astype(float)
y_train = y_train.astype(int)
y_test = y_test.astype(int)

print('Dataset: ')
print('X_train:', X_train.shape, '| y_train:', y_train.shape)
print('X_test:', X_test.shape, '| y_test:', y_test.shape)
print('\nClass Distribution:')
print('y_train:\n', y_train.value_counts(normalize=True))
print('y_test:\n', y_test.value_counts(normalize=True))

clf = LinearSVC(
    penalty='l2',
    loss='squared_hinge',
    dual='auto',
    C=1.0,
    class_weight='balanced',
    random_state=42,
    max_iter=10000,
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print('\nConfusion Matrix:')
print(confusion_matrix(y_test, y_pred))

print('\nClassification Report:')
print(classification_report(y_test, y_pred))

print('Evaluasi')
print(f'Accuracy : {accuracy_score(y_test, y_pred):.4f}')
print(f'Precision: {precision_score(y_test, y_pred):.4f}')
print(f'Recall   : {recall_score(y_test, y_pred):.4f}')
print(f'F1-Score : {f1_score(y_test, y_pred):.4f}')

coefficients = pd.Series(clf.coef_[0], index=X_train.columns)
importance_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Coefficient': coefficients.values,
    'AbsCoefficient': coefficients.abs().values,
}).sort_values('AbsCoefficient', ascending=False)

print('\nFeature Importance (coefficient-based):')
print(importance_df.to_string(index=False))
