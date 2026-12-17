import pandas as pd
from sklearn.naive_bayes import GaussianNB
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

print('\nFirst 10 Training Data:')
train_preview = X_train.head(10).copy()
train_preview['Churn'] = y_train.iloc[:10].to_numpy()
print(train_preview.to_string())

clf = GaussianNB(priors=[0.5, 0.5])
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print('\nFirst 10 Test Data with Classification Results:')
test_preview = X_test.head(10).copy()
test_preview['Actual Churn'] = y_test.iloc[:10].to_numpy()
test_preview['Predicted Churn'] = y_pred[:10]
print(test_preview.to_string())

print('\nConfusion Matrix:')
print(confusion_matrix(y_test, y_pred))

print('\nClassification Report:')
print(classification_report(y_test, y_pred, zero_division=0))

print('Evaluasi')
print(f'Accuracy : {accuracy_score(y_test, y_pred):.4f}')
print(f'Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}')
print(f'Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}')
print(f'F1-Score : {f1_score(y_test, y_pred, zero_division=0):.4f}')

print('\nModel Diagnostics:')
print('Classes:', clf.classes_)
print('Class Count:', clf.class_count_)
print('Class Prior:', clf.class_prior_)
print('Var Smoothing:', clf.var_smoothing)
print('\nClass Means (theta_):')
print(pd.DataFrame(clf.theta_, index=clf.classes_, columns=X_train.columns).to_string())
print('\nClass Variances (var_):')
print(pd.DataFrame(clf.var_, index=clf.classes_, columns=X_train.columns).to_string())
