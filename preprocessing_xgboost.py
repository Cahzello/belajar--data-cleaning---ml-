import os

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.30
OUTPUT_DIR = './result/xgboost'

categorical_features = ['Product Category', 'Payment Method', 'Gender']
numeric_features = ['Product Price', 'Quantity', 'Total Purchase Amount', 'Customer Age']

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv('./data/ecommerce_customer_data_large.csv')
df = df.drop_duplicates()
df = df.drop(columns=['Age'])
df['Purchase Date'] = pd.to_datetime(df['Purchase Date'])
df['Returns'] = df['Returns'].fillna(0)
df['Total Purchase Amount'] = df['Product Price'] * df['Quantity']
df = df.drop(columns=['Customer ID', 'Customer Name', 'Purchase Date'])

X = df.drop(columns=['Churn'])
y = df['Churn'].astype(int)

print('Dataset after basic cleaning:')
print('X:', X.shape, '| y:', y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

for col in numeric_features:
    q1 = X_train[col].quantile(0.25)
    q3 = X_train[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    X_train = X_train[(X_train[col] >= lower_bound) & (X_train[col] <= upper_bound)]
    X_test = X_test[(X_test[col] >= lower_bound) & (X_test[col] <= upper_bound)]

y_train = y_train.loc[X_train.index]
y_test = y_test.loc[X_test.index]

for col in numeric_features:
    mean_val = X_train[col].mean()
    std_val = X_train[col].std()
    X_train[col] = (X_train[col] - mean_val) / std_val
    X_test[col] = (X_test[col] - mean_val) / std_val

train_encoded = pd.get_dummies(X_train, columns=categorical_features, drop_first=True)
test_encoded = pd.get_dummies(X_test, columns=categorical_features, drop_first=True)
train_encoded, test_encoded = train_encoded.align(
    test_encoded,
    join='left',
    axis=1,
    fill_value=0,
)

bool_cols_train = train_encoded.select_dtypes(include=['bool']).columns
bool_cols_test = test_encoded.select_dtypes(include=['bool']).columns
if len(bool_cols_train) > 0:
    train_encoded[bool_cols_train] = train_encoded[bool_cols_train].astype(int)
if len(bool_cols_test) > 0:
    test_encoded[bool_cols_test] = test_encoded[bool_cols_test].astype(int)

X_train = train_encoded.astype(float)
X_test = test_encoded.astype(float)
y_train = y_train.astype(int)
y_test = y_test.astype(int)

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

train_counts = y_train.value_counts().sort_index()
imbalance_ratio = train_counts.max() / train_counts.min()
print('\nImbalance note:')
print(f'  Training minority class is {train_counts.min() / len(y_train) * 100:.2f}% of samples.')
print(f'  Majority-to-minority ratio is {imbalance_ratio:.2f}:1.')
print('  Dataset is imbalanced.')

X_train.to_csv(os.path.join(OUTPUT_DIR, 'training.csv'), index=False)
X_test.to_csv(os.path.join(OUTPUT_DIR, 'testing.csv'), index=False)
y_train.to_csv(os.path.join(OUTPUT_DIR, 'train_y.csv'), index=False)
y_test.to_csv(os.path.join(OUTPUT_DIR, 'test_y.csv'), index=False)

print('\nExported files:')
print(f'  {OUTPUT_DIR}/training.csv')
print(f'  {OUTPUT_DIR}/testing.csv')
print(f'  {OUTPUT_DIR}/train_y.csv')
print(f'  {OUTPUT_DIR}/test_y.csv')
