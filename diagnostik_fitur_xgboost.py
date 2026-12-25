import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

RANDOM_STATE = 42
TARGET = 'Churn'
NUMERIC_FEATURES = [
    'Product Price',
    'Quantity',
    'Total Purchase Amount',
    'Customer Age',
    'Returns',
]
CATEGORICAL_FEATURES = ['Product Category', 'Payment Method', 'Gender']

raw = pd.read_csv('./data/ecommerce_customer_data_large.csv')
raw = raw.drop_duplicates()
raw = raw.drop(columns=['Age'])
raw['Purchase Date'] = pd.to_datetime(raw['Purchase Date'])
returns_missing = int(raw['Returns'].isna().sum())
raw['Returns'] = raw['Returns'].fillna(0)
raw['Total Purchase Amount'] = raw['Product Price'] * raw['Quantity']
raw = raw.drop(columns=['Customer Name', 'Purchase Date'])

churn_per_customer = raw.groupby('Customer ID')[TARGET].nunique()
row_frame = raw.drop(columns=['Customer ID'])
row_y = row_frame[TARGET].astype(int)

print('DATASET DIAGNOSTICS')
print('  Rows after basic cleaning:', len(raw))
print('  Unique Customer ID:', raw['Customer ID'].nunique())
print('  Customers with mixed Churn:', int((churn_per_customer > 1).sum()))
print('  Returns missing values filled with 0:', returns_missing)
print('  Churn counts:', row_y.value_counts().sort_index().to_dict())
print(f'  Churn rate: {row_y.mean():.4f}')


def numeric_diagnostics(frame, target, features):
    rows = []
    for col in features:
        feature = frame[col].astype(float)
        class_0 = feature[target == 0]
        class_1 = feature[target == 1]
        mean_0 = class_0.mean()
        mean_1 = class_1.mean()
        auc = roc_auc_score(target, feature)
        if auc > 0.5:
            direction = 'positif'
        elif auc < 0.5:
            direction = 'negatif'
        else:
            direction = 'netral'
        pooled_std = np.sqrt((class_0.var(ddof=1) + class_1.var(ddof=1)) / 2)
        cohens_d = (mean_1 - mean_0) / pooled_std if pooled_std > 0 else 0.0
        _, mannwhitney_p = mannwhitneyu(class_0, class_1, alternative='two-sided')
        mi = mutual_info_classif(
            feature.to_frame(),
            target,
            random_state=RANDOM_STATE,
        )[0]
        rows.append({
            'feature': col,
            'mean_0': mean_0,
            'mean_1': mean_1,
            'std_0': class_0.std(),
            'std_1': class_1.std(),
            'median_0': class_0.median(),
            'median_1': class_1.median(),
            'corr': feature.corr(target),
            'mi': mi,
            'auc': auc,
            'auc_strength': max(auc, 1 - auc),
            'arah': direction,
            'cohens_d': cohens_d,
            'mannwhitney_p': mannwhitney_p,
        })
    return pd.DataFrame(rows)


def categorical_diagnostics(frame, target, features):
    rows = []
    for col in features:
        contingency = pd.crosstab(frame[col], target)
        chi2, p_value, dof, _ = chi2_contingency(contingency)
        n = int(contingency.to_numpy().sum())
        min_dim = min(contingency.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0.0
        codes = pd.Categorical(frame[col]).codes
        mi = mutual_info_classif(
            codes.reshape(-1, 1),
            target,
            discrete_features=True,
            random_state=RANDOM_STATE,
        )[0]
        rows.append({
            'feature': col,
            'chi2': chi2,
            'dof': dof,
            'p_value': p_value,
            'cramers_v': cramers_v,
            'mi': mi,
        })
    return pd.DataFrame(rows)


def print_numeric_table(title, table):
    print(f'\n{title}')
    display = table.sort_values('mi', ascending=False).reset_index(drop=True)
    formatters = {
        'mean_0': lambda value: f'{value:.4f}',
        'mean_1': lambda value: f'{value:.4f}',
        'std_0': lambda value: f'{value:.4f}',
        'std_1': lambda value: f'{value:.4f}',
        'median_0': lambda value: f'{value:.4f}',
        'median_1': lambda value: f'{value:.4f}',
        'corr': lambda value: f'{value:+.4f}',
        'mi': lambda value: f'{value:.5f}',
        'auc': lambda value: f'{value:.4f}',
        'auc_strength': lambda value: f'{value:.4f}',
        'cohens_d': lambda value: f'{value:+.4f}',
        'mannwhitney_p': lambda value: f'{value:.4g}',
    }
    print(display.to_string(index=False, formatters=formatters))


def print_categorical_table(title, table):
    print(f'\n{title}')
    display = table.sort_values('mi', ascending=False).reset_index(drop=True)
    formatters = {
        'chi2': lambda value: f'{value:.3f}',
        'p_value': lambda value: f'{value:.4g}',
        'cramers_v': lambda value: f'{value:.5f}',
        'mi': lambda value: f'{value:.5f}',
    }
    print(display.to_string(index=False, formatters=formatters))


def print_category_distributions(title, frame, target):
    print(f'\n{title}')
    for col in CATEGORICAL_FEATURES:
        contingency = pd.crosstab(frame[col], target)
        summary = pd.DataFrame(index=contingency.index)
        summary['class_0'] = contingency.get(0, 0)
        summary['class_1'] = contingency.get(1, 0)
        summary['total'] = summary['class_0'] + summary['class_1']
        summary['churn_rate'] = summary['class_1'] / summary['total']
        summary.index.name = col
        print(f'\n{col}:')
        print(summary.to_string(formatters={'churn_rate': lambda value: f'{value:.4f}'}))


row_numeric = numeric_diagnostics(row_frame, row_y, NUMERIC_FEATURES)
row_categorical = categorical_diagnostics(row_frame, row_y, CATEGORICAL_FEATURES)
print_numeric_table(
    'A. NUMERIC FEATURE DIAGNOSTICS - ROW LEVEL (250,000 rows)',
    row_numeric,
)
print_categorical_table(
    'B. CATEGORICAL FEATURE DIAGNOSTICS - ROW LEVEL (250,000 rows)',
    row_categorical,
)
print_category_distributions(
    'C. CATEGORY DISTRIBUTION BY CHURN - ROW LEVEL',
    row_frame,
    row_y,
)


def mode_value(values):
    return values.mode().iloc[0]


customer_frame = raw.groupby('Customer ID').agg({
    **{col: 'mean' for col in NUMERIC_FEATURES},
    **{col: mode_value for col in CATEGORICAL_FEATURES},
    TARGET: 'first',
})
customer_y = customer_frame[TARGET].astype(int)

print('\nD. CUSTOMER-LEVEL ROBUSTNESS CHECK (aggregated per Customer ID)')
print('  Customers:', len(customer_frame))
print('  Churn rate:', f'{customer_y.mean():.4f}')
print(
    '  Aggregation: numeric = mean, categorical = mode, '
    'target = first (constant per Customer ID).'
)

customer_numeric = numeric_diagnostics(customer_frame, customer_y, NUMERIC_FEATURES)
customer_categorical = categorical_diagnostics(
    customer_frame,
    customer_y,
    CATEGORICAL_FEATURES,
)
print_numeric_table(
    'E. NUMERIC FEATURE DIAGNOSTICS - CUSTOMER LEVEL (49,661 customers)',
    customer_numeric,
)
print_categorical_table(
    'F. CATEGORICAL FEATURE DIAGNOSTICS - CUSTOMER LEVEL (49,661 customers)',
    customer_categorical,
)
