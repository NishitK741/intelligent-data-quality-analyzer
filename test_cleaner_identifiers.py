import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from cleaner import clean_data, compare_before_after
from ml_baseline import prepare_evaluation_data, run_ml_baseline

iris = load_iris(as_frame=True)
df = iris.frame.copy()
df['Record_ID'] = [f'{i:05d}' for i in range(len(df))]
df.loc[0, 'Record_ID'] = None
df['Constant_ID'] = '00001'
df['Numeric_ID'] = np.arange(len(df), dtype=float)
df.loc[1, 'Numeric_ID'] = 1000000
df.loc[2, 'Numeric_ID'] = np.nan
original = df.copy(deep=True)
excluded = ['Record_ID', 'Constant_ID', 'Numeric_ID']
cleaned, log = clean_data(df, 'target', cap_outliers=True,
                          numeric_columns=['Record_ID'], excluded_columns=excluded)
pd.testing.assert_frame_equal(cleaned[excluded], df.loc[cleaned.index, excluded])
print('Identifier value and dtype preservation passed!')
data, train, test, kind, _ = prepare_evaluation_data(df, 'target')
options = {'excluded_columns': excluded, 'cap_outliers': True}
result = run_ml_baseline(data, 'target', problem_type=kind, train_idx=train,
                         test_idx=test, cleaning_options=options, excluded_columns=excluded)
assert result['excluded_columns'] == excluded
assert result['features_used'] == 4
assert result['test_rows'] == len(test)
assert all(m['cross_validation'] is not None for m in result['models'].values())
print('ML exclusion with fold-specific cleaning passed!')
for bad in [['target'], ['UnknownColumn']]:
    try:
        clean_data(df, 'target', excluded_columns=bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid exclusion accepted')
print('Exclusion validation passed!')
pd.testing.assert_frame_equal(df, original)
print('Original dataset preservation passed!')

if __name__ == '__main__':
    import importlib.util
    if all(importlib.util.find_spec(m) is not None for m in ['profiler', 'quality_checks', 'scoring']):
        comparison = compare_before_after(df, 'target', excluded_columns=excluded, cap_outliers=True)
        assert comparison['excluded_columns'] == excluded
        assert comparison['before']['ml_results']['excluded_columns'] == []
        assert comparison['after']['ml_results']['excluded_columns'] == excluded
        assert comparison['after']['ml_results']['features_used'] == 4
        assert comparison['evaluation']['same_test_split']
        exported = comparison['cleaned_data']
        pd.testing.assert_frame_equal(exported[excluded], df.loc[exported.index, excluded])
        assert sum(x['action'] == 'Exclude from ML' for x in comparison['cleaning_log']) == len(excluded)
        print('Before vs After integration passed!')
        print('All tests passed!')
    else:
        print('Before vs After integration skipped: project modules unavailable.')
