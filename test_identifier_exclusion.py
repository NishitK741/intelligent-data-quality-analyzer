import pandas as pd
from sklearn.datasets import load_iris, load_diabetes
from ml_baseline import run_ml_baseline, prepare_evaluation_data, prepare_features

for dataset, problem in [(load_iris(), 'classification'), (load_diabetes(), 'regression')]:
    df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    df['Record_ID'] = [f'ID-{i}' for i in range(len(df))]
    df['target'] = dataset.target
    original = df.copy(deep=True)
    data, train_idx, test_idx, _, _ = prepare_evaluation_data(df, 'target', problem)
    kwargs = dict(problem_type=problem, train_idx=train_idx, test_idx=test_idx)
    before = run_ml_baseline(data, 'target', **kwargs)
    after = run_ml_baseline(data, 'target', excluded_columns=['Record_ID'], **kwargs)
    assert before['features_used'] - after['features_used'] == 1
    assert after['excluded_columns'] == ['Record_ID']
    assert before['train_rows'] == after['train_rows']
    assert before['test_rows'] == after['test_rows']
    X_train, X_test, *_ = prepare_features(data.loc[train_idx], data.loc[test_idx], 'target', ['Record_ID'])
    assert 'Record_ID' not in X_train and 'Record_ID' not in X_test
    for name, result in after['models'].items():
        assert result['cross_validation'] is not None
        print(name, 'before:', before['models'][name]['test_metrics'])
        print(name, 'after:', result['test_metrics'])
    pd.testing.assert_frame_equal(df, original)
    pd.testing.assert_frame_equal(data, original)
    print(problem, 'exclusion test passed!')

for invalid in [['target'], ['UnknownColumn'], [c for c in df.columns if c != 'target']]:
    try:
        run_ml_baseline(df, 'target', excluded_columns=invalid)
    except ValueError as exc:
        print('Validation passed:', exc)
    else:
        raise AssertionError(f'Expected ValueError for {invalid}')
print('All tests passed!')
