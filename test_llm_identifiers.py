import json
from llm_advisor import build_summary, fallback_advice

profile = {
    'rows': 100, 'columns': 2, 'memory_usage': 1600,
    'dtypes': {'customerID': 'object', 'Churn': 'object'},
    'missing_percentage': {'customerID': 0, 'Churn': 0},
    'unique_counts': {'customerID': 100, 'Churn': 2}
}
checks = {
    'missing_values': {'customerID': 0, 'Churn': 0},
    'duplicates': {'count': 0, 'percentage': 0},
    'constant_columns': [], 'high_cardinality_columns': ['customerID'],
    'numeric_outliers': {}, 'mixed_type_columns': [],
    'class_imbalance': None,
    'identifier_columns': {'customerID': {
        'unique_count': 100, 'non_null_count': 100,
        'uniqueness_percentage': 100.0, 'dtype': 'object',
        'confidence': 'High', 'reasons': ['Column name suggests an identifier.']
    }}
}
scores = {'overall_score': 100, 'label': 'High', 'dimension_scores': {}}
ml = {
    'problem_type': 'classification', 'target_column': 'Churn',
    'rows_used': 100, 'sampled': False, 'train_rows': 70, 'test_rows': 30,
    'best_model': 'Logistic Regression', 'features_used': 1,
    'excluded_columns': ['customerID'], 'cv_folds': 5,
    'models': {'Logistic Regression': {
        'train_metrics': {'f1_macro': .8}, 'test_metrics': {'f1_macro': .79},
        'gap_metric': 'f1_macro', 'train_test_gap': .01, 'overfitting': False,
        'cross_validation': {'f1_macro': {'mean': .78, 'std': .02}}
    }}
}
raw = json.loads(build_summary(profile, checks, scores))
assert raw['identifier_status']['customerID']['user_confirmed'] is False
assert raw['identifier_status']['customerID']['excluded_from_evaluated_ml'] is None
print('Unconfirmed identifier test passed!')
confirmed = json.loads(build_summary(profile, checks, scores, confirmed_identifiers=['customerID']))
assert confirmed['identifier_status']['customerID']['user_confirmed'] is True
assert any('User-confirmed identifier' in x['issue'] for x in confirmed['recommendations'])
print('Confirmed identifier test passed!')
summary = build_summary(profile, checks, scores, ml, ['customerID'])
data = json.loads(summary)
assert data['identifier_status']['customerID']['excluded_from_evaluated_ml'] is True
assert not any('Potential identifier detected' in x['issue'] for x in data['recommendations'])
print('Completed exclusion test passed!')
assert data['ml_results']['models']['Logistic Regression']['cross_validation']['f1_macro']['mean'] == .78
print('Cross-validation summary test passed!')
advice = fallback_advice(summary)
assert 'Completed ML exclusions' in advice and 'customerID' in advice
assert 'Verify whether this column represents' not in advice
print('Fallback advisor test passed!')
assert raw['quality_scores'] == data['quality_scores']
print('Quality score preservation test passed!')
print('All tests passed!')
