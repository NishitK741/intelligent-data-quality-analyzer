
import pandas as pd

from sklearn.datasets import (
    make_classification,
    make_regression
)

from ml_baseline import run_ml_baseline


# ------------------------------------------
# TEST 1: CLASSIFICATION
# ------------------------------------------

X, y = make_classification(
    n_samples=1000,
    n_features=5,
    n_informative=3,
    weights=[0.8, 0.2],
    random_state=42
)

df_classification = pd.DataFrame(
    X,
    columns=["A", "B", "C", "D", "E"]
)

df_classification["Target"] = y

# Add missing numerical values
df_classification.loc[0:20, "A"] = None

# Add a categorical feature
df_classification["Category"] = [
    "Group A" if i % 2 == 0 else "Group B"
    for i in range(len(df_classification))
]

# Add missing categorical values
df_classification.loc[0:10, "Category"] = None

classification_result = run_ml_baseline(
    df_classification,
    target_column="Target"
)

# Verify classification results
assert classification_result["problem_type"] == "classification"

assert classification_result["train_rows"] == 700
assert classification_result["test_rows"] == 300

assert classification_result["stratified"] is True

assert classification_result[
    "class_imbalance"
]["is_imbalanced"]

assert len(classification_result["models"]) == 2

for model in classification_result["models"].values():

    assert "accuracy" in model["test_metrics"]
    assert "precision_macro" in model["test_metrics"]
    assert "recall_macro" in model["test_metrics"]
    assert "f1_macro" in model["test_metrics"]

    assert 0 <= model["test_metrics"]["f1_macro"] <= 1

    assert "train_test_gap" in model
    assert "overfitting" in model


# ------------------------------------------
# TEST 2: REGRESSION
# ------------------------------------------

X, y = make_regression(
    n_samples=1000,
    n_features=5,
    noise=15,
    random_state=42
)

df_regression = pd.DataFrame(
    X,
    columns=["A", "B", "C", "D", "E"]
)

df_regression["Target"] = y

regression_result = run_ml_baseline(
    df_regression,
    target_column="Target"
)

# Verify regression results
assert regression_result["problem_type"] == "regression"

assert regression_result["train_rows"] == 700
assert regression_result["test_rows"] == 300

assert regression_result["class_imbalance"] is None
assert regression_result["stratified"] is False

assert len(regression_result["models"]) == 2

for model in regression_result["models"].values():

    assert "r2" in model["test_metrics"]
    assert "mae" in model["test_metrics"]
    assert "rmse" in model["test_metrics"]

    assert model["test_metrics"]["mae"] >= 0
    assert model["test_metrics"]["rmse"] >= 0


# ------------------------------------------
# TEST 3: SAMPLING
# ------------------------------------------

# Use a smaller sampling limit to test the
# sampling logic without training on 100k rows.

sampling_result = run_ml_baseline(
    df_classification,
    target_column="Target",
    max_rows=500
)

assert sampling_result["sampled"] is True
assert sampling_result["original_rows"] == 1000
assert sampling_result["rows_used"] == 500
assert sampling_result["train_rows"] == 350
assert sampling_result["test_rows"] == 150
from pprint import pprint

pprint(classification_result)
pprint(regression_result)