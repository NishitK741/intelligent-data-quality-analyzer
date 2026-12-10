
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris

from cleaner import clean_data, compare_before_after


# ------------------------------------------
# TEST 1: TRAINING-ONLY IMPUTATION
# ------------------------------------------

sample = pd.DataFrame({
    "Amount": [10.0, 20.0, np.nan, 1000.0],
    "Category": ["A", "B", None, "B"],
    "Constant": [1, 1, 1, 1],
    "Target": [0, 1, 0, 1]
})

original = sample.copy(deep=True)

cleaned, log = clean_data(
    sample,
    target_col="Target",
    train_idx=[0, 1, 2],
    preserve_idx=[3]
)

# Training median is 15, not 20.
assert cleaned.loc[2, "Amount"] == 15

assert cleaned.loc[2, "Category"] == "A"

assert "Constant" not in cleaned.columns

assert cleaned.loc[3, "Amount"] == 1000

assert cleaned["Target"].equals(sample["Target"])

pd.testing.assert_frame_equal(sample, original)

print("Training-only imputation test passed!")


# ------------------------------------------
# TEST 2: DUPLICATE REMOVAL
# ------------------------------------------

duplicate_sample = pd.DataFrame({
    "Feature": [10, 10, 20, 30],
    "Target": [0, 0, 1, 1]
})

cleaned, log = clean_data(
    duplicate_sample,
    target_col="Target",
    train_idx=[0, 1, 2],
    preserve_idx=[3]
)

assert len(cleaned) == 3
assert 3 in cleaned.index

print("Duplicate removal test passed!")


# ------------------------------------------
# TEST 3: NUMERIC STRING CONVERSION
# ------------------------------------------

numeric_sample = pd.DataFrame({
    "Amount": ["10.0", "20.0", None, "40.0"],
    "Target": [0, 1, 0, 1]
})

cleaned, log = clean_data(
    numeric_sample,
    target_col="Target",
    train_idx=[0, 1, 2],
    numeric_columns=["Amount"]
)

assert pd.api.types.is_numeric_dtype(cleaned["Amount"])
assert cleaned.loc[2, "Amount"] == 15

print("Numeric conversion test passed!")


# ------------------------------------------
# TEST 4: BEFORE VS AFTER COMPARISON
# ------------------------------------------

iris = load_iris(as_frame=True)

df = iris.frame.copy()

# Introduce controlled quality problems.
df.loc[0:14, "sepal length (cm)"] = np.nan

df["Constant"] = 1

df = pd.concat(
    [df, df.iloc[20:30]],
    ignore_index=True
)

original = df.copy(deep=True)

result = compare_before_after(
    df,
    target_col="target",
    cap_outliers=False
)

assert result["evaluation"]["same_test_split"]

assert (
    result["before"]["ml_results"]["test_rows"]
    == result["after"]["ml_results"]["test_rows"]
)

assert result["after"]["quality_score"] > (
    result["before"]["quality_score"]
)

assert "Constant" not in result["cleaned_data"].columns

pd.testing.assert_frame_equal(df, original)

print("\nBefore cleaning:")
print(result["before"]["quality_score"])

print("\nAfter cleaning:")
print(result["after"]["quality_score"])

print("\nQuality improvement:")
print(result["improvement"]["quality_score"])

print("\nCleaning log:")

for action in result["cleaning_log"]:
    print(action)

print("\nModel comparison:")

for model, comparison in result["model_comparison"].items():

    print(f"\n{model}")

    print("Before:", comparison["before"])
    print("After:", comparison["after"])
    print("Improvement:", comparison["improvement"])
    print("Before CV:", comparison["before_cv"])
    print("After CV:", comparison["after_cv"])

    assert comparison["before_cv"] is not None
    assert comparison["after_cv"] is not None

print("\nAll tests passed!")
