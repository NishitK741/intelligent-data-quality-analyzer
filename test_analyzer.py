
import pandas as pd

from profiler import profile_data
from quality_checks import run_quality_checks


# Create a sample dataset with intentional quality issues
df = pd.DataFrame({
    "Name": [
        "John", "Alex", "Sarah", "David",
        "Emma", "Mike", "Lisa", "John"
    ],

    "Age": [
        25, 30, None, 28,
        27, 29, 150, 25
    ],

    "Salary": [
        50000, 60000, 55000, None,
        52000, 58000, 500000, 50000
    ],

    "Country": ["USA"] * 8,

    "Experience": [
        2, 5, "Unknown", 3,
        4, 6, 7, 2
    ],

    "Email": [
        "a@test.com", "b@test.com",
        "c@test.com", "d@test.com",
        "e@test.com", "f@test.com",
        "g@test.com", "a@test.com"
    ],

    "Target": [
        "Yes", "Yes", "Yes", "Yes",
        "No", "Yes", "Yes", "Yes"
    ]
})


# Run the profiler
profile = profile_data(df)

# Run the quality checks
quality = run_quality_checks(
    df,
    target_column="Target"
)


# Test profiler results
assert profile["rows"] == 8
assert profile["columns"] == 7
assert profile["missing_percentage"]["Age"] == 12.5
assert profile["unique_counts"]["Country"] == 1

# Test quality check results
assert quality["missing_values"]["Age"] == 1
assert quality["missing_values"]["Salary"] == 1

assert quality["duplicates"]["count"] == 1
assert quality["duplicates"]["percentage"] == 12.5

assert "Country" in quality["constant_columns"]

assert quality["numeric_outliers"]["Age"] == 1
assert quality["numeric_outliers"]["Salary"] == 1

assert "Experience" in quality["mixed_type_columns"]

assert quality["class_imbalance"]["imbalance_ratio"] == 7.0

# Test high cardinality with a lower threshold
quality_custom = run_quality_checks(
    df,
    cardinality_threshold=0.8
)

assert "Email" in quality_custom["high_cardinality_columns"]

from scoring import calculate_quality_score


# Calculate the data quality score
result = calculate_quality_score(profile, quality)

# Test the overall score
assert 0 <= result["overall_score"] <= 100

# Test individual dimension scores
assert result["dimension_scores"]["completeness"] == 0.9643
assert result["dimension_scores"]["uniqueness"] == 0.875
assert result["dimension_scores"]["consistency"] == 0.7143
assert result["dimension_scores"]["validity"] == 0.8571
assert result["dimension_scores"]["balance"] == 0.1429

# Test overall score and label
assert result["overall_score"] == 76.19
assert result["label"] == "Medium"

# Test scoring without a target column
quality_no_target = run_quality_checks(df)

result_no_target = calculate_quality_score(
    profile, quality_no_target
)

assert result_no_target["dimension_scores"]["balance"] is None
assert result_no_target["overall_score"] == 88.57
assert result_no_target["label"] == "High"

from recommender import generate_recommendations


# Generate recommendations using existing results
recommendations = generate_recommendations(
    profile,
    quality,
    result
)

# Verify that recommendations are returned
assert isinstance(recommendations, list)
assert len(recommendations) == 8

# Verify the structure of each recommendation
for item in recommendations:

    assert "severity" in item
    assert "column" in item
    assert "issue" in item
    assert "suggested_fix" in item

    assert item["severity"] in [
        "High", "Medium", "Low"
    ]

# Verify severity sorting
severity_order = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}

priorities = [
    severity_order[item["severity"]]
    for item in recommendations
]

assert priorities == sorted(priorities)

# Verify specific recommendations
assert any(
    item["column"] == "Experience"
    and item["severity"] == "High"
    for item in recommendations
)

assert any(
    item["column"] == "Target"
    and item["severity"] == "High"
    for item in recommendations
)

assert any(
    item["column"] == "Country"
    and item["severity"] == "Medium"
    for item in recommendations
)


import json

from llm_advisor import build_summary, get_advice


# Build the summary using existing analysis results
summary = build_summary(
    profile,
    quality,
    result,
    ml_results=None
)

# Verify that the summary is valid JSON
assert isinstance(summary, str)

summary_data = json.loads(summary)

assert summary_data["dataset"]["rows"] == 8
assert summary_data["dataset"]["columns"] == 7

assert (
    summary_data["quality_scores"]["overall_score"]
    == result["overall_score"]
)

assert summary_data["ml_results"] is None

# Verify that raw dataset values are not included
assert "John" not in summary
assert "a@test.com" not in summary

# Verify that actual target labels are excluded
imbalance = summary_data[
    "quality_checks"
]["class_imbalance"]

assert imbalance["class_counts"] == [7, 1]


# Test the fallback without an API key
advice = get_advice(
    summary,
    api_key=None
)

assert isinstance(advice, str)
assert len(advice) > 0

assert "No API key provided" in advice
assert "## Dataset Summary" in advice
assert "## Top 3 Risks" in advice
assert "## Prioritized Fix List" in advice


# Test the fallback with an empty API key
empty_key_advice = get_advice(
    summary,
    api_key=""
)

assert "No API key provided" in empty_key_advice
import os

api_key = os.getenv("GEMINI_API_KEY")

advice = get_advice(summary, api_key)

print(advice)