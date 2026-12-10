
import pandas as pd

from profiler import profile_data
from quality_checks import run_quality_checks
from scoring import calculate_quality_score
from recommender import generate_recommendations


# Create a sample dataset
df = pd.DataFrame({
    "TotalCharges": ["29.85", "1889.50", "108.15", None],
    "MonthlyCharges": [29.85, 56.95, 53.85, 42.30],
    "Churn": ["Yes", "No", "No", "Yes"]
})

# Run the analysis
profile = profile_data(df)

quality = run_quality_checks(
    df, target_column="Churn"
)

scores = calculate_quality_score(profile, quality)

recommendations = generate_recommendations(
    profile, quality, scores
)

# Find numeric-string recommendations
numeric_recommendations = [
    item for item in recommendations
    if item["column"] == "TotalCharges"
    and "stored as text" in item["issue"]
]

# Verify that exactly one recommendation exists
assert len(numeric_recommendations) == 1

# Verify severity
assert numeric_recommendations[0]["severity"] == "Medium"

# Display the recommendation
for item in numeric_recommendations:

    print("Column:", item["column"])
    print("Severity:", item["severity"])
    print("Issue:", item["issue"])
    print("Suggested fix:", item["suggested_fix"])


# Test missing value recommendation
missing_recommendations = [
    item for item in recommendations
    if item["column"] == "TotalCharges"
    and "% missing values (" in item["issue"]
]

print("\nAll recommendations:")

for item in recommendations:
    print(item)


assert len(missing_recommendations) == 1
assert len(missing_recommendations) == 1
assert "median imputation" in (
    missing_recommendations[0]["suggested_fix"]
)

# Test duplicate recommendation prevention
quality["mixed_type_columns"].append("TotalCharges")

recommendations = generate_recommendations(
    profile, quality, scores
)

assert not any(
    item["column"] == "TotalCharges"
    and "stored as text" in item["issue"]
    for item in recommendations
)

print("\nAll tests passed!")
