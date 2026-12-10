
import pandas as pd

from profiler import profile_data
from quality_checks import run_quality_checks
from scoring import calculate_quality_score

# Sample dataset
df = pd.DataFrame({
    "TotalCharges": ["29.85", "1889.50", "108.15", "50.25"],
    "MonthlyCharges": [29.85, 56.95, 53.85, 42.30],
    "Churn": ["Yes", "No", "No", "Yes"]
})

profile = profile_data(df)

quality = run_quality_checks(
    df, target_column="Churn"
)

# Score without confirming the inconsistency
before = calculate_quality_score(
    profile, quality
)

# Score after confirming the inconsistency
after = calculate_quality_score(
    profile,
    quality,
    confirmed_numeric_strings=["TotalCharges"]
)

print("Before confirmation:", before["overall_score"])
print("After confirmation:", after["overall_score"])

print(
    "Consistency before:",
    before["dimension_scores"]["consistency"]
)

print(
    "Consistency after:",
    after["dimension_scores"]["consistency"]
)

# Verify that the confirmed issue reduces the score
assert after["overall_score"] < before["overall_score"]

assert before["dimension_scores"]["consistency"] == 1.0

assert after["dimension_scores"]["consistency"] == 0.6667

print("Test passed!")
