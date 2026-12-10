
import pandas as pd
from quality_checks import run_quality_checks

# Create a sample dataset
df = pd.DataFrame({
    "TotalCharges": ["29.85", "1889.50", "108.15", None],
    "customerID": ["001-A", "002-B", "003-C", "004-D"],
    "Churn": ["Yes", "No", "No", "Yes"],
    "MonthlyCharges": [29.85, 56.95, 53.85, 42.30]
})

# Run quality checks
results = run_quality_checks(
    df, target_column="Churn"
)

# Display numeric string columns
print("Numeric string columns:")
print(results["numeric_string_columns"])

# Verify the result
assert results["numeric_string_columns"] == {
    "TotalCharges": 100.0
}

print("Test passed!")
