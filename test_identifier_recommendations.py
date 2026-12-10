
import pandas as pd

from profiler import profile_data
from quality_checks import run_quality_checks
from scoring import calculate_quality_score
from recommender import generate_recommendations


# ==========================================
# CREATE TEST DATASET
# ==========================================

df = pd.DataFrame({

    "customerID": [
        f"CUST-{i:04d}" for i in range(100)
    ],

    "Employee_ID": list(range(100)),

    "Email": [
        f"user{i}@example.com" for i in range(100)
    ],

    "Salary": [
        30000 + i * 500 for i in range(100)
    ],

    "ProductCode": [
        f"PRODUCT-{i:04d}" for i in range(100)
    ],

    "Churn": ["Yes", "No"] * 50
})

original = df.copy(deep=True)


# ==========================================
# RUN ANALYSIS
# ==========================================

profile = profile_data(df)

quality = run_quality_checks(
    df,
    target_column="Churn"
)

scores = calculate_quality_score(
    profile,
    quality
)

recommendations = generate_recommendations(
    profile,
    quality,
    scores
)


# ==========================================
# DISPLAY RECOMMENDATIONS
# ==========================================

print("All recommendations:\n")

for item in recommendations:

    print(item)
    print()


# ==========================================
# TEST 1: IDENTIFIER RECOMMENDATIONS
# ==========================================

identifier_recommendations = [
    item for item in recommendations
    if "Potential identifier detected" in item["issue"]
]

detected_columns = {
    item["column"]
    for item in identifier_recommendations
}

assert detected_columns == {
    "customerID",
    "Employee_ID",
    "Email"
}

assert len(identifier_recommendations) == 3

print("Identifier recommendation test passed!")


# ==========================================
# TEST 2: SEVERITY
# ==========================================

for item in identifier_recommendations:

    assert item["severity"] == "Medium"

print("Severity assignment test passed!")


# ==========================================
# TEST 3: DUPLICATE PREVENTION
# ==========================================

for col in detected_columns:

    matches = [
        item for item in recommendations
        if item["column"] == col
        and "High cardinality:" in item["issue"]
    ]

    assert len(matches) == 0

print("Duplicate recommendation prevention test passed!")


# ==========================================
# TEST 4: HIGH CARDINALITY PRESERVATION
# ==========================================

cardinality_matches = [
    item for item in recommendations
    if item["column"] == "ProductCode"
    and "High cardinality:" in item["issue"]
]

assert len(cardinality_matches) == 1

assert cardinality_matches[0]["severity"] == "Low"

print("High-cardinality recommendation test passed!")


# ==========================================
# TEST 5: QUALITY SCORE PRESERVATION
# ==========================================

quality_without_identifiers = quality.copy()

quality_without_identifiers.pop(
    "identifier_columns",
    None
)

scores_without_identifiers = calculate_quality_score(
    profile,
    quality_without_identifiers
)

assert scores == scores_without_identifiers

print("Quality score preservation test passed!")


# ==========================================
# TEST 6: DATASET PRESERVATION
# ==========================================

pd.testing.assert_frame_equal(
    df,
    original
)

print("Original dataset preservation test passed!")


print("\nAll tests passed!")
