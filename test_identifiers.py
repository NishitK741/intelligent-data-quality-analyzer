
import pandas as pd

from quality_checks import (
    check_identifier_columns,
    run_quality_checks
)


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

    "TotalCharges": [
        100.50 + i * 10 for i in range(100)
    ],

    "ZIP_Code": [
        str(48000 + i) for i in range(100)
    ],

    "Repeated_ID": [
        i % 5 for i in range(100)
    ],

    "Churn": ["Yes", "No"] * 50
})


original = df.copy(deep=True)


# ==========================================
# TEST 1: IDENTIFIER DETECTION
# ==========================================

identifiers = check_identifier_columns(
    df,
    target_column="Churn"
)

print("Detected identifiers:\n")

for col, details in identifiers.items():

    print(f"Column: {col}")

    print(
        "Uniqueness:",
        details["uniqueness_percentage"]
    )

    print("Confidence:", details["confidence"])

    print("Reasons:", details["reasons"])

    print()


assert "customerID" in identifiers
assert "Employee_ID" in identifiers
assert "Email" in identifiers

print("Identifier detection test passed!")


# ==========================================
# TEST 2: FALSE POSITIVE PREVENTION
# ==========================================

assert "Salary" not in identifiers
assert "TotalCharges" not in identifiers
assert "ZIP_Code" not in identifiers
assert "Repeated_ID" not in identifiers

print("False positive prevention test passed!")


# ==========================================
# TEST 3: TARGET PROTECTION
# ==========================================

target_test = check_identifier_columns(
    df,
    target_column="customerID"
)

assert "customerID" not in target_test

print("Target protection test passed!")


# ==========================================
# TEST 4: QUALITY CHECK INTEGRATION
# ==========================================

quality = run_quality_checks(
    df,
    target_column="Churn"
)

assert "identifier_columns" in quality

assert quality["identifier_columns"] == identifiers

print("Quality check integration test passed!")


# ==========================================
# TEST 5: ORIGINAL DATASET PRESERVATION
# ==========================================

pd.testing.assert_frame_equal(
    df,
    original
)

print("Original dataset preservation test passed!")


# ==========================================
# TEST 6: SMALL DATASET PROTECTION
# ==========================================

small_df = df.head(5)

small_result = check_identifier_columns(
    small_df
)

assert small_result == {}

print("Small dataset protection test passed!")


print("\nAll tests passed!")
