
# Severity ranking used for sorting recommendations
SEVERITY_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}


def generate_recommendations(profile, quality, scores):
    """
    Generate prioritized rule-based recommendations.

    Parameters:
        profile: Output of profile_data().
        quality: Output of run_quality_checks().
        scores: Output of calculate_quality_score().

    Returns:
        A list of recommendation dictionaries.
        Each dictionary contains:
        - severity
        - column
        - issue
        - suggested_fix
    """

    recommendations = []

    rows = profile["rows"]
    dtypes = profile["dtypes"]
    dimension_scores = scores["dimension_scores"]

    if rows == 0:
        return recommendations

    # Helper function to add a recommendation
    def add_recommendation(
        severity, column, issue, suggested_fix, dimension
    ):
        recommendations.append({
            "severity": severity,
            "column": column,
            "issue": issue,
            "suggested_fix": suggested_fix,
            "dimension": dimension
        })

    # ------------------------------------------
    # 1. MISSING VALUES
    # ------------------------------------------

    for col, count in quality["missing_values"].items():

        if count == 0:
            continue

        percentage = count / rows * 100

        if percentage >= 30:
            severity = "High"
        elif percentage >= 10:
            severity = "Medium"
        else:
            severity = "Low"

        # Recommend fixes based on the column data type
        if count == rows:
            fix = (
                "Investigate the source of missing data. "
                "Consider dropping the column if it cannot "
                "be recovered and is not essential."
            )

        elif col in quality.get("numeric_string_columns", {}):
            fix= (
                "Verify the intended data type. If numerical, "
                "convert the column to a numeric type and "
                "consider median imputation. Otherwise, "
                "consider an appropriate categorical "
                "imputation method."
            )

        elif dtypes[col].startswith(
            ("int", "float", "uint", "Int", "Float", "UInt")
        ):
            fix = (
                "Consider median imputation or another "
                "appropriate numerical imputation method."
            )

        else:
            fix = (
                "Consider mode imputation or assigning "
                "an explicit 'Unknown' category."
            )

        if percentage >= 30 and count != rows:
            fix += (
                " Consider dropping the column if it "
                "provides little useful information."
            )

        add_recommendation(
            severity,
            col,
            f"{percentage:.2f}% missing values ({count} rows).",
            fix,
            "completeness"
        )

    # ------------------------------------------
    # 2. DUPLICATE ROWS
    # ------------------------------------------

    duplicate_count = quality["duplicates"]["count"]
    duplicate_percentage = quality["duplicates"]["percentage"]

    if duplicate_count > 0:

        if duplicate_percentage >= 20:
            severity = "High"
        elif duplicate_percentage >= 5:
            severity = "Medium"
        else:
            severity = "Low"

        add_recommendation(
            severity,
            "All columns",
            f"{duplicate_count} duplicate rows "
            f"({duplicate_percentage:.2f}%).",
            "Verify whether the duplicate records are "
            "unintentional. If so, remove them using "
            "df.drop_duplicates().",
            "uniqueness"
        )

    # ------------------------------------------
    # 3. CONSTANT COLUMNS
    # ------------------------------------------

    for col in quality["constant_columns"]:

        add_recommendation(
            "Medium",
            col,
            "Column contains only one unique non-null value.",
            "Consider removing this column from model "
            "features because it provides no variation. "
            "Retain it if required for business purposes.",
            "consistency"
        )

    # ------------------------------------------
    # 4. HIGH-CARDINALITY COLUMNS
    # ------------------------------------------

    identifier_columns = quality.get(
        "identifier_columns", {}
    )

    for col in quality["high_cardinality_columns"]:

        # Avoid duplicate identifier recommendations
        if col in identifier_columns:
            continue

        unique_count = profile["unique_counts"][col]

        add_recommendation(
            "Low",
            col,
            f"High cardinality: {unique_count} unique values.",
            "Check whether this column is an identifier. "
            "Exclude identifiers from model features or "
            "consider frequency encoding or grouping "
            "rare categories for categorical features.",
            None
        )

    # ------------------------------------------
    # 4A. POTENTIAL IDENTIFIER COLUMNS
    # ------------------------------------------

    for col, details in identifier_columns.items():

        confidence = details["confidence"]

        uniqueness = details["uniqueness_percentage"]

        evidence = " ".join(details["reasons"])

        severity = (
            "Medium" if confidence == "High" else "Low"
        )

        add_recommendation(
            severity,
            col,
            f"Potential identifier detected with "
            f"{confidence.lower()} heuristic confidence. "
            f"Uniqueness: {uniqueness:.2f}%. "
            f"Evidence: {evidence}",
            "Verify whether this column represents a "
            "record identifier. If confirmed, exclude it "
            "from machine learning features while "
            "preserving it in the original dataset. "
            "Avoid unnecessary encoding of unique "
            "identifiers, which may increase model "
            "complexity and encourage overfitting.",
            None
        )

    # ------------------------------------------
    # 5. NUMERIC OUTLIERS
    # ------------------------------------------

    for col, count in quality["numeric_outliers"].items():

        if count == 0:
            continue

        # Calculate percentage using non-null values
        non_null_count = (
            rows - quality["missing_values"][col]
        )

        if non_null_count == 0:
            continue

        percentage = count / non_null_count * 100

        if percentage >= 10:
            severity = "High"
        elif percentage >= 5:
            severity = "Medium"
        else:
            severity = "Low"

        add_recommendation(
            severity,
            col,
            f"{count} potential outliers "
            f"({percentage:.2f}%) detected using IQR.",
            "Investigate extreme values using boxplots "
            "and domain knowledge. Correct confirmed errors "
            "or consider capping or robust scaling when "
            "appropriate.",
            "validity"
        )

    # ------------------------------------------
    # 6. MIXED DATA TYPES
    # ------------------------------------------

    for col in quality["mixed_type_columns"]:

        add_recommendation(
            "High",
            col,
            "Potentially inconsistent data types detected.",
            "Determine the intended data type. Standardize "
            "the values and convert the column to the "
            "appropriate type. Review invalid values "
            "before converting them to missing values.",
            "consistency"
        )

    
    # ------------------------------------------
    # 6A. NUMERIC-AS-STRING COLUMNS
    # ------------------------------------------

    numeric_string_columns = quality.get(
        "numeric_string_columns", {}
    )

    for col, percentage in numeric_string_columns.items():

        # Avoid duplicate recommendations for mixed-type columns
        if col in quality["mixed_type_columns"]:
            continue

        add_recommendation(
            "Medium",
            col,
            f"{percentage:.2f}% of non-missing values "
            "can be converted to numbers but are stored as text.",
            "Verify the intended data type. If the column "
            "represents numerical measurements, convert it "
            "using pd.to_numeric(). Review invalid values "
            "before conversion. Preserve the string format "
            "if the column represents an identifier, ZIP code "
            "or categorical code.",
            "consistency"
        )


    # ------------------------------------------
    # 7. CLASS IMBALANCE
    # ------------------------------------------

    imbalance = quality["class_imbalance"]

    if imbalance is not None:

        target = imbalance["target_column"]
        ratio = imbalance["imbalance_ratio"]
        class_counts = imbalance["class_counts"]

        # Handle single-class target columns
        if len(class_counts) == 1:

            add_recommendation(
                "High",
                target,
                "Target contains only one observed class.",
                "Collect observations from additional "
                "classes or reconsider the selected "
                "classification target.",
                "balance"
            )

        elif len(class_counts) == 0:

            add_recommendation(
                "High",
                target,
                "Target column contains no observed labels.",
                "Recover the missing labels or select "
                "another suitable target column.",
                "balance"
            )

        elif ratio is not None and ratio > 1:

            if ratio >= 5:
                severity = "High"
            elif ratio >= 2:
                severity = "Medium"
            else:
                severity = "Low"

            add_recommendation(
                severity,
                target,
                f"Class imbalance ratio is {ratio:.2f}:1.",
                "Consider class weights, oversampling, "
                "undersampling, or collecting more minority "
                "class observations. Apply resampling only "
                "to training data to prevent data leakage.",
                "balance"
            )

    # ------------------------------------------
    # 8. SORT RECOMMENDATIONS
    # ------------------------------------------
    # Primary priority: High -> Medium -> Low
    # Secondary priority: Lowest dimension score first

    def priority(item):

        dimension = item["dimension"]
        score = dimension_scores.get(dimension)

        if score is None:
            score = 1.0

        return (
            SEVERITY_ORDER[item["severity"]],
            score
        )

    recommendations.sort(key=priority)

    # Remove internal dimension field from final output
    for item in recommendations:
        item.pop("dimension")

    return recommendations
