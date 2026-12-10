
# Weights assigned to each data quality dimension
WEIGHTS = {
    "completeness": 5,
    "uniqueness": 2,
    "consistency": 2,
    "validity": 1,
    "balance": 2
}


def clamp(value):
    """Keep a sub-score between 0 and 1."""

    return max(0.0, min(1.0, float(value)))


def calculate_quality_score(
        profile, quality, confirmed_numeric_strings=None
        ):
    """
    Calculate the overall data quality score.

    Parameters:
        profile: Dictionary returned by profile_data().
        quality: Dictionary returned by run_quality_checks().

    Returns:
        Dictionary containing:
        - overall_score: Score between 0 and 100
        - dimension_scores: Individual scores between 0 and 1
        - label: High, Medium, or Low
    """

    rows = profile["rows"]
    columns = profile["columns"]

    # An empty dataset cannot be meaningfully evaluated
    if rows == 0 or columns == 0:
        raise ValueError("Cannot score an empty dataset.")

    total_cells = rows * columns

    # ------------------------------------------
    # 1. COMPLETENESS
    # ------------------------------------------
    # Formula:
    # C = 1 - (total missing cells / total cells)

    total_missing = sum(
        quality["missing_values"].values()
    )

    completeness = clamp(
        1 - total_missing / total_cells
    )

    # ------------------------------------------
    # 2. UNIQUENESS
    # ------------------------------------------
    # Formula:
    # U = 1 - (duplicate rows / total rows)

    duplicate_count = quality["duplicates"]["count"]

    uniqueness = clamp(
        1 - duplicate_count / rows
    )

    # ------------------------------------------
    # 3. CONSISTENCY
    # ------------------------------------------
    # Formula:
    # S = 1 - (inconsistent columns / total columns)
    #
    #Consider constant columns, mixed-type columns
    #and confirmed numeric-as-string columns.

    #use sets to prevent double penalization

    #Retrieve detected numeric-string cadidates
    numeric_string_candidates=set(
        quality.get("numeric_string_columns",{})
    )

    #only penalize confirmed numeric-string issues
    confirmed_columns=set(
        confirmed_numeric_strings or []
    )
    #Ensure confirmed clumns were actually detected
    confirmed_columns=(
        confirmed_columns & numeric_string_candidates
    )

    #Combine all inconsisten columns

    inconsistent_columns = (
        set(quality["constant_columns"]) |
        set(quality["mixed_type_columns"]) |
        confirmed_columns
    )

    consistency = clamp(
        1 - len(inconsistent_columns) / columns
    )

    # ------------------------------------------
    # 4. VALIDITY
    # ------------------------------------------
    # Formula:
    # V = 1 - (total outliers / non-null numeric cells)
    #
    # Only numeric cells are considered because
    # the IQR method applies to numeric columns.

    numeric_outliers = quality["numeric_outliers"]

    total_outliers = sum(numeric_outliers.values())

    total_numeric_cells = sum(
        rows - quality["missing_values"][col]
        for col in numeric_outliers
    )

    if total_numeric_cells > 0:
        validity = clamp(
            1 - total_outliers / total_numeric_cells
        )
    else:
        # Validity is not applicable
        validity = None

    # ------------------------------------------
    # 5. BALANCE
    # ------------------------------------------
    # Imbalance ratio = majority / minority
    #
    # Formula:
    # B = minority / majority
    # B = 1 / imbalance_ratio
    #
    # Perfectly balanced classes receive 1.0.

    imbalance = quality["class_imbalance"]

    balance = None

    if imbalance is not None:

        ratio = imbalance["imbalance_ratio"]
        class_counts = imbalance["class_counts"]

        if ratio is not None and ratio >= 1:
            # Use the original counts to avoid rounding errors
            balance = clamp(
                min(class_counts.values()) /
                max(class_counts.values())
            )

        elif len(class_counts) == 1:
            # A target with only one observed class
            # receives a balance score of zero.
            balance = 0.0

    # ------------------------------------------
    # STORE INDIVIDUAL DIMENSION SCORES
    # ------------------------------------------

    dimension_scores = {
        "completeness": completeness,
        "uniqueness": uniqueness,
        "consistency": consistency,
        "validity": validity,
        "balance": balance
    }

    # ------------------------------------------
    # CALCULATE OVERALL WEIGHTED SCORE
    # ------------------------------------------
    # Formula:
    #
    # DQ = [sum(weight_i * score_i) /
    #       sum(applicable weights)] * 100
    #
    # When all dimensions are applicable:
    #
    # DQ = ((5*C + 2*U + 2*S + 1*V + 2*B)
    #       / 12) * 100
    #
    # Dimensions with a score of None are excluded
    # so that unavailable checks do not unfairly
    # penalize the dataset.

    weighted_sum = 0.0
    total_weight = 0

    for dimension, score in dimension_scores.items():

        if score is not None:

            weight = WEIGHTS[dimension]

            weighted_sum += weight * score
            total_weight += weight

    overall_score = round(
        clamp(weighted_sum / total_weight) * 100, 2
    )

    # ------------------------------------------
    # ASSIGN QUALITY LABEL
    # ------------------------------------------

    if overall_score >= 80:
        label = "High"

    elif overall_score >= 60:
        label = "Medium"

    else:
        label = "Low"

    # Return results without printing
    return {
        "overall_score": overall_score,

        "dimension_scores": {
            dimension: round(score, 4)
            if score is not None else None

            for dimension, score
            in dimension_scores.items()
        },

        "label": label
    }
