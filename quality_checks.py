
import pandas as pd
import re


def check_missing_values(df):
    """Return missing value counts per column."""

    return df.isnull().sum().to_dict()


def check_duplicates(df):
    """Return duplicate row count and percentage."""

    count = int(df.duplicated().sum())

    percentage = (
        count / len(df) * 100 if len(df) > 0 else 0
    )

    return {
        "count": count,
        "percentage": round(percentage, 2)
    }


def check_constant_columns(df):
    """Identify columns with exactly one unique non-null value."""

    return [
        col for col in df.columns
        if df[col].nunique() == 1
    ]


def check_high_cardinality(df, threshold=0.9):
    """
    Identify categorical columns with a high proportion
    of unique values.
    """

    high_cardinality = []

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in categorical_columns:

        non_null_count = df[col].count()

        if non_null_count == 0:
            continue

        unique_ratio = (
            df[col].nunique() / non_null_count
        )

        if unique_ratio >= threshold:
            high_cardinality.append(col)

    return high_cardinality


def check_outliers(df):
    """
    Detect numeric outliers using the IQR method.
    Return the outlier count for each numeric column.
    """

    outliers = {}

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    for col in numeric_columns:

        # Remove missing values before calculation
        values = df[col].dropna()

        # Skip empty, constant and binary columns
        if values.empty or values.nunique() <= 2:
            outliers[col] = 0
            continue

        # Calculate quartiles
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        # Interquartile range
        iqr = q3 - q1

        # Calculate outlier boundaries
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        # Count values outside the boundaries
        count = (
            (values < lower_bound) |
            (values > upper_bound)
        ).sum()

        outliers[col] = int(count)

    return outliers


def check_mixed_types(df):
    """
    Identify columns containing different Python types
    or a mixture of numeric and non-numeric strings.
    """

    mixed_columns = []

    for col in df.columns:

        values = df[col].dropna()

        if values.empty:
            continue

        # Check actual Python data types
        types = values.map(type).nunique()

        if types > 1:
            mixed_columns.append(col)
            continue

        # CSV imports may convert mixed values to strings
        if pd.api.types.is_string_dtype(values):

            converted = pd.to_numeric(
                values, errors="coerce"
            )

            numeric_count = converted.notna().sum()

            if 0 < numeric_count < len(values):
                mixed_columns.append(col)

    return mixed_columns


def check_numeric_strings(df, threshold=0.95):
    """
    Identify string columns that contain mostly
    numeric values.

    Return a dictionary containing the column names
    and their numeric conversion percentages.
    """

    numeric_string_columns = {}

    # Select columns stored as text or categories
    text_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in text_columns:

        # Remove missing values
        values = df[col].dropna()

        if values.empty:
            continue

        # Attempt numeric conversion without modifying the data
        converted = pd.to_numeric(
            values, errors="coerce"
        )

        # Calculate the proportion of convertible values
        numeric_ratio = converted.notna().sum() / len(values)

        # Flag columns with at least 95% numeric values
        if numeric_ratio >= threshold:

            numeric_string_columns[col] = round(
                float(numeric_ratio * 100), 2
            )

    return numeric_string_columns


def check_identifier_columns(
    df,
    target_column=None,
    uniqueness_threshold=0.95,
    min_samples=10
):
    """
    Detect potential identifier columns using column names,
    uniqueness ratios and data types.

    Returns a dictionary of identifier candidates with
    supporting evidence.

    Does not modify the dataset.
    """

    if not 0 <= uniqueness_threshold <= 1:
        raise ValueError(
            "Uniqueness threshold must be between 0 and 1."
        )

    if min_samples < 1:
        raise ValueError(
            "Minimum samples must be at least 1."
        )

    identifier_columns = {}

    identifier_keywords = {
        "id",
        "identifier",
        "uuid",
        "guid",
        "email",
        "username",
        "ssn",
        "vin",
        "serial"
    }

    protected_keywords = {
        "zip",
        "zipcode",
        "postal",
        "postcode"
    }

    for col in df.columns:

        # Never flag the target column
        if col == target_column:
            continue

        values = df[col].dropna()

        non_null_count = len(values)

        # Avoid unreliable decisions on small samples
        if non_null_count < min_samples:
            continue

        unique_count = values.nunique()

        unique_ratio = unique_count / non_null_count

        if unique_ratio < uniqueness_threshold:
            continue

        # Split camelCase and PascalCase names
        # customerID becomes customer ID
        column_name = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1 \2",
            str(col)
        )

        # Normalize column names
        tokens = set(
            re.findall(
                r"[a-z0-9]+",
                column_name.lower()
            )
        )

        # Preserve geographical codes
        if tokens & protected_keywords:
            continue

        name_match = bool(
            tokens & identifier_keywords
        )

        is_text = (
            pd.api.types.is_object_dtype(values)
            or pd.api.types.is_string_dtype(values)
            or isinstance(
                values.dtype,
                pd.CategoricalDtype
            )
        )

        reasons = []

        # Check identifier-related column names
        if name_match:
            reasons.append(
                "Column name suggests an identifier."
            )

        # Check textual UUID patterns
        uuid_ratio = 0.0

        if is_text:

            text_values = values.astype(str)

            uuid_pattern = (
                r"[0-9a-fA-F]{8}-"
                r"[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{4}-"
                r"[0-9a-fA-F]{12}"
            )

            uuid_ratio = text_values.str.fullmatch(
                uuid_pattern
            ).mean()

            if uuid_ratio >= 0.95:
                reasons.append(
                    "Values match a UUID identifier pattern."
                )

        # High uniqueness alone is insufficient
        if not reasons:
            continue

        reasons.append(
            f"{unique_ratio * 100:.2f}% of non-missing "
            "values are unique."
        )

        identifier_columns[col] = {
            "unique_count": int(unique_count),
            "non_null_count": int(non_null_count),
            "uniqueness_percentage": round(
                float(unique_ratio * 100), 2
            ),
            "dtype": str(values.dtype),
            "confidence": (
                "High"
                if unique_ratio >= 0.99
                else "Medium"
            ),
            "reasons": reasons
        }

    return identifier_columns




def check_class_imbalance(df, target_column=None):
    """
    Calculate the majority-to-minority class ratio
    for a selected target column.
    """

    # Target selection is optional
    if target_column is None:
        return None

    # Validate the selected column
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    # Count observations in each class
    class_counts = df[target_column].value_counts(
        dropna=True
    )

    # Exclude unused categorical levels
    class_counts = class_counts[class_counts > 0]

    result = {
        "target_column": target_column,
        "class_counts": class_counts.to_dict(),
        "majority_class": None,
        "minority_class": None,
        "imbalance_ratio": None
    }

    # At least two classes are needed for comparison
    if len(class_counts) < 2:
        return result

    majority_count = class_counts.max()
    minority_count = class_counts.min()

    result["majority_class"] = class_counts.idxmax()
    result["minority_class"] = class_counts.idxmin()

    result["imbalance_ratio"] = round(
        float(majority_count / minority_count), 2
    )

    return result


def run_quality_checks(
    df, target_column=None, cardinality_threshold=0.9
):
    """
    Run all data quality checks.
    Return the results as a dictionary.
    """

    if not 0 <= cardinality_threshold <= 1:
        raise ValueError(
            "Cardinality threshold must be between 0 and 1."
        )

    return {
        "missing_values": check_missing_values(df),

        "duplicates": check_duplicates(df),

        "constant_columns": check_constant_columns(df),

        "high_cardinality_columns": check_high_cardinality(
            df, cardinality_threshold
        ),

        "numeric_outliers": check_outliers(df),

        "mixed_type_columns": check_mixed_types(df),

        "numeric_string_columns": check_numeric_strings(df),

        "identifier_columns": check_identifier_columns(
            df, target_column=target_column
        ),

        "class_imbalance": check_class_imbalance(
            df, target_column
        )
    }
