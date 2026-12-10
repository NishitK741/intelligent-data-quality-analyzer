
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype


def _validate_exclusions(df, target_col, excluded_columns):
    if isinstance(excluded_columns, str):
        excluded_columns = [excluded_columns]
    columns = list(dict.fromkeys(excluded_columns if excluded_columns is not None else []))
    if target_col in columns:
        raise ValueError("Cannot exclude the target column.")
    unknown = [col for col in columns if col not in df.columns]
    if unknown:
        raise ValueError(f"Unknown excluded columns: {unknown}")
    return columns


def clean_data(
    df,
    target_col,
    train_idx=None,
    cap_outliers=False,
    numeric_columns=None,
    preserve_idx=None,
    excluded_columns=None
):
    """
    Clean a dataset without modifying the original DataFrame.

    train_idx:
        Index labels belonging to the training dataset.
        If None, use all rows for standalone cleaning.

    cap_outliers:
        Whether to apply IQR-based outlier capping.

    numeric_columns:
        User-confirmed numeric columns stored as text.

    preserve_idx:
        Rows that must not be removed, such as test rows.

    Returns:
        cleaned_df, cleaning_log
    """

    if df.empty:
        raise ValueError("Cannot clean an empty dataset.")

    if not df.index.is_unique:
        raise ValueError("DataFrame index must be unique.")

    if target_col is not None and target_col not in df.columns:
        raise ValueError("Target column not found.")

    excluded_columns = _validate_exclusions(df, target_col, excluded_columns)
    protected = set(excluded_columns) | {target_col}

    cleaned = df.copy(deep=True)
    log = []

    train_idx = (
        df.index if train_idx is None
        else pd.Index(train_idx)
    )

    preserve_idx = pd.Index(
        [] if preserve_idx is None else preserve_idx
    )

    if len(train_idx) == 0:
        raise ValueError("Training rows cannot be empty.")

    if not train_idx.isin(df.index).all():
        raise ValueError("Invalid training indices.")

    if len(train_idx.intersection(preserve_idx)):
        raise ValueError("Training and protected rows overlap.")
    


    def add_log(action, column, count, details):
        log.append({
            "action": action,
            "column": column,
            "count": int(count),
            "details": details
        })

    # ------------------------------------------
    # 1. REMOVE DUPLICATE ROWS
    # ------------------------------------------
    # Remove training duplicates without removing
    # protected evaluation rows.

    train = cleaned.loc[train_idx]

    duplicate_idx = train.index[
        train.duplicated(keep="first")
    ]

    cleaned = cleaned.drop(index=duplicate_idx)

    train_idx = train_idx.intersection(cleaned.index)

    add_log(
        "Drop duplicates",
        "All columns",
        len(duplicate_idx),
        f"Dropped {len(duplicate_idx)} duplicate training rows."
    )

    # ------------------------------------------
    # 2. CONVERT CONFIRMED NUMERIC STRINGS
    # ------------------------------------------

    for col in numeric_columns or []:

        if col in protected or col not in cleaned.columns:
            continue

        old_missing = cleaned[col].isna().sum()

        cleaned[col] = pd.to_numeric(
            cleaned[col],
            errors="coerce"
        )

        new_missing = cleaned[col].isna().sum()

        add_log(
            "Convert to numeric",
            col,
            cleaned[col].notna().sum(),
            f"Converted to numeric; "
            f"{new_missing - old_missing} new missing values."
        )

    # ------------------------------------------
    # 3. DROP CONSTANT COLUMNS
    # ------------------------------------------
    # Determine constant columns using training
    # observations only. Never remove the target.

    train = cleaned.loc[train_idx]

    constant_columns = [
        col for col in train.columns
        if col not in protected
        and train[col].nunique(dropna=True) == 1
    ]

    for col in constant_columns:

        cleaned = cleaned.drop(columns=col)

        add_log(
            "Drop constant column",
            col,
            1,
            f"Dropped constant column '{col}'."
        )

    # ------------------------------------------
    # 4. IMPUTE MISSING VALUES
    # ------------------------------------------
    # Fit imputation statistics on training rows.
    # Apply those statistics to all remaining rows.

    for col in cleaned.columns:

        if col in protected:
            continue

        missing_count = cleaned[col].isna().sum()

        if missing_count == 0:
            continue

        train_values = cleaned.loc[train_idx, col].dropna()

        if train_values.empty:

            add_log(
                "Skipped imputation",
                col,
                missing_count,
                "No observed training values available."
            )

            continue

        if (
            is_numeric_dtype(cleaned[col])
            and not is_bool_dtype(cleaned[col])
        ):

            fill_value = train_values.median()
            method = "Median"

            # Allow fractional medians in integer columns.
            cleaned[col] = cleaned[col].astype(float)

        else:

            modes = train_values.mode()

            if modes.empty:
                continue

            fill_value = modes.iloc[0]
            method = "Mode"

        cleaned[col] = cleaned[col].fillna(fill_value)

        add_log(
            f"{method} imputation",
            col,
            missing_count,
            f"Filled {missing_count} missing values "
            f"using training {method.lower()}: {fill_value}."
        )

    # ------------------------------------------
    # 5. OPTIONAL IQR OUTLIER CAPPING
    # ------------------------------------------
    # Fit boundaries on original observed training
    # values, not on the imputed or test values.

    if cap_outliers:

        numeric_features = cleaned.select_dtypes(
            include="number"
        ).columns

        for col in numeric_features:

            if col in protected:
                continue

            values = pd.to_numeric(
                df.loc[train_idx, col],
                errors="coerce"
            ).dropna()

            # Avoid capping binary or constant features.
            if values.nunique() <= 2:
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            iqr = q3 - q1

            # Avoid destructive capping of zero-IQR
            # distributions, such as zero-inflated features.
            if iqr <= 0:
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            mask = (
                (cleaned[col] < lower)
                | (cleaned[col] > upper)
            )

            count = int(mask.sum())

            if count == 0:
                continue

            cleaned[col] = cleaned[col].astype(float).clip(
                lower=lower,
                upper=upper
            )

            add_log(
                "IQR capping",
                col,
                count,
                f"Capped {count} values to "
                f"[{lower:.4f}, {upper:.4f}]."
            )

    return cleaned, log

def compare_before_after(
    df,
    target_col,
    cap_outliers=False,
    numeric_columns=None,
    problem_type="auto",
    excluded_columns=None
):
    """
    Compare original and cleaned data quality and
    machine learning performance.

    Both experiments use identical held-out test rows.
    Cleaning is fitted on training rows only.
    """

    from profiler import profile_data
    from quality_checks import run_quality_checks
    from scoring import calculate_quality_score

    from ml_baseline import (
        prepare_evaluation_data,
        run_ml_baseline
    )

    excluded_columns = _validate_exclusions(df, target_col, excluded_columns)
    numeric_columns = [col for col in (numeric_columns or []) if col not in excluded_columns]
    original = df.copy().reset_index(drop=True)

    # ------------------------------------------
    # 1. CREATE ONE SHARED EVALUATION SPLIT
    # ------------------------------------------

    (
        evaluation_data,
        train_idx,
        test_idx,
        detected_type,
        metadata
    ) = prepare_evaluation_data(
        original,
        target_col,
        problem_type
    )

    quality_target = (
        target_col
        if detected_type == "classification"
        else None
    )

    cleaning_options = {
        "cap_outliers": cap_outliers,
        "numeric_columns": numeric_columns or [],
        "excluded_columns": excluded_columns
    }

    # ------------------------------------------
    # 2. ORIGINAL DATA QUALITY
    # ------------------------------------------

    before_profile = profile_data(original)

    before_checks = run_quality_checks(
        original,
        target_column=quality_target
    )

    before_scores = calculate_quality_score(
        before_profile,
        before_checks,
        confirmed_numeric_strings=numeric_columns or []
    )

    # ------------------------------------------
    # 3. CLEAN DATA
    # ------------------------------------------
    # Use only the evaluation training rows to
    # determine cleaning statistics.

    cleaned, cleaning_log = clean_data(
        original,
        target_col,
        train_idx=train_idx,
        preserve_idx=test_idx,
        **cleaning_options
    )

    # ------------------------------------------
    # 4. CLEANED DATA QUALITY
    # ------------------------------------------

    after_profile = profile_data(cleaned)

    after_checks = run_quality_checks(
        cleaned,
        target_column=quality_target
    )

    after_scores = calculate_quality_score(
        after_profile,
        after_checks
    )

    # ------------------------------------------
    # 5. ORIGINAL ML BASELINE
    # ------------------------------------------

    before_ml = run_ml_baseline(
        evaluation_data,
        target_column=target_col,
        problem_type=detected_type,
        train_idx=train_idx,
        test_idx=test_idx
    )

    # ------------------------------------------
    # 6. CLEANED ML BASELINE
    # ------------------------------------------
    # Pass raw data, not pre-cleaned data.
    # This allows cleaning to be fitted independently
    # inside every cross-validation fold.

    after_ml = run_ml_baseline(
        evaluation_data,
        target_column=target_col,
        problem_type=detected_type,
        train_idx=train_idx,
        test_idx=test_idx,
        cleaning_options=cleaning_options,
        excluded_columns=excluded_columns
    )

    # ------------------------------------------
    # 7. QUALITY SCORE IMPROVEMENT
    # ------------------------------------------

    quality_improvement = round(
        after_scores["overall_score"]
        - before_scores["overall_score"],
        2
    )

    dimension_improvement = {}

    for dimension, before_value in (
        before_scores["dimension_scores"].items()
    ):

        after_value = after_scores[
            "dimension_scores"
        ][dimension]

        dimension_improvement[dimension] = (
            round(after_value - before_value, 4)
            if before_value is not None
            and after_value is not None
            else None
        )

    # ------------------------------------------
    # 8. MODEL PERFORMANCE IMPROVEMENT
    # ------------------------------------------

    model_comparison = {}

    for name in before_ml["models"]:

        before_metrics = before_ml[
            "models"
        ][name]["test_metrics"]

        after_metrics = after_ml[
            "models"
        ][name]["test_metrics"]

        improvements = {}

        for metric, before_value in before_metrics.items():

            after_value = after_metrics[metric]

            # Lower MAE and RMSE are better.
            if metric in ("mae", "rmse"):

                improvement = before_value - after_value

            else:

                improvement = after_value - before_value

            improvements[metric] = round(
                improvement, 4
            )

        model_comparison[name] = {
            "before": before_metrics,
            "after": after_metrics,
            "improvement": improvements,

            "before_cv": before_ml[
                "models"
            ][name]["cross_validation"],

            "after_cv": after_ml[
                "models"
            ][name]["cross_validation"]
        }

    for col in excluded_columns:
        cleaning_log.append({
            "action": "Exclude from ML",
            "column": col,
            "count": 1,
            "details": "Excluded from after-model features; preserved in cleaned data."
        })

    return {
        "excluded_columns": excluded_columns,
        "problem_type": detected_type,

        "before": {
            "quality_score": before_scores["overall_score"],
            "dimension_scores": before_scores["dimension_scores"],
            "label": before_scores["label"],
            "rows": len(original),
            "columns": len(original.columns),
            "ml_results": before_ml
        },

        "after": {
            "quality_score": after_scores["overall_score"],
            "dimension_scores": after_scores["dimension_scores"],
            "label": after_scores["label"],
            "rows": len(cleaned),
            "columns": len(cleaned.columns),
            "ml_results": after_ml
        },

        "improvement": {
            "quality_score": quality_improvement,
            "dimension_scores": dimension_improvement
        },

        "model_comparison": model_comparison,
        "cleaning_log": cleaning_log,
        "cleaned_data": cleaned,

        "evaluation": {
            "same_test_split": True,
            "test_rows": len(test_idx),
            "before_train_rows": before_ml["train_rows"],
            "after_train_rows": after_ml["train_rows"],
            "sampled": metadata["sampled"]
        }
    }
