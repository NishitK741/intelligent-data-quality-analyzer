
import os
import hashlib
import json
from io import BytesIO

import pandas as pd
import streamlit as st

# Import our custom modules
from profiler import load_csv, profile_data
from quality_checks import run_quality_checks
from scoring import calculate_quality_score
from recommender import generate_recommendations
from ml_baseline import run_ml_baseline
from cleaner import compare_before_after
from llm_advisor import build_summary, get_advice


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Intelligent Data Quality Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CACHED FUNCTIONS
# ==========================================
# Caching prevents repeated computations
# whenever Streamlit reruns the application.


@st.cache_data(show_spinner=False, max_entries=5)
def cached_load_csv(file_bytes, filename):
    """Load and cache the uploaded CSV file."""

    file = BytesIO(file_bytes)
    file.name = filename

    return load_csv(file)



@st.cache_data(show_spinner=False, max_entries=5)
def cached_analysis(df, target_column, problem_type):

    from ml_baseline import detect_problem_type

    profile = profile_data(df)

    quality_target = target_column

    # Determine whether class balance is applicable
    if target_column is not None:

        detected_type = problem_type

        if detected_type == "auto":

            detected_type = detect_problem_type(
                df[target_column].dropna()
            )

        if detected_type == "regression":

            quality_target = None

    checks = run_quality_checks(
        df,
        target_column=quality_target
    )

    # Regression targets must not appear as identifier candidates.
    checks.get("identifier_columns", {}).pop(target_column, None)
    return profile, checks



@st.cache_data(show_spinner=False, max_entries=5)
def cached_ml_baseline(df, target_column, problem_type, excluded_columns=()):
    """Train and cache machine learning results."""

    return run_ml_baseline(
        df,
        target_column=target_column,
        problem_type=problem_type,
        excluded_columns=excluded_columns
    )


@st.cache_data(show_spinner=False, max_entries=5)
def cached_comparison(df, target_column, problem_type, cap_outliers, numeric_columns, excluded_columns=()):
    return compare_before_after(
        df, target_col=target_column, problem_type=problem_type,
        cap_outliers=cap_outliers, numeric_columns=numeric_columns,
        excluded_columns=excluded_columns
    )


# ==========================================
# 3. MAIN PAGE HEADER
# ==========================================

st.title("📊 Intelligent Data Quality Analyzer")

st.caption(
    "Automated data profiling, quality assessment, "
    "machine learning evaluation and AI-powered advice."
)


# ==========================================
# 4. SIDEBAR CONFIGURATION
# ==========================================

st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload a CSV dataset",
    type=["csv"],
    help="Only CSV files are supported."
)

api_key_input = st.sidebar.text_input(
    "Gemini API Key (Optional)",
    type="password",
    help=(
        "Enter your Gemini API key to enable AI advice. "
        "Without a key, the local advisor will be used."
    )
)

# Use the entered key or the environment variable
api_key = (
    api_key_input.strip()
    or os.getenv("GEMINI_API_KEY", "")
)

if api_key:
    st.sidebar.success("Gemini API key configured.")
else:
    st.sidebar.info("Local advisor mode available.")

st.sidebar.divider()

st.sidebar.caption(
    "Raw CSV rows are not sent to Gemini. "
    "Only analysis summaries are transmitted."
)


# ==========================================
# 5. HANDLE CSV UPLOAD
# ==========================================

if uploaded_file is None:

    st.info("Upload a CSV file from the sidebar to begin.")

    st.subheader("Application Features")

    st.markdown("""
    - Automated dataset profiling
    - Weighted data quality scoring
    - Detection of common data quality issues
    - Prioritized data cleaning recommendations
    - Classification and regression baselines
    - Gemini-powered intelligent advice
    """)

    st.stop()


# Read the uploaded file safely
try:

    file_bytes = uploaded_file.getvalue()

    with st.spinner("Loading your dataset..."):

        df = cached_load_csv(
            file_bytes,
            uploaded_file.name
        )

except ValueError as e:

    st.error(f"Unable to load the CSV file: {e}")
    st.stop()

except Exception:

    st.error(
        "An unexpected error occurred while reading "
        "the file. Please check the CSV and try again."
    )

    st.stop()


if df.empty:

    st.warning("The uploaded dataset contains no rows.")
    st.stop()


# ==========================================
# 6. TARGET COLUMN SELECTION
# ==========================================

target_options = [None] + df.columns.tolist()

target_column = st.sidebar.selectbox(
    "Select target column (Optional)",
    options=target_options,
    format_func=lambda col: (
        "No target selected" if col is None else str(col)
    ),
    help=(
        "Select the column you want to predict "
        "using machine learning."
    )
)

problem_type = "auto"

if target_column is not None:

    problem_type = st.sidebar.selectbox(
        "Machine learning problem type",
        options=[
            "auto",
            "classification",
            "regression"
        ],
        format_func=lambda value: value.capitalize()
    )

st.sidebar.success(
    f"Dataset loaded: {len(df):,} rows"
)


# ==========================================
# 7. MANAGE SESSION STATE
# ==========================================
# Reset old ML results and AI advice whenever
# the dataset or analysis configuration changes.

file_hash = hashlib.sha256(file_bytes).hexdigest()

analysis_id = (
    file_hash,
    target_column,
    problem_type
)

if st.session_state.get("analysis_id") != analysis_id:

    st.session_state["analysis_id"] = analysis_id
    st.session_state["comparison_results"] = None
    st.session_state["ml_results"] = None
    st.session_state["ai_advice"] = None


# ==========================================
# 8. RUN DATA QUALITY ANALYSIS
# ==========================================

try:

    with st.spinner("Analyzing dataset quality..."):

        profile, checks = (
            cached_analysis(
                df,
                target_column,
                problem_type
            )
        )

except Exception as e:

    st.error(
        "Unable to complete the data quality analysis."
    )

    st.caption(f"Details: {e}")
    st.stop()


# Identifier confirmation precedes numeric confirmation.
identifier_candidates = checks.get("identifier_columns", {})
confirmed_identifiers = ()
if identifier_candidates:
    st.sidebar.subheader("Potential Identifier Columns")
    confirmed_identifiers = tuple(sorted(st.sidebar.multiselect(
        "Confirm identifiers to exclude from ML",
        options=list(identifier_candidates),
        format_func=lambda col: f"{col} ({identifier_candidates[col]['confidence']} confidence, {identifier_candidates[col]['uniqueness_percentage']:.2f}% unique)",
        key=f"identifiers_{file_hash}_{target_column}_{problem_type}",
        help="Confirmed identifiers are protected during cleaning and excluded from ML, not deleted from the CSV."
    )))
    st.sidebar.caption(f"{len(confirmed_identifiers)} identifiers selected for exclusion.")

# Confirm numeric-string candidates without modifying the dataset.
numeric_candidates = checks.get("numeric_string_columns", {})
confirmed_numeric_strings = []

numeric_options = [c for c in numeric_candidates if c not in confirmed_identifiers and c != target_column]
if numeric_options:
    st.sidebar.subheader("Numeric Columns Stored as Text")
    confirmed_numeric_strings = st.sidebar.multiselect(
        "Confirm columns that should be numeric",
        options=numeric_options,
        format_func=lambda col: (
            f"{col} ({numeric_candidates[col]:.2f}% convertible)"
        ),
        key=f"numeric_confirmation_{file_hash}_{target_column}_{problem_type}_{confirmed_identifiers}",
        help=(
            "Select genuine numerical features, not identifiers or codes. "
            "Confirmation affects scoring only; no values are converted."
        )
    )

ml_config_id = (analysis_id, confirmed_identifiers)
if st.session_state.get("ml_config_id") != ml_config_id:
    st.session_state["ml_config_id"] = ml_config_id
    st.session_state["ml_results"] = None
    st.session_state["ai_advice"] = None
confirmation_id = (analysis_id, tuple(sorted(confirmed_numeric_strings)), confirmed_identifiers)
if st.session_state.get("confirmation_id") != confirmation_id:
    st.session_state["confirmation_id"] = confirmation_id
    st.session_state["ai_advice"] = None

try:
    scores = calculate_quality_score(
        profile, checks,
        confirmed_numeric_strings=confirmed_numeric_strings
    )
    recommendations = generate_recommendations(profile, checks, scores)
    for item in recommendations:
        if item["column"] in confirmed_identifiers and item["issue"].startswith("Potential identifier detected"):
            item["suggested_fix"] = "Confirmed for ML exclusion. Run the baseline or comparison to apply it; preserve the identifier in the dataset."
except Exception as e:
    st.error("Unable to calculate quality scores or recommendations.")
    st.caption(f"Details: {e}")
    st.stop()


# ==========================================
# 9. CREATE DASHBOARD TABS
# ==========================================

(
    overview_tab,
    score_tab,
    issues_tab,
    ml_tab,
    ai_tab,
    comparison_tab

) = st.tabs([
    "📋 Overview",
    "📊 Quality Score",
    "⚠️ Issues and Recommendations",
    "🤖 ML Readiness",
    "✨ AI Advisor",
    "🔄 Before vs After"
])


# ==========================================
# TAB 1: DATASET OVERVIEW
# ==========================================

with overview_tab:

    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Rows",
        f"{profile['rows']:,}"
    )

    col2.metric(
        "Total Columns",
        profile["columns"]
    )

    col3.metric(
        "Missing Cells",
        f"{sum(checks['missing_values'].values()):,}"
    )

    col4.metric(
        "Duplicate Rows",
        checks["duplicates"]["count"]
    )

    # Calculate memory usage directly from the DataFrame
    memory_mb = (
        df.memory_usage(deep=True).sum()
        / (1024 ** 2)
    )

    st.caption(
        f"Estimated dataset memory usage: "
        f"{memory_mb:.2f} MB"
    )

    st.divider()

    # Dataset preview
    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.caption("Displaying the first 20 rows.")
    st.caption(f"Potential identifiers: {len(identifier_candidates)} | Confirmed: {len(confirmed_identifiers)}")

    # Column-level profiling
    st.subheader("Column Profile")

    profile_table = pd.DataFrame({
        "Column": df.columns,

        "Data Type": [
            str(df[col].dtype)
            for col in df.columns
        ],

        "Missing Values": [
            checks["missing_values"][col]
            for col in df.columns
        ],

        "Missing (%)": [
            round(
                checks["missing_values"][col]
                / len(df) * 100,
                2
            )
            for col in df.columns
        ],

        "Unique Values": [
            profile["unique_counts"][col]
            for col in df.columns
        ]
    })

    st.dataframe(
        profile_table,
        use_container_width=True,
        hide_index=True
    )

    # Descriptive statistics for numeric columns
    st.subheader("Descriptive Statistics")

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:

        st.dataframe(
            numeric_df.describe().T,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns are available "
            "for descriptive statistics."
        )

    # Missing value visualization
    st.subheader("Missing Values by Column")

    missing_chart = profile_table[
        profile_table["Missing (%)"] > 0
    ][["Column", "Missing (%)"]]

    if not missing_chart.empty:

        st.bar_chart(
            missing_chart.set_index("Column")
        )

    else:

        st.success("No missing values detected.")


# ==========================================
# TAB 2: DATA QUALITY SCORE
# ==========================================

with score_tab:

    st.header("Data Quality Assessment")

    overall_score = scores["overall_score"]
    quality_label = scores["label"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Overall Quality Score",
        f"{overall_score:.2f} / 100"
    )

    col2.metric(
        "Quality Classification",
        quality_label
    )

    # Display score as a progress indicator
    st.progress(
        float(overall_score / 100)
    )

    if quality_label == "High":

        st.success(
            "High data quality according to "
            "the implemented scoring framework."
        )

    elif quality_label == "Medium":

        st.warning(
            "Moderate data quality. Review the "
            "identified issues before further analysis."
        )

    else:

        st.error(
            "Low data quality. Significant "
            "improvements are recommended."
        )

    st.divider()

    # Dimension-level scores
    st.subheader("Quality Dimension Scores")

    dimension_rows = []

    for dimension, score in (
        scores["dimension_scores"].items()
    ):

        dimension_rows.append({
            "Dimension": dimension.capitalize(),

            "Score (%)": (
                round(score * 100, 2)
                if score is not None
                else None
            )
        })

    dimension_df = pd.DataFrame(dimension_rows)

    chart_data = dimension_df.dropna(
        subset=["Score (%)"]
    )

    if not chart_data.empty:

        st.bar_chart(
            chart_data.set_index("Dimension")
        )

    st.dataframe(
        dimension_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Unavailable dimensions are excluded "
        "from the overall weighted score."
    )

    st.caption("Identifier exclusion is a feature-selection decision and does not directly change the quality score.")

    # Explain the scoring methodology
    with st.expander("How is the score calculated?"):

        st.markdown("""
        The overall quality score is calculated using
        a weighted average of five dimensions:

        | Dimension | Weight |
        |---|---:|
        | Completeness | 5 |
        | Uniqueness | 2 |
        | Consistency | 2 |
        | Validity | 1 |
        | Balance | 2 |

        Each dimension receives a score between
        0 and 1.
        """)

        st.latex(
            r"DQ = \frac{\sum_i w_i s_i}"
            r"{\sum_i w_i} \times 100"
        )

        st.markdown("""
        **Quality classifications:**

        - High: 80–100
        - Medium: 60 to below 80
        - Low: Below 60
        """)


# ==========================================
# TAB 3: ISSUES AND RECOMMENDATIONS
# ==========================================

with issues_tab:

    st.header("Detected Data Quality Issues")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Constant Columns",
        len(checks["constant_columns"])
    )

    col2.metric(
        "Mixed-Type Columns",
        len(checks["mixed_type_columns"])
    )

    col3.metric(
        "Potential Numeric Outliers",
        sum(checks["numeric_outliers"].values())
    )

    # Missing values
    with st.expander("Missing Values"):

        missing_df = profile_table[
            profile_table["Missing Values"] > 0
        ]

        if missing_df.empty:

            st.success("No missing values detected.")

        else:

            st.dataframe(
                missing_df,
                use_container_width=True,
                hide_index=True
            )

    # Duplicate rows
    with st.expander("Duplicate Rows"):

        duplicates = checks["duplicates"]

        st.write(
            f"Duplicate row count: "
            f"{duplicates['count']}"
        )

        st.write(
            f"Duplicate percentage: "
            f"{duplicates['percentage']:.2f}%"
        )

    # Constant columns
    with st.expander("Constant Columns"):

        if checks["constant_columns"]:

            st.write(checks["constant_columns"])

        else:

            st.success("No constant columns detected.")

    # High-cardinality columns
    with st.expander("High-Cardinality Columns"):

        if checks["high_cardinality_columns"]:

            st.write(
                checks["high_cardinality_columns"]
            )

        else:

            st.success(
                "No high-cardinality columns detected."
            )

    # Numeric outliers
    with st.expander("Numeric Outliers (IQR Method)"):

        outlier_df = pd.DataFrame([
            {
                "Column": col,
                "Outlier Count": count
            }

            for col, count
            in checks["numeric_outliers"].items()
            if count > 0
        ])

        if not outlier_df.empty:

            st.dataframe(
                outlier_df,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                outlier_df.set_index("Column")
            )

        else:

            st.info("No numeric outliers detected.")

        st.caption(
            "IQR outliers are potential anomalies, "
            "not necessarily invalid observations."
        )

    # Mixed data types
    with st.expander("Mixed Data Types"):

        if checks["mixed_type_columns"]:

            st.write(checks["mixed_type_columns"])

        else:

            st.success(
                "No mixed-type columns detected."
            )

    # Numeric strings are candidates until confirmed by the user.
    with st.expander("Numeric Columns Stored as Text", expanded=bool(numeric_candidates)):
        if numeric_candidates:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Column": col,
                        "Convertible (%)": percentage,
                        "Status": (
                            "Confirmed inconsistency"
                            if col in confirmed_numeric_strings
                            else "Pending confirmation"
                        )
                    }
                    for col, percentage in numeric_candidates.items()
                ]),
                hide_index=True,
                use_container_width=True
            )
            st.caption(
                "Use the sidebar to confirm numerical columns. "
                "Confirmed columns affect the consistency score only."
            )
        else:
            st.info("No numeric-string candidates detected.")

    with st.expander("Potential Identifiers", expanded=bool(identifier_candidates)):
        if identifier_candidates:
            st.dataframe(pd.DataFrame([
                {"Column": col, "Confidence": details["confidence"],
                 "Uniqueness (%)": details["uniqueness_percentage"],
                 "Evidence": " ".join(details["reasons"]),
                 "Status": "Confirmed" if col in confirmed_identifiers else "Pending confirmation"}
                for col, details in identifier_candidates.items()
            ]), hide_index=True, use_container_width=True)
            st.caption("Confidence is heuristic, not a calibrated probability.")
        else:
            st.info("No potential identifiers detected.")

    # Class imbalance
    with st.expander("Class Imbalance"):

        imbalance = checks.get("class_imbalance")

        if imbalance is None:

            st.info(
                "No target column selected or "
                "class imbalance is unavailable."
            )

        elif problem_type == "regression":

            st.info(
                "Class imbalance does not apply "
                "to regression problems."
            )

        else:

            class_df = pd.DataFrame(
                list(imbalance["class_counts"].items()),
                columns=["Class", "Count"]
            )

            class_df["Class"] = (
                class_df["Class"].astype(str)
            )

            if not class_df.empty:

                st.bar_chart(
                    class_df.set_index("Class")
                )

                st.dataframe(
                    class_df,
                    hide_index=True,
                    use_container_width=True
                )

            ratio = imbalance["imbalance_ratio"]

            if ratio is not None:

                st.metric(
                    "Imbalance Ratio",
                    f"{ratio:.2f}:1"
                )

                if ratio >= 2:

                    st.warning(
                        "Potential class imbalance detected."
                    )

            else:

                st.warning(
                    "A valid imbalance ratio "
                    "could not be calculated."
                )

    st.divider()

    # Prioritized recommendations
    st.header("Prioritized Recommendations")

    high_count = sum(
        item["severity"] == "High"
        for item in recommendations
    )

    medium_count = sum(
        item["severity"] == "Medium"
        for item in recommendations
    )

    low_count = sum(
        item["severity"] == "Low"
        for item in recommendations
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("🔴 High Severity", high_count)
    col2.metric("🟠 Medium Severity", medium_count)
    col3.metric("🟢 Low Severity", low_count)

    if not recommendations:

        st.success(
            "No issues requiring recommendations "
            "were detected by the implemented checks."
        )

    else:

        severity_filter = st.multiselect(
            "Filter by severity",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"]
        )

        filtered_recommendations = [
            item for item in recommendations
            if item["severity"] in severity_filter
        ]

        if not filtered_recommendations:

            st.info(
                "No recommendations match "
                "the selected filters."
            )

        for item in filtered_recommendations:

            message = (
                f"**{item['column']} — "
                f"{item['severity']} severity**\n\n"
                f"**Issue:** {item['issue']}\n\n"
                f"**Suggested fix:** "
                f"{item['suggested_fix']}"
            )

            if item["severity"] == "High":

                st.error(message)

            elif item["severity"] == "Medium":

                st.warning(message)

            else:

                st.info(message)

        # Download all recommendations
        recommendation_df = pd.DataFrame(
            recommendations
        )

        st.download_button(
            label="Download Recommendations (CSV)",

            data=recommendation_df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="recommendations.csv",

            mime="text/csv"
        )


# ==========================================
# TAB 4: MACHINE LEARNING READINESS
# ==========================================

with ml_tab:

    st.header("Machine Learning Readiness")

    if target_column is None:

        st.info(
            "Select a target column from the sidebar "
            "to enable machine learning evaluation."
        )

    else:

        st.write(
            f"Selected target: **{target_column}**"
        )

        st.caption(
            "The baseline uses a 70/30 train-test split "
            "with a fixed random seed of 42."
        )

        st.write("Selected identifier exclusions:", ", ".join(confirmed_identifiers) or "None")
        # Train only when the user requests it
        if st.button(
            "Run Machine Learning Baseline",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Preprocessing data and training "
                    "machine learning models..."
                ):

                    st.session_state["ml_results"] = (
                        cached_ml_baseline(
                            df,
                            target_column,
                            problem_type,
                            confirmed_identifiers
                        )
                    )

                # Old AI advice may no longer be relevant
                st.session_state["ai_advice"] = None

                st.success(
                    "Machine learning evaluation completed."
                )

            except ValueError as e:

                st.session_state["ml_results"] = None
                st.session_state["ai_advice"] = None

                st.warning(
                    f"Unable to train models: {e}"
                )

            except Exception as e:

                st.session_state["ml_results"] = None
                st.session_state["ai_advice"] = None

                st.error(
                    "An unexpected error occurred "
                    "during model training."
                )

                st.caption(f"Details: {e}")

        ml_results = st.session_state["ml_results"]

        if ml_results is not None:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Problem Type",
                ml_results["problem_type"].capitalize()
            )

            col2.metric(
                "Training Rows",
                f"{ml_results['train_rows']:,}"
            )

            col3.metric(
                "Testing Rows",
                f"{ml_results['test_rows']:,}"
            )

            st.metric("Features used", ml_results["features_used"])
            st.write("Identifiers excluded from evaluated ML:", ", ".join(ml_results.get("excluded_columns", [])) or "None")

            if ml_results["sampled"]:

                st.info(
                    f"Large dataset detected. "
                    f"{ml_results['rows_used']:,} rows "
                    "were sampled for model evaluation."
                )

            if ml_results["missing_target_rows"] > 0:

                st.warning(
                    f"{ml_results['missing_target_rows']} "
                    "rows with missing or invalid target "
                    "values were excluded."
                )

            if ml_results["dropped_features"]:

                st.info(
                    "Completely missing training features "
                    "were excluded: "
                    + ", ".join(
                        map(
                            str,
                            ml_results["dropped_features"]
                        )
                    )
                )

            st.divider()

            # Model performance table
            st.subheader("Model Performance")

            metric_rows = []

            for model_name, model in (
                ml_results["models"].items()
            ):

                for split in ["train", "test"]:

                    metric_rows.append({
                        "Model": model_name,
                        "Dataset": split.capitalize(),

                        **model[f"{split}_metrics"]
                    })

            metrics_df = pd.DataFrame(metric_rows)

            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("5-Fold Cross-Validation")
            cv_rows = []
            for name, model in ml_results["models"].items():
                for metric, values in (model.get("cross_validation") or {}).items():
                    cv_rows.append({"Model": name, "Metric": metric,
                                    "Mean": values["mean"], "Std": values["std"]})
            if cv_rows:
                cv_df = pd.DataFrame(cv_rows)
                st.dataframe(cv_df, hide_index=True, use_container_width=True)
                st.download_button("Download CV Metrics (CSV)",
                    cv_df.to_csv(index=False).encode("utf-8"),
                    "cross_validation.csv", "text/csv", key="baseline_cv_download")
            if ml_results.get("cv_warning"):
                st.warning(ml_results["cv_warning"])
            st.caption("Cross-validation is performed within the training partition only.")

            # Train vs test comparison
            st.subheader("Training vs Testing Performance")

            comparison_rows = []

            for model_name, model in (
                ml_results["models"].items()
            ):

                metric = model["gap_metric"]

                comparison_rows.append({
                    "Model": model_name,

                    "Training":
                        model["train_metrics"][metric],

                    "Testing":
                        model["test_metrics"][metric]
                })

            comparison_df = pd.DataFrame(
                comparison_rows
            )

            st.bar_chart(
                comparison_df.set_index("Model"),
                stack=False
            )

            if ml_results["problem_type"] == "classification":

                st.caption(
                    "Comparison metric: Macro F1 score"
                )

            else:

                st.caption(
                    "Comparison metric: R² score"
                )

            # Overfitting analysis
            st.subheader("Overfitting Analysis")

            overfitting_rows = []

            for model_name, model in (
                ml_results["models"].items()
            ):

                overfitting_rows.append({
                    "Model": model_name,

                    "Train-Test Gap":
                        model["train_test_gap"],

                    "Overfitting": (
                        "Detected"
                        if model["overfitting"]
                        else "Not flagged"
                    )
                })

                if model["overfitting"]:

                    st.warning(
                        f"{model_name} shows potential "
                        f"overfitting with a gap of "
                        f"{model['train_test_gap']:.4f}."
                    )

                else:

                    st.success(
                        f"{model_name}: overfitting "
                        "threshold not exceeded."
                    )

            st.dataframe(
                pd.DataFrame(overfitting_rows),
                use_container_width=True,
                hide_index=True
            )

            # ML class imbalance warning
            imbalance = ml_results.get("class_imbalance")

            if imbalance and imbalance["is_imbalanced"]:

                st.warning(
                    "Class imbalance detected. "
                    f"Majority-to-minority ratio: "
                    f"{imbalance['imbalance_ratio']}:1."
                )

            # Best performing evaluated model
            st.subheader("Best Performing Baseline")

            st.success(
                f"🏆 {ml_results['best_model']}"
            )

            st.caption(
                "Selected using held-out test performance. "
                "This is an exploratory baseline, "
                "not a final validated model."
            )

            st.download_button(
                label="Download ML Metrics (CSV)",

                data=metrics_df.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="ml_metrics.csv",

                mime="text/csv"
            )


# ==========================================
# TAB 5: AI ADVISOR
# ==========================================

with ai_tab:

    st.header("Intelligent AI Advisor")

    st.write(
        "Generate a dataset summary, identify the "
        "top three risks, and receive prioritized "
        "data cleaning recommendations."
    )

    if api_key:

        st.info(
            "Gemini mode is enabled. Generating advice "
            "will send aggregate analysis statistics "
            "and column names to the Gemini API."
        )

    else:

        st.info(
            "No API key configured. The local "
            "rule-based advisor will be used."
        )

    if st.session_state["ml_results"] is None:

        st.caption(
            "Machine learning results are not available. "
            "You can still generate data quality advice."
        )

    # Generate advice only when requested
    if st.button(
        "Generate Intelligent Advice",
        type="primary"
    ):

        try:

            with st.spinner(
                "Generating intelligent recommendations..."
            ):

                summary = build_summary(
                    profile,
                    checks,
                    scores,
                    st.session_state["ml_results"],
                    confirmed_identifiers=confirmed_identifiers
                )

                summary_data = json.loads(summary)
                summary_data["numeric_string_confirmation"] = {
                    "confirmed_columns": confirmed_numeric_strings,
                    "note": "Confirmation affects scoring; original data is unchanged."
                }
                summary = json.dumps(summary_data, ensure_ascii=False, allow_nan=False)

                st.session_state["ai_advice"] = (
                    get_advice(
                        summary,
                        api_key
                    )
                )

        except Exception:

            st.error(
                "Unable to generate advice. Please "
                "check your configuration and try again."
            )

    # Preserve advice across Streamlit reruns
    advice = st.session_state["ai_advice"]

    if advice:

        st.divider()

        st.markdown(advice)

        st.download_button(
            label="Download AI Advice",

            data=advice.encode("utf-8"),

            file_name="data_quality_advice.md",

            mime="text/markdown"
        )


# ==========================================
# TAB 6: BEFORE VS AFTER
# ==========================================

with comparison_tab:
    st.header("Data Cleaning and Impact Analysis")
    st.caption("Measure the effect of cleaning on quality scores and model performance.")
    if target_column is None:
        st.info("Select a target column from the sidebar to enable comparison.")
    else:
        st.subheader("Cleaning Configuration")
        st.markdown("""
        - Remove duplicate training rows and constant feature columns.
        - Convert confirmed numeric-string features.
        - Impute numeric features using the training median and categorical features using the training mode.
        """)
        numeric_columns = tuple(sorted(c for c in confirmed_numeric_strings if c != target_column))
        st.write("Numeric conversions:", ", ".join(numeric_columns) or "None selected")
        st.write("After-model identifier exclusions:", ", ".join(confirmed_identifiers) or "None")
        st.caption("Before retains identifiers; After excludes confirmed identifiers from ML while preserving their values in the export.")
        cap_outliers = st.checkbox("Cap numeric outliers using IQR", value=False, key="comparison_cap")
        st.info("Cleaning statistics are fitted on training rows only. Both models use the same held-out test observations. The original dataset is unchanged.")
        comparison_id = (file_hash, target_column, problem_type, cap_outliers, numeric_columns, confirmed_identifiers)
        if st.session_state.get("comparison_id") != comparison_id:
            st.session_state["comparison_id"] = comparison_id
            st.session_state["comparison_results"] = None
        if st.button("Run Cleaning and Comparison", type="primary", key="run_comparison"):
            try:
                with st.spinner("Cleaning data and running baseline models with 5-fold cross-validation..."):
                    st.session_state["comparison_results"] = cached_comparison(
                        df, target_column, problem_type, cap_outliers, numeric_columns, confirmed_identifiers)
                st.success("Comparison completed.")
            except Exception as e:
                st.session_state["comparison_results"] = None
                st.error(f"Unable to complete comparison: {e}")
        result = st.session_state.get("comparison_results")
        if result is not None:
            before, after = result["before"], result["after"]
            evaluation = result["evaluation"]
            st.divider()
            st.subheader("Data Quality Improvement")
            a, b, c = st.columns(3)
            a.metric("Before Cleaning", f"{before['quality_score']:.2f} / 100")
            b.metric("After Cleaning", f"{after['quality_score']:.2f} / 100")
            c.metric("Score Change", f"{result['improvement']['quality_score']:+.2f} points")
            st.dataframe(pd.DataFrame({"Metric": ["Rows", "Columns"],
                "Before": [before["rows"], before["columns"]],
                "After": [after["rows"], after["columns"]]}), hide_index=True, use_container_width=True)
            st.subheader("Quality Dimensions (%)")
            dimension_comparison = pd.DataFrame([
                {"Dimension": name.capitalize(),
                 "Before": None if value is None else value * 100,
                 "After": None if after["dimension_scores"][name] is None else after["dimension_scores"][name] * 100}
                for name, value in before["dimension_scores"].items()])
            chart = dimension_comparison.dropna(subset=["Before", "After"], how="all")
            if not chart.empty:
                st.bar_chart(chart.set_index("Dimension"), stack=False)
            st.dataframe(dimension_comparison, hide_index=True, use_container_width=True)
            st.divider()
            st.subheader("Machine Learning Impact")
            a, b = st.columns(2)
            a.metric("Before ML features", before["ml_results"]["features_used"])
            b.metric("After ML features", after["ml_results"]["features_used"])
            st.write("Excluded identifiers:", ", ".join(after["ml_results"].get("excluded_columns", [])) or "None")
            st.caption("Feature count can also change due to constant or missing feature removal. Combined cleaning and exclusion effects are not isolated in this comparison.")
            st.caption(f"Shared test rows: {evaluation['test_rows']:,} | Training rows before: {evaluation['before_train_rows']:,} | After: {evaluation['after_train_rows']:,}")
            if evaluation.get("sampled"):
                st.info("ML evaluation uses a sample; quality scoring covers the full dataset.")
            performance_df = pd.DataFrame([
                {"Model": name, "Metric": metric, "Before": value,
                 "After": comparison["after"][metric], "Improvement": comparison["improvement"][metric]}
                for name, comparison in result["model_comparison"].items()
                for metric, value in comparison["before"].items()])
            st.dataframe(performance_df, hide_index=True, use_container_width=True)
            primary_metric = "f1_macro" if result["problem_type"] == "classification" else "r2"
            primary = performance_df[performance_df["Metric"] == primary_metric]
            if not primary.empty:
                st.bar_chart(primary.set_index("Model")[["Before", "After"]], stack=False)
            st.caption("Positive improvement means better performance; for MAE and RMSE, improvement is a reduction in error.")
            st.subheader("5-Fold Cross-Validation")
            comparison_cv = pd.DataFrame([
                {"Model": name, "Dataset": stage.capitalize(), "Metric": metric,
                 "Mean": values["mean"], "Std": values["std"]}
                for name, comparison in result["model_comparison"].items()
                for stage in ("before", "after")
                for metric, values in (comparison.get(f"{stage}_cv") or {}).items()])
            if not comparison_cv.empty:
                st.dataframe(comparison_cv, hide_index=True, use_container_width=True)
            for stage in ("before", "after"):
                warning = result[stage]["ml_results"].get("cv_warning")
                if warning:
                    st.warning(f"{stage.capitalize()}: {warning}")
            st.caption("Cleaning and preprocessing are independently fitted within each training fold.")
            st.divider()
            st.subheader("Cleaning Action Log")
            log_df = pd.DataFrame(result["cleaning_log"])
            if log_df.empty:
                st.info("No cleaning actions logged.")
            else:
                st.dataframe(log_df, hide_index=True, use_container_width=True)
            st.subheader("Cleaned Dataset Preview")
            st.dataframe(result["cleaned_data"].head(20), use_container_width=True)
            st.caption("Evaluation-preserving export: duplicate rows outside the training partition and missing target values may remain.")
            st.subheader("Download Results")
            for label, frame, filename in [
                ("Download Cleaned Dataset", result["cleaned_data"], "cleaned_dataset.csv"),
                ("Download Performance Comparison", performance_df, "performance_comparison.csv"),
                ("Download Quality Dimensions", dimension_comparison, "quality_comparison.csv"),
                ("Download Cleaning Log", log_df, "cleaning_log.csv"),
                ("Download Comparison CV Metrics", comparison_cv, "comparison_cv.csv")]:
                st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename,
                                   "text/csv", key="comparison_" + filename)


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Intelligent Data Quality Analyzer | "
    "Powered by Python, pandas, scikit-learn, "
    "Streamlit and Google Gemini."
)
