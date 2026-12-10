# Intelligent Data Quality Analyzer

An interactive Python-based tool that evaluates the quality of tabular datasets, identifies potential data quality issues, generates prioritized recommendations, and assesses the impact of data cleaning and feature selection on machine learning performance.

Built using Streamlit, the application allows users to upload a CSV dataset and receive a comprehensive data quality assessment, baseline machine learning evaluation, before-and-after cleaning comparison, and optional AI-generated advice powered by Google Gemini.

## Motivation

Poor data quality is one of the major challenges in machine learning. Missing values, duplicate records, inconsistent data types, outliers, irrelevant identifiers, and class imbalance can affect the reliability and generalization of machine learning models.

Many existing tools focus on either data quality assessment or machine learning evaluation independently. This project attempts to bridge the gap between these two processes by combining quantitative data quality assessment with practical machine learning experiments.

The objective is not simply to improve a dataset's quality score, but to investigate whether data quality improvements translate into better machine learning performance.

This project is inspired by:

- **DataLens:** An ML-oriented interactive tabular data quality dashboard.
- **DQMAF:** A framework for data quality modeling and assessment.

## Project Objectives

- Automatically profile and analyze CSV datasets.
- Identify common data quality issues.
- Quantify dataset quality using a weighted scoring framework.
- Generate prioritized and actionable recommendations.
- Detect potential identifier columns and numeric values stored as text.
- Evaluate machine learning readiness using baseline models.
- Identify potential model overfitting.
- Compare dataset quality and model performance before and after cleaning.
- Minimize preprocessing-related data leakage.
- Provide context-aware AI-generated recommendations.
- Investigate the relationship between data quality and machine learning performance.

## Features

### 1. Automated Data Profiling

The application generates a comprehensive overview of the uploaded dataset, including:

- Total number of rows and columns
- Column data types
- Missing value counts and percentages
- Duplicate row counts
- Unique value counts
- Estimated memory usage
- Descriptive statistics
- Dataset preview
- Missing value visualizations

### 2. Data Quality Assessment

The system detects the following potential data quality issues:

- Missing values, including whitespace-only entries
- Duplicate records
- Constant columns
- High-cardinality categorical columns
- Potential numeric outliers using the Interquartile Range (IQR) method
- Potentially inconsistent or mixed data types
- Numeric values stored as text
- Potential identifier columns
- Target class imbalance

Detected issues are presented through interactive tables, visualizations, and expandable sections.

### 3. Weighted Data Quality Score

The application calculates an overall data quality score between 0 and 100 using five quality dimensions:

- Completeness
- Uniqueness
- Consistency
- Validity
- Balance

Each dimension contributes to the overall score according to its assigned weight.

The resulting score is classified as High, Medium, or Low quality.

### 4. Intelligent Identifier Detection

Potential identifier columns are detected using a combination of:

- Column naming patterns
- Percentage of unique values
- Recognizable identifier formats
- Minimum sample requirements

The application provides supporting evidence and heuristic confidence levels for detected identifiers.

Users can confirm whether identified columns should be excluded from machine learning features.

Confirmed identifiers are preserved in the original and cleaned datasets while being excluded from the selected machine learning evaluation.

Identifier exclusion is treated as a feature-selection decision and does not directly affect the data quality score.

### 5. Numeric-String Detection

The application identifies columns containing numeric values that are stored as text.

Users can confirm whether these columns should be converted to numerical data types.

This confirmation mechanism helps avoid incorrectly converting legitimate categorical codes, ZIP codes, and identifiers.

Confirmed numeric-string inconsistencies contribute to the consistency dimension of the quality score.

### 6. Prioritized Recommendations

Detected issues are accompanied by actionable recommendations categorized into three severity levels:

- High severity
- Medium severity
- Low severity

Recommendations include the affected column, detected issue, supporting information, and suggested corrective action.

Users can filter recommendations by severity and download them as a CSV file.

### 7. Machine Learning Readiness

The application supports both classification and regression problems.

The problem type can be automatically inferred or manually selected by the user.

#### Classification Models

- Logistic Regression
- Random Forest Classifier

Classification evaluation metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1 Score

#### Regression Models

- Linear Regression
- Random Forest Regressor

Regression evaluation metrics:

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The application uses a 70:30 training-testing split and applies stratified splitting for classification where feasible.

### 8. Overfitting Detection

Potential overfitting is identified by comparing training and testing performance.

The comparison metric is:

- Macro F1 Score for classification
- R² Score for regression

A training-testing performance gap greater than 0.10 is flagged as potential overfitting.

This threshold is a heuristic indicator rather than a formal statistical test.

### 9. Five-Fold Cross-Validation

The application performs five-fold cross-validation on the training partition to provide an additional estimate of model generalization.

The following results are reported:

- Mean performance across folds
- Standard deviation across folds

Cleaning and preprocessing operations are independently fitted within each training fold to reduce preprocessing-related data leakage.

Cross-validation results can be downloaded as a CSV file.

### 10. Automated Data Cleaning

The application supports the following rule-based cleaning operations:

- Removal of duplicate training records
- Removal of constant feature columns
- Median imputation for numerical features
- Mode imputation for categorical features
- Conversion of confirmed numeric-string columns
- Optional IQR-based outlier capping
- Exclusion of confirmed identifiers from machine learning features

Cleaning parameters such as medians, modes, and outlier boundaries are derived from the training partition.

The original dataset remains unchanged.

A cleaning action log records the operations performed, affected columns, number of affected values or rows, and additional details.

### 11. Before vs. After Comparison

The application compares the original and cleaned datasets using:

- Overall data quality scores
- Individual quality dimension scores
- Dataset dimensions
- Machine learning feature counts
- Held-out model performance
- Five-fold cross-validation results
- Cleaning action logs

Both evaluations use the same held-out testing partition to support a more consistent comparison.

When cleaning and identifier exclusion are applied together, their individual effects are not isolated unless separate experiments are conducted.

The cleaned dataset can be previewed and downloaded as a CSV file.

### 12. AI Advisor

The optional AI Advisor uses Google Gemini to generate contextual recommendations based on dataset profiling, detected issues, quality scores, and available machine learning evaluation results.

The advisor provides natural-language explanations to help users interpret the results and identify possible next steps.

The application sends a structured summary rather than raw dataset rows to the AI service.

Template-based recommendations are available when an API key is not provided.

AI-generated recommendations should be reviewed by the user and are not automatically applied to the dataset.

## Key Results

The experimental results indicate that higher data quality scores do not always translate into better machine learning performance.

### Overall Data Quality Improvement

| Dataset | Before | After | Improvement |
|---|---:|---:|---:|
| Telco Customer Churn | 88.56 | 89.35 | +0.79 |
| Titanic | 88.42 | 91.74 | +3.32 |
| Taiwan Credit Card Default | 87.46 | 87.46 | 0.00 |
| Corrupted Iris | 92.64 | 97.63 | +4.99 |

### Held-Out Macro F1 Comparison

| Dataset | Model | Before | After | Change |
|---|---|---:|---:|---:|
| Telco Customer Churn | Logistic Regression | 0.7295 | 0.7414 | +0.0119 |
| Telco Customer Churn | Random Forest | 0.6994 | 0.7061 | +0.0067 |
| Titanic | Logistic Regression | 0.7922 | 0.7922 | 0.0000 |
| Titanic | Random Forest | 0.7757 | 0.7757 | 0.0000 |
| Taiwan Credit Card Default | Logistic Regression | 0.6202 | 0.6201 | -0.0001 |
| Taiwan Credit Card Default | Random Forest | 0.6799 | 0.6719 | -0.0080 |
| Corrupted Iris | Logistic Regression | 0.9107 | 0.9107 | 0.0000 |
| Corrupted Iris | Random Forest | 0.9107 | 0.9107 | 0.0000 |

The Telco results in this summary use the combined cleaning and identifier exclusion experiment. The Titanic and corrupted Iris results use their cleaning-only experiments. The Taiwan results use identifier exclusion without additional value-level cleaning.

## Application Interface

The Streamlit application contains six main sections:

| Tab | Description |
|---|---|
| Overview | Dataset structure, profiling, descriptive statistics, and missing value visualizations |
| Quality Score | Overall quality score and individual dimension scores |
| Issues and Recommendations | Detected issues and prioritized corrective actions |
| ML Readiness | Baseline models, evaluation metrics, cross-validation, and overfitting analysis |
| AI Advisor | Context-aware AI-generated recommendations |
| Before vs. After | Data cleaning, quality comparison, model comparison, and cleaning action logs |

## Screenshots

### Dataset Overview

![Dataset Overview](screenshots/overview.png)

### Data Quality Assessment

![Data Quality Assessment](screenshots/score.png)

### Before vs. After Comparison

![Before vs After Comparison](screenshots/before_after.png)

### ML Readiness

![ML readiness](screenshots/ml_readiness.png)

### Recommendations

![Recommendations](screenshots/recommendations.png)

### AI Advice

![AI Advice](screenshots/ai_advice.png)

## System Architecture

```text
                    CSV Dataset
                         |
                         v
                  Data Profiling
                         |
                         v
                 Data Quality Checks
                         |
             +-----------+-----------+
             |                       |
             v                       v
       Quality Scoring        Recommendations
             |                       |
             +-----------+-----------+
                         |
                         v
              Machine Learning Evaluation
                         |
                         v
                 Data Cleaning and
                 Feature Selection
                         |
                         v
                Before vs. After
                   Comparison
                         |
                         v
               Results and AI Advice
```

The application follows a modular architecture that separates data profiling, quality assessment, scoring, recommendation generation, machine learning evaluation, data cleaning, and AI integration.

## Data Quality Scoring Framework

The overall data quality score is calculated using a weighted average of the available quality dimensions.

| Dimension | Weight | Description |
|---|---:|---|
| Completeness | 5 | Measures the proportion of non-missing dataset values. |
| Uniqueness | 2 | Measures the proportion of records that are not duplicates. |
| Consistency | 2 | Measures the proportion of columns without detected consistency issues. |
| Validity | 1 | Measures the proportion of non-missing numeric values not flagged as potential outliers. |
| Balance | 2 | Measures the relationship between minority and majority target class frequencies. |

### Dimension Calculations

**Completeness**

```text
Completeness = 1 - (Missing Cells / Total Cells)
```

**Uniqueness**

```text
Uniqueness = 1 - (Duplicate Rows / Total Rows)
```

**Consistency**

```text
Consistency = 1 - (Inconsistent Columns / Total Columns)
```

Inconsistent columns include detected constant columns, potentially mixed-type columns, and user-confirmed numeric-string inconsistencies.

A column with multiple consistency issues is counted only once.

**Validity**

```text
Validity = 1 - (Potential Numeric Outliers /
                Non-Missing Numeric Values)
```

Outliers are identified using the IQR method.

```text
IQR = Q3 - Q1

Lower Bound = Q1 - 1.5 × IQR
Upper Bound = Q3 + 1.5 × IQR
```

Values outside these boundaries are flagged as potential outliers.

Binary numerical columns are excluded from IQR-based outlier detection to reduce inappropriate outlier flags.

Potential outliers are not necessarily invalid values and may represent legitimate observations.

**Balance**

```text
Balance = Minority Class Count / Majority Class Count
```

For multiclass classification, the smallest and largest class frequencies are used.

The balance dimension is not applicable to regression problems or assessments without a selected classification target.

### Overall Quality Score

```text
Quality Score =
100 × Sum(Weight × Dimension Score)
      / Sum(Applicable Weights)
```

Unavailable dimensions are excluded from both the numerator and denominator.

### Quality Classification

| Score Range | Classification |
|---|---|
| 80–100 | High |
| 60 to below 80 | Medium |
| Below 60 | Low |

The scoring framework is heuristic. Its weights and classification thresholds are manually defined and have not been statistically calibrated against an external data quality benchmark.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and profiling |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning, preprocessing, and evaluation |
| Streamlit | Interactive web application |
| Google GenAI SDK | Google Gemini integration |
| Git and GitHub | Version control and project hosting |

## Installation

### Prerequisites

- Python 3.13.1
- pip
- Git

A Google Gemini API key is optional and is only required for Gemini-generated advice.

### Reproducibility

Package versions are pinned in `requirements.txt`.

All reported experiments use a fixed random seed of 42.

### Step 1: Clone the Repository

```bash
git clone https://github.com/NishitK741/intelligent-data-quality-analyzer.git
cd intelligent-data-quality-analyzer
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

**Windows (Command Prompt):**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

The requirements file contains the pinned package versions from the development environment.

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in the browser, typically at:

```text
http://localhost:8501
```

## Usage

1. Launch the Streamlit application.
2. Upload a CSV dataset using the sidebar.
3. Select a target column for machine learning evaluation.
4. Select or automatically detect the machine learning problem type.
5. Review the dataset overview and descriptive statistics.
6. Examine the overall quality score and individual quality dimensions.
7. Review detected issues and prioritized recommendations.
8. Confirm potential numeric-string columns where appropriate.
9. Confirm identifier columns for machine learning exclusion where appropriate.
10. Run the baseline machine learning evaluation.
11. Run the before-and-after cleaning comparison.
12. Review model performance, cross-validation results, and cleaning action logs.
13. Download recommendations, evaluation metrics, or the cleaned dataset as required.

### Optional: AI Advisor Setup

1. Visit [Google AI Studio](https://aistudio.google.com/apikey).
2. Create a Gemini API key.
3. Enter the API key in the application's sidebar.
4. Navigate to the AI Advisor tab.
5. Generate AI-powered recommendations.

Do not hardcode API keys into the source code or commit them to GitHub.

## Experimental Evaluation

The application was evaluated using real-world datasets and controlled synthetic test cases to investigate its functionality and the relationship between data quality and machine learning performance.

All numerical results reported below were obtained from actual application executions and development tests.

### Experimental Methodology

The evaluation process included:

- Dataset profiling and quality assessment
- Detection of potential data quality issues
- Baseline machine learning evaluation
- Rule-based data cleaning
- User-confirmed identifier exclusion
- Before-and-after evaluation using the same held-out testing partition
- Five-fold cross-validation
- Analysis of training-testing performance gaps

Macro F1 Score is emphasized in classification experiments because it gives equal importance to each class, making it useful when evaluating imbalanced datasets.

<details>
<summary><strong>Experiment 1: Telco Customer Churn</strong></summary>

The Telco Customer Churn dataset was used to evaluate hidden missing values, numeric-string detection, identifier exclusion, class imbalance, and classification performance.

#### Dataset Characteristics

| Property | Value |
|---|---:|
| Total rows | 7,043 |
| Total columns | 21 |
| Missing values after whitespace normalization | 11 |
| Duplicate rows | 0 |
| Training rows | 4,930 |
| Testing rows | 2,113 |
| Class imbalance ratio | 2.77:1 |
| Target column | Churn |
| Potential identifier | customerID |
| Numeric-string column | TotalCharges |

#### Detected Issues

- The `TotalCharges` column contained numerical values stored as text.
- Eleven whitespace-only entries were identified as missing values.
- The `customerID` column contained unique customer identifiers.
- The target variable exhibited class imbalance.

#### Cleaning Operations

- Converted 7,032 non-missing `TotalCharges` values to numeric format.
- Introduced zero additional missing values during conversion.
- Imputed 11 missing values using the training median of 1389.2.
- Excluded `customerID` from machine learning features in the identifier exclusion experiment.
- Preserved all 7,043 rows and 21 dataset columns.

#### Data Quality Results

| Dimension | Before (%) | After (%) |
|---|---:|---:|
| Completeness | 99.99 | 100.00 |
| Uniqueness | 100.00 | 100.00 |
| Consistency | 95.24 | 100.00 |
| Validity | 100.00 | 100.00 |
| Balance | 36.12 | 36.12 |

| Metric | Before | After |
|---|---:|---:|
| Overall quality score | 88.56 | 89.35 |
| Quality improvement | — | +0.79 |

#### Experiment A: Original Baseline

The original dataset was evaluated without explicit cleaning or identifier exclusion, while retaining the standard model preprocessing pipeline.

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.8003 | 0.7295 |
| Random Forest | 0.7899 | 0.6994 |

#### Experiment B: Cleaning Without Identifier Exclusion

The numeric-string inconsistency and missing values were corrected while retaining all 20 machine learning input features.

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.8088 | 0.7417 |
| Random Forest | 0.7937 | 0.7044 |

Both models demonstrated improved held-out Macro F1 following cleaning.

#### Experiment C: Cleaning With Identifier Exclusion

The same cleaning operations were applied, and `customerID` was excluded from machine learning features.

The feature count decreased from 20 to 19.

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.8088 | 0.7414 |
| Random Forest | 0.7870 | 0.7061 |

#### Combined Experiment Results

| Model | Metric | Original | Cleaning Only | Cleaning + ID Exclusion |
|---|---|---:|---:|---:|
| Logistic Regression | Accuracy | 0.8003 | 0.8088 | 0.8088 |
| Logistic Regression | Macro F1 | 0.7295 | 0.7417 | 0.7414 |
| Random Forest | Accuracy | 0.7899 | 0.7937 | 0.7870 |
| Random Forest | Macro F1 | 0.6994 | 0.7044 | 0.7061 |

#### Five-Fold Cross-Validation

Values are reported as mean ± standard deviation.

| Model | Original Macro F1 | Cleaning Only | Cleaning + ID Exclusion |
|---|---:|---:|---:|
| Logistic Regression | 0.7276 ± 0.0217 | 0.7294 ± 0.0206 | 0.7295 ± 0.0205 |
| Random Forest | 0.6916 ± 0.0198 | 0.6956 ± 0.0190 | 0.7052 ± 0.0170 |

#### Interpretation

The Telco experiment demonstrated that correcting numeric-string inconsistencies and missing values improved the overall quality score and held-out Macro F1 for both classification models.

Identifier exclusion produced mixed effects. Logistic Regression's held-out Macro F1 decreased slightly relative to the cleaning-only experiment, while Random Forest's Macro F1 improved further despite a decrease in accuracy.

Random Forest also demonstrated improved mean cross-validation Macro F1 following cleaning and identifier exclusion.

These results highlight the importance of evaluating multiple performance metrics rather than relying exclusively on accuracy.

The observed differences are experimental results and do not establish statistical significance.

</details>

<details>
<summary><strong>Experiment 2: Titanic Dataset</strong></summary>

The Titanic dataset was used to evaluate missing value detection, high-cardinality features, potential mixed-type inconsistencies, identifier detection, and the impact of imputation on machine learning performance.

#### Dataset Characteristics

| Property | Value |
|---|---:|
| Total rows | 891 |
| Total columns | 12 |
| Missing cells | 866 |
| Duplicate rows | 0 |
| Training rows | 623 |
| Testing rows | 268 |
| Target column | Survived |
| Class imbalance ratio | 1.61:1 |
| Potential identifier | PassengerId |
| Potential numeric outliers | 386 |

#### Detected Missing Values

| Column | Missing Values | Missing Percentage |
|---|---:|---:|
| Age | 177 | 19.87% |
| Cabin | 687 | 77.10% |
| Embarked | 2 | 0.22% |
| Total | 866 | — |

The application also detected:

- A potential mixed-type inconsistency in `Ticket`.
- High cardinality in `Name`.
- A potential identifier in `PassengerId` with 100% uniqueness.
- Potential numeric outliers in `Age`, `Fare`, `SibSp`, and `Parch`.
- Eleven prioritized recommendations.

#### Cleaning Operations

| Column | Operation | Values Filled | Training-Derived Value |
|---|---|---:|---|
| Age | Median imputation | 177 | 29.0 |
| Cabin | Mode imputation | 687 | F33 |
| Embarked | Mode imputation | 2 | S |

No identifiers were excluded in this cleaning-only experiment.

All 891 rows and 12 columns were preserved.

#### Data Quality Results

| Dimension | Before (%) | After (%) |
|---|---:|---:|
| Completeness | 91.90 | 100.00 |
| Uniqueness | 100.00 | 100.00 |
| Consistency | 91.67 | 91.67 |
| Validity | 93.63 | 92.93 |
| Balance | 62.30 | 62.30 |

| Metric | Before | After |
|---|---:|---:|
| Overall quality score | 88.42 | 91.74 |
| Quality improvement | — | +3.32 |

#### Machine Learning Results

| Model | Metric | Before | After |
|---|---|---:|---:|
| Logistic Regression | Accuracy | 0.8022 | 0.8022 |
| Logistic Regression | Macro Precision | 0.7908 | 0.7908 |
| Logistic Regression | Macro Recall | 0.7938 | 0.7938 |
| Logistic Regression | Macro F1 | 0.7922 | 0.7922 |
| Random Forest | Accuracy | 0.7910 | 0.7910 |
| Random Forest | Macro Precision | 0.7812 | 0.7812 |
| Random Forest | Macro Recall | 0.7719 | 0.7719 |
| Random Forest | Macro F1 | 0.7757 | 0.7757 |

#### Five-Fold Cross-Validation

| Model | Metric | Before | After |
|---|---|---:|---:|
| Logistic Regression | Accuracy | 0.8059 ± 0.0437 | 0.8059 ± 0.0437 |
| Logistic Regression | Macro F1 | 0.7912 ± 0.0489 | 0.7912 ± 0.0489 |
| Random Forest | Accuracy | 0.8364 ± 0.0370 | 0.8364 ± 0.0370 |
| Random Forest | Macro F1 | 0.8219 ± 0.0403 | 0.8219 ± 0.0403 |

#### Overfitting Analysis

| Model | Training F1 | Testing F1 | Train-Test Gap |
|---|---:|---:|---:|
| Logistic Regression | 0.9198 | 0.7922 | 0.1276 |
| Random Forest | 1.0000 | 0.7757 | 0.2243 |

Both models were flagged for potential overfitting.

#### Interpretation

The Titanic experiment demonstrated that improving data completeness does not necessarily improve machine learning performance.

Although all 866 missing feature values were imputed and the quality score increased by 3.32 points, held-out and cross-validation performance remained unchanged.

This is consistent with the baseline machine learning pipeline already performing median and mode imputation during preprocessing.

The validity score decreased slightly after imputation because changing a feature's distribution can affect IQR-based outlier detection.

Additionally, imputing a highly incomplete column such as `Cabin` with a single mode value improves measured completeness but does not guarantee that the imputed values are semantically accurate.

The experiment highlights the distinction between statistical data quality indicators and predictive model performance.

</details>

<details>
<summary><strong>Experiment 3: Taiwan Credit Card Default Dataset</strong></summary>

The Taiwan Credit Card Default dataset was used to evaluate the application on a larger dataset containing numerical features, class imbalance, potential outliers, and an identifier column.

#### Dataset Characteristics

| Property | Value |
|---|---:|
| Total rows | 30,000 |
| Total columns | 25 |
| Missing cells | 0 |
| Duplicate rows | 0 |
| Estimated memory usage | 5.72 MB |
| Training rows | 21,000 |
| Testing rows | 9,000 |
| Class imbalance ratio | 3.52:1 |
| Target column | default.payment.next.month |
| Potential identifier | ID |
| Potential numeric outliers | 54,455 |

#### Detected Issues

- A potential identifier column (`ID`) with 100% uniqueness.
- Significant target class imbalance.
- Potential IQR-based outliers in financial and repayment-related features.
- No missing values.
- No duplicate records.
- No constant columns.
- No mixed-type columns.

The application generated 23 prioritized recommendations:

| Severity | Count |
|---|---:|
| High | 5 |
| Medium | 15 |
| Low | 3 |

#### Cleaning and Feature Selection

- No duplicate training rows required removal.
- The `ID` column was excluded from machine learning features.
- Outlier capping was not applied.
- All 30,000 rows and 25 dataset columns were preserved.
- The machine learning feature count decreased from 24 to 23.

#### Data Quality Results

| Dimension | Before (%) | After (%) |
|---|---:|---:|
| Completeness | 100.00 | 100.00 |
| Uniqueness | 100.00 | 100.00 |
| Consistency | 100.00 | 100.00 |
| Validity | 92.74 | 92.74 |
| Balance | 28.40 | 28.40 |

| Metric | Before | After |
|---|---:|---:|
| Overall quality score | 87.46 | 87.46 |
| Quality improvement | — | 0.00 |

#### Machine Learning Results

| Model | Metric | Before | After |
|---|---|---:|---:|
| Logistic Regression | Accuracy | 0.8084 | 0.8083 |
| Logistic Regression | Macro Precision | 0.7579 | 0.7573 |
| Logistic Regression | Macro Recall | 0.6035 | 0.6035 |
| Logistic Regression | Macro F1 | 0.6202 | 0.6201 |
| Random Forest | Accuracy | 0.8172 | 0.8126 |
| Random Forest | Macro Precision | 0.7477 | 0.7369 |
| Random Forest | Macro Recall | 0.6559 | 0.6493 |
| Random Forest | Macro F1 | 0.6799 | 0.6719 |

#### Five-Fold Cross-Validation

| Model | Metric | Before | After |
|---|---|---:|---:|
| Logistic Regression | Accuracy | 0.8121 ± 0.0042 | 0.8120 ± 0.0044 |
| Logistic Regression | Macro F1 | 0.6301 ± 0.0114 | 0.6297 ± 0.0117 |
| Random Forest | Accuracy | 0.8182 ± 0.0019 | 0.8192 ± 0.0031 |
| Random Forest | Macro F1 | 0.6832 ± 0.0049 | 0.6857 ± 0.0064 |

#### Overfitting Analysis After Identifier Exclusion

| Model | Training F1 | Testing F1 | Train-Test Gap |
|---|---:|---:|---:|
| Logistic Regression | 0.6304 | 0.6201 | 0.0103 |
| Random Forest | 0.9992 | 0.6719 | 0.3273 |

Logistic Regression did not exceed the implemented overfitting threshold.

Random Forest was flagged for potential overfitting despite achieving the highest held-out Macro F1.

#### Interpretation

The Taiwan experiment demonstrated that identifier exclusion does not necessarily improve predictive performance.

The overall quality score remained unchanged because identifier exclusion is a feature-selection operation rather than a direct data quality correction.

Both models experienced slight decreases in held-out Macro F1 following identifier exclusion. However, Random Forest demonstrated a small improvement in mean cross-validation Macro F1.

The experiment also highlights a limitation of generic IQR-based outlier detection. Financial observations and ordinal repayment-status codes may be statistically unusual without being erroneous.

The 54,455 potential outlier flags represent flagged numeric values, not 54,455 invalid records.

The application successfully completed profiling, quality assessment, classification evaluation, cross-validation, and before-and-after comparison on the 30,000-row dataset.

</details>

<details>
<summary><strong>Experiment 4: Controlled Corruption of the Iris Dataset</strong></summary>

A controlled corruption experiment was conducted using the Iris dataset to evaluate the application's ability to detect and correct deliberately introduced data quality issues.

The corrupted dataset included:

- Duplicate records
- Missing numerical values
- A constant feature column

#### Cleaning Operations

| Operation | Result |
|---|---|
| Duplicate removal | 6 duplicate training rows removed |
| Constant column removal | 1 constant column removed |
| Median imputation | 15 missing sepal length values filled |
| Training median | 6.0 |

#### Data Quality Results

| Metric | Before | After |
|---|---:|---:|
| Overall quality score | 92.64 | 97.63 |
| Quality improvement | — | +4.99 |

#### Machine Learning Results

| Model | Metric | Before | After |
|---|---|---:|---:|
| Logistic Regression | Accuracy | 0.9200 | 0.9200 |
| Logistic Regression | Macro F1 | 0.9107 | 0.9107 |
| Random Forest | Accuracy | 0.9200 | 0.9200 |
| Random Forest | Macro F1 | 0.9107 | 0.9107 |

#### Five-Fold Cross-Validation

| Model | Metric | Before | After |
|---|---|---:|---:|
| Logistic Regression | Accuracy | 0.9800 ± 0.0400 | 0.9800 ± 0.0400 |
| Logistic Regression | Macro F1 | 0.9794 ± 0.0413 | 0.9794 ± 0.0413 |
| Random Forest | Accuracy | 0.9514 ± 0.0548 | 0.9514 ± 0.0548 |
| Random Forest | Macro F1 | 0.9501 ± 0.0562 | 0.9501 ± 0.0562 |

#### Interpretation

The controlled corruption experiment demonstrated that the application could detect and correct multiple deliberately introduced data quality issues.

The quality score increased by 4.99 points while held-out and cross-validation performance remained unchanged.

This demonstrates that successful data cleaning can improve measured dataset quality without necessarily producing an immediate improvement in predictive performance.

</details>

### Additional Dataset Validation

The application was also evaluated using the original Iris dataset and a House Prices dataset during development.

| Dataset | Quality Score | Evaluation Type |
|---|---:|---|
| Original Iris | 99.96 | Classification |
| House Prices | 96.39 | Regression |

These evaluations provided additional functional coverage for classification, regression, and dataset profiling.

Detailed before-and-after regression results are not reported here because a complete corresponding experimental record is not included.

## Summary of Experimental Results

See the [Key Results](#key-results) section for the overall data quality improvement and held-out Macro F1 comparison across the four experiments.

## Key Findings

The experimental evaluation revealed several important findings:

1. **Data quality improvement does not guarantee machine learning improvement.**  
   The Titanic and corrupted Iris datasets demonstrated improved quality scores without changes in model performance.

2. **Correcting data type inconsistencies may improve predictive performance.**  
   In the Telco Customer Churn experiment, correcting the `TotalCharges` data type and imputing missing values produced a modest improvement in held-out Macro F1 (approximately +0.012 for Logistic Regression). This gain is smaller than the fold-to-fold cross-validation standard deviation (approximately 0.02), so the improvement should be treated as suggestive rather than conclusive.

   `TotalCharges` was treated as a categorical feature in the original preprocessing pipeline.

3. **Identifier exclusion produces dataset-dependent results.**  
   Excluding identifiers improved some metrics in the Telco experiment but slightly reduced held-out performance in the Taiwan experiment.

4. **Accuracy alone is insufficient for imbalanced classification.**  
   Macro F1, precision, and recall provided additional insights that were not always reflected in accuracy.

5. **Cross-validation provides additional evidence about model generalization.**  
   Held-out performance and mean cross-validation performance did not always change in the same direction.

6. **High data quality does not guarantee the absence of overfitting.**  
   Several models demonstrated substantial training-testing performance gaps despite receiving high dataset quality scores.

7. **Statistical anomalies are not necessarily data errors.**  
   IQR-based outlier detection flagged legitimate observations that require domain-specific interpretation.

8. **Data quality and feature selection should be evaluated separately.**  
   Removing an identifier from machine learning features can change predictive performance without changing the quality of the underlying dataset.

## Functional Testing

In addition to dataset-level experiments, individual modules were tested using controlled development test cases.

| Test | Result |
|---|---|
| Numeric-string detection | Passed |
| Confirmed numeric-string scoring | Passed |
| Numeric-string recommendation generation | Passed |
| Identifier detection | Passed |
| Identifier target-column protection | Passed |
| Identifier false-positive prevention | Passed |
| Small dataset identifier protection | Passed |
| Identifier recommendation generation | Passed |
| Duplicate recommendation prevention | Passed |
| Classification feature exclusion | Passed |
| Regression feature exclusion | Passed |
| Invalid feature exclusion validation | Passed |
| Target-column exclusion prevention | Passed |
| Original dataset preservation | Passed |
| Controlled data cleaning | Passed |
| Before-and-after comparison | Passed |
| Gemini API integration | Passed |

These results represent development-level functional tests and do not constitute exhaustive software verification or formal benchmark validation.

## Project Structure

```text
intelligent-data-quality-analyzer/
│
├── app.py
├── profiler.py
├── quality_checks.py
├── scoring.py
├── recommender.py
├── ml_baseline.py
├── cleaner.py
├── llm_advisor.py
├── requirements.txt
├── README.md
├── test_*.py
└── screenshots/
    ├── overview.png
    ├── score.png
    ├── before_after.png
    ├── ml_readiness.png
    ├── recommendations.png
    └──ai_advice.png
```

### Module Responsibilities

| File | Responsibility |
|---|---|
| app.py | Streamlit interface, user interaction, and result visualization |
| profiler.py | CSV loading, missing value normalization, and dataset profiling |
| quality_checks.py | Detection of potential data quality issues |
| scoring.py | Weighted data quality score calculation |
| recommender.py | Prioritized recommendation generation |
| ml_baseline.py | Classification, regression, preprocessing, cross-validation, and overfitting analysis |
| cleaner.py | Rule-based cleaning and before-and-after evaluation |
| llm_advisor.py | Gemini integration and template-based advice |
| requirements.txt | Python package dependencies |
| test_*.py | Functional development tests |
| screenshots/ | Application screenshots |

## Data Leakage Prevention

The application incorporates several practices intended to reduce data leakage during machine learning evaluation:

- Splitting the dataset before fitting model preprocessing operations.
- Deriving numerical imputation values from training data.
- Deriving categorical imputation values from training data.
- Fitting feature scaling on training data.
- Fitting categorical encoders on training data.
- Deriving optional outlier capping boundaries from training data.
- Independently fitting cleaning and preprocessing within cross-validation folds.
- Preserving the held-out testing partition during before-and-after comparison.
- Grouping identical full records during evaluation splitting to reduce exact duplicate leakage.
- Excluding user-confirmed identifiers from selected model evaluations.
- Protecting the target column from feature exclusion.

These measures reduce common forms of preprocessing-related data leakage but do not guarantee protection against every possible leakage mechanism.

Dataset-wide profiling and user-driven feature selection may still introduce information into evaluation decisions. Domain-specific target leakage and entity-level or temporal leakage require additional investigation.

## Limitations

- The application currently supports CSV files only.
- Data quality scoring weights and classification thresholds are manually defined.
- The quality score has not been validated against an external standardized data quality benchmark.
- Generic IQR-based outlier detection may incorrectly flag legitimate observations or ordinal categorical values.
- Mixed-type detection may flag valid alphanumeric columns, such as ticket numbers.
- Identifier detection is heuristic and may miss identifiers with unconventional names or repeated values.
- Identifier confidence levels are not calibrated probabilities.
- Automatic problem-type inference may require manual correction.
- Median and mode imputation may not preserve complex feature relationships or accurately represent missing information.
- The current application detects class imbalance and recommends corrective strategies but does not automatically apply class balancing.
- The Balance dimension penalizes ordinary class imbalance heavily; for example, a 2.77:1 imbalance ratio (Telco) yields a Balance score of only 36.12%, which lowers every overall score for imbalanced targets even when the data is otherwise clean.
- The machine learning evaluation uses a limited set of baseline models without comprehensive hyperparameter optimization.
- The overfitting threshold is heuristic.
- Combined cleaning and feature-selection experiments do not automatically isolate the contribution of each operation.
- The evaluation-preserving cleaned export may retain duplicate records outside the training partition or rows with missing target values.
- Selecting the best baseline using held-out test performance is exploratory and is not equivalent to independent final model validation.
- Small differences in experimental performance have not been subjected to statistical significance testing.
- The application has been evaluated on datasets containing up to 30,000 rows in the reported experiments, but comprehensive scalability benchmarking has not been conducted.
- AI-generated recommendations depend on external API availability, usage limits, and response reliability.
- AI-generated advice requires human review.

## Future Work

Potential improvements include:

- Support for Excel, JSON, Parquet, and database sources.
- User-configurable quality scoring weights.
- Domain-specific data validation rules.
- Improved semantic data type detection.
- More advanced identifier and target leakage detection.
- Improved handling of ordinal and categorical numeric features.
- Advanced missing value imputation techniques.
- Automated class imbalance handling using training-only resampling or class weighting.
- Additional classification and regression algorithms.
- Hyperparameter optimization.
- Feature importance and model explainability.
- Automated isolation of individual cleaning effects.
- Statistical significance testing of model performance differences.
- Larger-scale dataset processing and performance benchmarking.
- Improved AI-generated explanations incorporating experimental comparisons.
- Automated data quality report generation.

## Datasets

The experiments used publicly available datasets and controlled modifications of the Iris dataset.

| Dataset | Source |
|---|---|
| Telco Customer Churn | [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Titanic | [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data) |
| Taiwan Credit Card Default | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) |
| Taiwan Credit Card Default — CSV version | [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) |
| Iris | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) |
| House Prices | [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) |

The corrupted Iris dataset was created for controlled testing by introducing data quality issues into the original dataset.

Users should obtain datasets from their respective sources and comply with the applicable licensing and usage conditions.

## References

### Research Inspiration

1. Abdelaal, M. et al. (2025). *DataLens: ML-Oriented Interactive Tabular Data Quality Dashboard.* CIDR 2025.

2. Al-Toq, R., and Almaslukh, A. (2025). *DQMAF: Data Quality Modeling and Assessment Framework.* Information, 16, 911.

### Technical Documentation

- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Google Gemini API Documentation](https://ai.google.dev/gemini-api/docs)

## Conclusion

The Intelligent Data Quality Analyzer provides an integrated framework for automated dataset profiling, data quality assessment, recommendation generation, machine learning evaluation, and before-and-after cleaning comparison.

The application was evaluated on datasets with different characteristics, including missing values, numeric-string inconsistencies, class imbalance, potential outliers, irrelevant identifiers, duplicate records, and constant columns.

Experimental results demonstrated that improvements in measured data quality do not always translate into improvements in predictive performance. While the Telco Customer Churn experiment demonstrated improvements in Macro F1, the Titanic and corrupted Iris experiments showed unchanged model performance despite improved quality scores. The Taiwan Credit Card Default experiment demonstrated mixed effects following identifier exclusion.

These findings emphasize the importance of evaluating data quality and machine learning performance together rather than assuming that a higher quality score guarantees a better model.

The application provides a practical decision-support tool for identifying potential data quality issues and investigating their relationship with machine learning readiness.

## Author

**Nishit Kumble**

M.S. in Artificial Intelligence  
Lawrence Technological University

GitHub: [NishitK741](https://github.com/NishitK741)

## Acknowledgments

This project was developed as part of graduate-level academic work in Artificial Intelligence, with a focus on data quality assessment, machine learning readiness, and empirical evaluation of data cleaning techniques.