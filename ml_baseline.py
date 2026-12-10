
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.base import clone


RANDOM_STATE = 42
SAMPLING_LIMIT = 100000
OVERFITTING_THRESHOLD = 0.10
CV_FOLDS = 5


def detect_problem_type(y):
    """Infer classification or regression from the target."""

    y = y.dropna()

    if y.empty:
        raise ValueError("Target contains no valid values.")

    if not pd.api.types.is_numeric_dtype(y):
        return "classification"

    if y.nunique() <= 20:
        return "classification"

    return "regression"


def prepare_evaluation_data(
    df,
    target_column,
    problem_type="auto",
    random_state=RANDOM_STATE,
    sampling_limit=SAMPLING_LIMIT
):
    """
    Prepare labeled data and generate one shared split.

    Exact duplicate records are assigned to the same
    partition to prevent train-test duplicate leakage.
    """

    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    data = df.copy().reset_index(drop=True)

    data = data.dropna(subset=[target_column])

    if data.empty:
        raise ValueError("No valid target observations.")

    if problem_type == "auto":
        problem_type = detect_problem_type(
            data[target_column]
        )

    if problem_type not in ("classification", "regression"):
        raise ValueError("Invalid problem type.")

    if problem_type == "regression":

        data[target_column] = pd.to_numeric(
            data[target_column],
            errors="coerce"
        )

        data = data.replace(
            {target_column: {np.inf: np.nan, -np.inf: np.nan}}
        ).dropna(subset=[target_column])

    rows_before_sampling = len(data)

    if len(data) > sampling_limit:

        if problem_type == "classification":

            data, _ = train_test_split(
                data,
                train_size=sampling_limit,
                random_state=random_state,
                stratify=data[target_column]
            )

        else:

            data = data.sample(
                n=sampling_limit,
                random_state=random_state
            )

    if len(data) < 10:
        raise ValueError("At least 10 valid rows are required.")

    # Group identical records before splitting.
    groups = pd.util.hash_pandas_object(
        data,
        index=False
    )

    representatives = data.loc[
        ~groups.duplicated()
    ]

    representative_groups = groups.loc[
        representatives.index
    ]

    stratify = (
        representatives[target_column]
        if problem_type == "classification"
        else None
    )

    if problem_type == "classification":

        if representatives[target_column].nunique() < 2:
            raise ValueError(
                "Classification requires at least two classes."
            )

    train_groups, test_groups = train_test_split(
        representative_groups.to_numpy(),
        test_size=0.30,
        random_state=random_state,
        stratify=stratify
    )

    train_idx = data.index[
        groups.isin(train_groups)
    ]

    test_idx = data.index[
        groups.isin(test_groups)
    ]

    metadata = {
        "original_rows": len(df),
        "rows_before_sampling": rows_before_sampling,
        "missing_target_rows": len(df) - rows_before_sampling,
        "sampled": rows_before_sampling > sampling_limit,
        "sampling_limit": sampling_limit
    }

    return data, train_idx, test_idx, problem_type, metadata


def prepare_features(train, test, target_column, excluded_columns=None):
    """
    Select usable features based on training data only.
    Normalize categorical values for sklearn.
    """

    # Cleaning may already have removed a confirmed feature.
    excluded = set(excluded_columns or [])
    columns_to_drop = [target_column] + [
        col for col in train.columns
        if col in excluded and col != target_column
    ]
    X_train = train.drop(columns=columns_to_drop).copy()
    X_test = test.drop(columns=columns_to_drop).copy()

    dropped_features = [
        col for col in X_train.columns
        if X_train[col].isna().all()
    ]

    X_train = X_train.drop(columns=dropped_features)
    X_test = X_test.drop(columns=dropped_features)

    if X_train.shape[1] == 0:
        raise ValueError("No usable model features remain.")

    numeric_features = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = [
        col for col in X_train.columns
        if col not in numeric_features
    ]

    for col in numeric_features:

        X_train[col] = pd.to_numeric(
            X_train[col], errors="coerce"
        ).astype(float).replace([np.inf, -np.inf], np.nan)

        X_test[col] = pd.to_numeric(
            X_test[col], errors="coerce"
        ).astype(float).replace([np.inf, -np.inf], np.nan)

    for col in categorical_features:

        for frame in (X_train, X_test):

            frame[col] = frame[col].map(
                lambda value: (
                    str(value) if pd.notna(value) else np.nan
                )
            ).astype(object)

    return (
        X_train,
        X_test,
        numeric_features,
        categorical_features,
        dropped_features
    )


def build_preprocessor(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


def get_models(problem_type, random_state):

    if problem_type == "classification":

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=random_state
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                n_jobs=-1
            )
        }

    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1
        )
    }


def calculate_metrics(y_true, y_pred, problem_type):

    if problem_type == "classification":

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),

            "precision_macro": precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            ),

            "recall_macro": recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            ),

            "f1_macro": f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        }

    else:

        metrics = {
            "r2": r2_score(y_true, y_pred),

            "mae": mean_absolute_error(
                y_true, y_pred
            ),

            "rmse": np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        }

    return {
        name: round(float(value), 4)
        for name, value in metrics.items()
    }


def fit_and_evaluate(
    train,
    test,
    target_column,
    problem_type,
    model,
    excluded_columns=None
):

    (
        X_train,
        X_test,
        numeric_features,
        categorical_features,
        dropped_features
    ) = prepare_features(
        train, test, target_column,
        excluded_columns=excluded_columns
    )

    y_train = train[target_column]
    y_test = test[target_column]

    pipeline = Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                numeric_features,
                categorical_features
            )
        ),
        ("model", clone(model))
    ])

    pipeline.fit(X_train, y_train)

    train_metrics = calculate_metrics(
        y_train,
        pipeline.predict(X_train),
        problem_type
    )

    test_metrics = calculate_metrics(
        y_test,
        pipeline.predict(X_test),
        problem_type
    )

    return (
        train_metrics,
        test_metrics,
        dropped_features,
        X_train.shape[1]
    )


def run_cross_validation(
    train,
    target_column,
    problem_type,
    models,
    random_state,
    cleaning_options=None,
    excluded_columns=None
):
    """
    Perform 5-fold CV on the training partition only.

    Each fold independently fits its cleaning and
    preprocessing statistics.
    """

    # Keep identical records together in every fold.
    groups = pd.util.hash_pandas_object(
        train, index=False
    )

    representatives = train.loc[
        ~groups.duplicated()
    ]

    unique_groups = groups.loc[
        representatives.index
    ].to_numpy()

    y = representatives[target_column]

    if problem_type == "classification":

        if y.value_counts().min() < CV_FOLDS:
            return None, (
                "5-fold CV requires at least five distinct "
                "training records in every class."
            )

        splitter = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=random_state
        )

        splits = splitter.split(representatives, y)

    else:

        if len(representatives) < 10:
            return None, "Insufficient rows for regression CV."

        splitter = KFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=random_state
        )

        splits = splitter.split(representatives)

    fold_results = {
        name: [] for name in models
    }

    for fit_positions, validation_positions in splits:

        fit_idx = train.index[
            groups.isin(unique_groups[fit_positions])
        ]

        validation_idx = train.index[
            groups.isin(unique_groups[validation_positions])
        ]

        fold_data = train.copy()

        if cleaning_options is not None:

            from cleaner import clean_data

            fold_data, _ = clean_data(
                fold_data,
                target_column,
                train_idx=fit_idx,
                preserve_idx=validation_idx,
                **cleaning_options
            )

        fold_train = fold_data.loc[
            fit_idx.intersection(fold_data.index)
        ]

        fold_validation = fold_data.loc[validation_idx]

        for name, model in models.items():

            _, metrics, _, _ = fit_and_evaluate(
                fold_train,
                fold_validation,
                target_column,
                problem_type,
                model,
                excluded_columns=excluded_columns
            )

            fold_results[name].append(metrics)

    results = {}

    for name, folds in fold_results.items():

        results[name] = {
            metric: {
                "mean": round(
                    float(np.mean([
                        fold[metric] for fold in folds
                    ])), 4
                ),
                "std": round(
                    float(np.std([
                        fold[metric] for fold in folds
                    ], ddof=0)), 4
                )
            }
            for metric in folds[0]
        }

    return results, None


def run_ml_baseline(
    df,
    target_column,
    problem_type="auto",
    train_idx=None,
    test_idx=None,
    cleaning_options=None,
    random_state=RANDOM_STATE,
    sampling_limit=SAMPLING_LIMIT,
    excluded_columns=None
):
    """
    Train and evaluate baseline models.

    Optional explicit indices allow fair before/after
    comparisons on identical held-out observations.
    """

    if isinstance(excluded_columns, str):
        excluded_columns = [excluded_columns]
    excluded_columns = list(dict.fromkeys(
        excluded_columns if excluded_columns is not None else []
    ))

    if target_column in excluded_columns:
        raise ValueError("Cannot exclude the target column.")

    unknown = [col for col in excluded_columns if col not in df.columns]
    if unknown:
        raise ValueError(f"Unknown excluded columns: {unknown}")

    if not any(col != target_column and col not in excluded_columns
               for col in df.columns):
        raise ValueError("No usable model features remain.")

    if train_idx is None and test_idx is None:

        (
            data,
            train_idx,
            test_idx,
            problem_type,
            metadata
        ) = prepare_evaluation_data(
            df,
            target_column,
            problem_type,
            random_state,
            sampling_limit
        )

    elif train_idx is not None and test_idx is not None:

        data = df.copy()

        train_idx = pd.Index(train_idx)
        test_idx = pd.Index(test_idx)

        if not data.index.is_unique:
            raise ValueError("DataFrame index must be unique.")

        if len(train_idx.intersection(test_idx)):
            raise ValueError("Training and test rows overlap.")

        data = data.loc[train_idx.append(test_idx)]

        if data[target_column].isna().any():
            raise ValueError("Evaluation targets cannot be missing.")

        if problem_type == "auto":
            problem_type = detect_problem_type(
                data.loc[train_idx, target_column]
            )

        metadata = {
            "original_rows": len(df),
            "rows_before_sampling": len(data),
            "missing_target_rows": 0,
            "sampled": False,
            "sampling_limit": sampling_limit
        }

    else:

        raise ValueError(
            "Provide both train_idx and test_idx or neither."
        )

    original_train = data.loc[train_idx].copy()

    models = get_models(
        problem_type,
        random_state
    )

    # Cross-validation uses raw training data so that
    # cleaning is independently fitted inside each fold.

    cv_results, cv_warning = run_cross_validation(
        original_train,
        target_column,
        problem_type,
        models,
        random_state,
        cleaning_options,
        excluded_columns=excluded_columns
    )

    cleaning_log = []

    if cleaning_options is not None:

        from cleaner import clean_data

        data, cleaning_log = clean_data(
            data,
            target_column,
            train_idx=train_idx,
            preserve_idx=test_idx,
            **cleaning_options
        )

    train = data.loc[
        train_idx.intersection(data.index)
    ]

    test = data.loc[test_idx]

    gap_metric = (
        "f1_macro"
        if problem_type == "classification"
        else "r2"
    )

    results = {}

    for name, model in models.items():

        (
            train_metrics,
            test_metrics,
            dropped_features,
            features_used
        ) = fit_and_evaluate(
            train,
            test,
            target_column,
            problem_type,
            model,
            excluded_columns=excluded_columns
        )

        gap = round(
            train_metrics[gap_metric]
            - test_metrics[gap_metric],
            4
        )

        results[name] = {
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "gap_metric": gap_metric,
            "train_test_gap": gap,
            "overfitting": gap > OVERFITTING_THRESHOLD,

            "cross_validation": (
                cv_results[name]
                if cv_results is not None
                else None
            )
        }

    best_model = max(
        results,
        key=lambda name: (
            results[name]["test_metrics"][gap_metric]
        )
    )

    imbalance = None

    if problem_type == "classification":

        counts = train[target_column].value_counts()

        ratio = float(counts.max() / counts.min())

        imbalance = {
            "class_counts": {
                str(label): int(count)
                for label, count in counts.items()
            },
            "majority_class": str(counts.idxmax()),
            "minority_class": str(counts.idxmin()),
            "imbalance_ratio": round(ratio, 2),
            "is_imbalanced": ratio >= 2
        }

    return {
        **metadata,

        "problem_type": problem_type,
        "target_column": target_column,
        "rows_used": len(train) + len(test),
        "train_rows": len(train),
        "test_rows": len(test),

        "features_used": features_used,
        "dropped_features": dropped_features,
        "excluded_columns": excluded_columns,

        "random_state": random_state,
        "stratified": problem_type == "classification",

        "class_imbalance": imbalance,
        "overfitting_threshold": OVERFITTING_THRESHOLD,

        "models": results,
        "best_model": best_model,

        "cv_folds": CV_FOLDS,
        "cv_warning": cv_warning,

        "cleaning_log": cleaning_log
    }
