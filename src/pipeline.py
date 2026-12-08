import pandas as pd
from src.ml_engine import train_classification_models
from src.profiler import profile_dataset
from src.statistics import analyze_numerical_features
from agentic_ds.planning.target_detection import infer_problem_type
from src.eda import (
    analyze_missing_values,
    analyze_duplicates,
    analyze_categorical_features,
    analyze_numerical_distributions,
    analyze_correlation,
    analyze_class_balance
)
def load_dataset(file_path):
    """Load CSV dataset."""

    df = pd.read_csv(file_path)

    return df


def detect_target(df):
    """
    Automatically identify a likely target column.
    """

    target_candidates = [
        "target",
        "label",
        "class",
        "churn",
        "outcome",
        "purchased",
        "y"
    ]

    # Exact/common target names
    for column in df.columns:

        if column.lower() in target_candidates:
            return column

    # Fallback:
    # look for low-cardinality columns
    candidates = []

    for column in df.columns:

        unique_count = df[column].nunique()

        if 2 <= unique_count <= 10:

            candidates.append(column)

    if candidates:
        return candidates[-1]

    return None


def detect_id_columns(df):
    """
    Detect columns that are likely identifiers.
    """

    id_columns = []

    for column in df.columns:

        column_lower = column.lower()

        unique_ratio = (
            df[column].nunique()
            / len(df)
        )

        if (
            "id" in column_lower
            and unique_ratio > 0.8
        ):
            id_columns.append(column)

    return id_columns


def clean_dataset(df):
    """
    Perform basic automatic data cleaning.
    """

    df = df.copy()

    
    # Detect ID columns
    
    id_columns = detect_id_columns(df)

    if id_columns:

        df = df.drop(
            columns=id_columns
        )

    
    # Convert numeric-looking strings
   
    for column in df.columns:

        if df[column].dtype == "object":

            converted = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            # Only convert if most values
            # successfully became numeric

            valid_ratio = converted.notna().mean()

            if valid_ratio > 0.9:

                df[column] = converted

    return df, id_columns


def analyze_dataset(file_path):
    """
    Main automated data-science pipeline.
    """

    
    # 1. LOAD
    

    df = load_dataset(file_path)

    original_shape = df.shape


   
    # 2. CLEAN
    
    df, id_columns = clean_dataset(df)


   
    # 3. PROFILE
    

    profile = profile_dataset(df)


    
    # 4. TARGET DETECTION
    
    target_column = detect_target(df)


    # 5. PROBLEM TYPE
   
    problem_type = None

    if target_column:

        problem_type = infer_problem_type(
            df,
            target_column
        )


    
    # 6. STATISTICS
    
    statistics = analyze_numerical_features(
        df
    )
        
    # 7. AUTOMATED EDA
    

    eda = {

        "missing_values":
            analyze_missing_values(df),

        "duplicates":
            analyze_duplicates(df),

        "categorical_features":
            analyze_categorical_features(df),

        "numerical_distributions":
            analyze_numerical_distributions(df),

        "correlation":
            analyze_correlation(df),

        "class_balance":
            analyze_class_balance(
                df,
                target_column
            )
    }

        
    # 7. AUTOMATED EDA


    eda = {

        "missing_values":
            analyze_missing_values(df),

        "duplicates":
            analyze_duplicates(df),

        "categorical_features":
            analyze_categorical_features(df),

        "numerical_distributions":
            analyze_numerical_distributions(df),

        "correlation":
            analyze_correlation(df),

        "class_balance":
            analyze_class_balance(
                df,
                target_column
            )
    }    
    # 7. MACHINE LEARNING
   

    model_results = None
    trained_models = None
    best_model = None

    if (
        target_column is not None
        and problem_type == "classification"
    ):

        (
            model_results,
            trained_models,
            X_train,
            X_test,
            y_train,
            y_test
        ) = train_classification_models(
            df,
            target_column
        )

        best_model_name = (
            model_results.iloc[0]["model"]
        )

        best_model = trained_models[
            best_model_name
        ]


    
       
    # 8. CREATE REPORT
    

    report = {

        "dataset": {
            "original_rows": original_shape[0],
            "original_columns": original_shape[1],
            "final_rows": df.shape[0],
            "final_columns": df.shape[1]
        },

        "cleaning": {
            "removed_id_columns": id_columns
        },

        "profile": profile,

        "target": {
            "column": target_column,
            "problem_type": problem_type
        },

        "statistics": statistics,

        "machine_learning": {
            "model_results": model_results,
            "best_model": (
                model_results.iloc[0]["model"]
                if model_results is not None
                else None
            ),
            "trained_models": trained_models
        },

        "dataframe": df
    }

    return report

    