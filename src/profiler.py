import pandas as pd
import numpy as np


def profile_dataset(df):
    """
    Generate a comprehensive profile of a pandas DataFrame.
    """

    # -----------------------------
    # Basic dataset information
    # -----------------------------
    rows, columns = df.shape

    numerical_features = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # -----------------------------
    # Missing values
    # -----------------------------
    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / rows * 100).round(2)

    # -----------------------------
    # Duplicate rows
    # -----------------------------
    duplicate_count = int(df.duplicated().sum())
    duplicate_percentage = round(
        duplicate_count / rows * 100, 2
    )

    # -----------------------------
    # Column-level information
    # -----------------------------
    column_profiles = {}

    for column in df.columns:

        unique_count = int(df[column].nunique(dropna=True))
        missing = int(df[column].isnull().sum())
        missing_pct = round(
            df[column].isnull().mean() * 100, 2
        )

        column_profiles[column] = {
            "dtype": str(df[column].dtype),
            "unique_values": unique_count,
            "missing_count": missing,
            "missing_percentage": missing_pct
        }

    # -----------------------------
    # Numerical statistics
    # -----------------------------
    numerical_statistics = {}

    for column in numerical_features:

        numerical_statistics[column] = {
            "mean": round(float(df[column].mean()), 3),
            "median": round(float(df[column].median()), 3),
            "std": round(float(df[column].std()), 3),
            "variance": round(float(df[column].var()), 3),
            "min": round(float(df[column].min()), 3),
            "max": round(float(df[column].max()), 3),
            "skewness": round(float(df[column].skew()), 3)
        }

    # -----------------------------
    # Categorical statistics
    # -----------------------------
    categorical_statistics = {}

    for column in categorical_features:

        value_counts = df[column].value_counts(dropna=True)

        if len(value_counts) > 0:
            top_category = str(value_counts.index[0])
            top_frequency = int(value_counts.iloc[0])
        else:
            top_category = None
            top_frequency = 0

        categorical_statistics[column] = {
            "unique_values": int(df[column].nunique()),
            "top_category": top_category,
            "top_frequency": top_frequency
        }

    # -----------------------------
    # Potential ID columns
    # -----------------------------
    potential_id_columns = []

    for column in df.columns:

        unique_ratio = df[column].nunique(
            dropna=True
        ) / rows

        if unique_ratio >= 0.95:
            potential_id_columns.append(column)

    # -----------------------------
    # Final profile
    # -----------------------------
    profile = {
        "dataset": {
            "rows": rows,
            "columns": columns
        },

        "features": {
            "all": df.columns.tolist(),
            "numerical": numerical_features,
            "categorical": categorical_features
        },

        "data_quality": {
            "missing_count": missing_count.to_dict(),
            "missing_percentage": missing_percentage.to_dict(),
            "duplicate_rows": duplicate_count,
            "duplicate_percentage": duplicate_percentage
        },

        "column_profiles": column_profiles,

        "numerical_statistics": numerical_statistics,

        "categorical_statistics": categorical_statistics,

        "potential_id_columns": potential_id_columns
    }

    return profile