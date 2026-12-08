import matplotlib.pyplot as plt
import pandas as pd


def plot_missing_values(df):
    """
    Plot percentage of missing values for each column.
    """

    missing = (
        df.isnull()
        .mean()
        .sort_values(ascending=False)
        * 100
    )

    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values found.")
        return

    plt.figure(figsize=(10, 5))

    missing.plot(kind="bar")

    plt.title("Missing Values by Column")
    plt.xlabel("Column")
    plt.ylabel("Missing Percentage (%)")

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()


def plot_numerical_distributions(df):
    """
    Plot histograms for numerical columns.
    """

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numerical_columns:

        plt.figure(figsize=(8, 5))

        df[column].hist(bins=20)

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.show()


def plot_categorical_distributions(df):
    """
    Plot value counts for categorical columns.
    """

    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns

    for column in categorical_columns:

        value_counts = df[column].value_counts().head(10)

        plt.figure(figsize=(8, 5))

        value_counts.plot(kind="bar")

        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Count")

        plt.xticks(rotation=45)
        plt.tight_layout()

        plt.show()

def plot_correlation_matrix(df):
    """
    Plot correlation matrix for numerical features.
    """

    numerical_df = df.select_dtypes(
        include="number"
    )

    if numerical_df.shape[1] < 2:
        print("Not enough numerical columns for correlation analysis.")
        return

    correlation = numerical_df.corr()

    plt.figure(figsize=(8, 6))

    plt.imshow(
        correlation,
        interpolation="nearest"
    )

    plt.colorbar()

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Correlation Matrix")

    plt.tight_layout()

    plt.show()
import pandas as pd


def analyze_missing_values(df):
    """Analyze missing values in the dataset."""

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    result = {}

    for column, count in missing.items():

        result[column] = {
            "count": int(count),
            "percentage": round(
                (count / len(df)) * 100,
                2
            )
        }

    return result


def analyze_duplicates(df):
    """Analyze duplicate rows."""

    duplicate_count = int(
        df.duplicated().sum()
    )

    percentage = round(
        duplicate_count / len(df) * 100,
        2
    )

    return {
        "count": duplicate_count,
        "percentage": percentage
    }


def analyze_categorical_features(df):
    """Analyze categorical columns."""

    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns

    results = {}

    for column in categorical_columns:

        value_counts = (
            df[column]
            .value_counts(dropna=False)
        )

        results[column] = {
            "unique_values": int(
                df[column].nunique()
            ),
            "top_category": (
                str(value_counts.index[0])
                if len(value_counts) > 0
                else None
            ),
            "top_frequency": int(
                value_counts.iloc[0]
            )
            if len(value_counts) > 0
            else 0
        }

    return results


def analyze_numerical_distributions(df):
    """Analyze numerical columns."""

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    results = {}

    for column in numerical_columns:

        series = df[column].dropna()

        if len(series) == 0:
            continue

        results[column] = {
            "mean": round(
                float(series.mean()), 3
            ),
            "median": round(
                float(series.median()), 3
            ),
            "std": round(
                float(series.std()), 3
            ),
            "min": round(
                float(series.min()), 3
            ),
            "max": round(
                float(series.max()), 3
            ),
            "skewness": round(
                float(series.skew()), 3
            )
        }

    return results


def analyze_correlation(df):
    """Analyze numerical feature correlations."""

    numerical_df = df.select_dtypes(
        include="number"
    )

    if numerical_df.shape[1] < 2:
        return {}

    correlation = numerical_df.corr()

    return correlation.round(3).to_dict()


def analyze_class_balance(df, target_column):
    """Analyze target class distribution."""

    if target_column is None:
        return {}

    counts = (
        df[target_column]
        .value_counts(dropna=False)
    )

    total = len(df)

    result = {}

    for category, count in counts.items():

        result[str(category)] = {
            "count": int(count),
            "percentage": round(
                (count / total) * 100,
                2
            )
        }

    return result