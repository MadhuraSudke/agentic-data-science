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
