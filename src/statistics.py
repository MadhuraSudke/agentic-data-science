import pandas as pd


def analyze_numerical_features(df):

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    results = {}

    for column in numerical_columns:

        series = df[column].dropna()

        results[column] = {
            "mean": series.mean(),
            "median": series.median(),
            "std": series.std(),
            "variance": series.var(),
            "min": series.min(),
            "max": series.max(),
            "skewness": series.skew()
        }

    return results


def detect_skewness(statistics):

    insights = []

    for column, stats in statistics.items():

        skewness = stats["skewness"]

        if skewness > 1:
            insights.append(
                f"{column}: highly right-skewed distribution."
            )

        elif skewness < -1:
            insights.append(
                f"{column}: highly left-skewed distribution."
            )

        elif abs(skewness) > 0.5:
            insights.append(
                f"{column}: moderately skewed distribution."
            )

        else:
            insights.append(
                f"{column}: approximately symmetric distribution."
            )

    return insights

def detect_outliers(df):
    """
    Detect outliers in numerical columns using the IQR method.
    """

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    outlier_results = {}

    for column in numerical_columns:

        series = df[column].dropna()

        if len(series) == 0:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = series[
            (series < lower_bound) |
            (series > upper_bound)
        ]

        outlier_count = len(outliers)

        outlier_percentage = round(
            outlier_count / len(series) * 100,
            2
        )

        outlier_results[column] = {
            "outlier_count": outlier_count,
            "outlier_percentage": outlier_percentage,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound
        }

    return outlier_results

def generate_outlier_insights(outlier_results):
    """
    Convert outlier statistics into human-readable insights.
    """

    insights = []

    for column, result in outlier_results.items():

        percentage = result["outlier_percentage"]

        if percentage >= 10:
            insights.append(
                f"WARNING: {column} contains "
                f"{percentage}% potential outliers."
            )

        elif percentage > 0:
            insights.append(
                f"INFO: {column} contains "
                f"{percentage}% potential outliers."
            )

    return insights