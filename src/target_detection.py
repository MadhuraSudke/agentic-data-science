import pandas as pd


def detect_target_column(df):
    candidates = []

    for column in df.columns:

        unique_count = df[column].nunique(dropna=True)
        unique_ratio = unique_count / len(df)

        if unique_ratio >= 0.95:
            continue

        if unique_count <= 10:
            candidates.append({
                "column": column,
                "unique_values": unique_count,
                "reason": "low cardinality"
            })

    return candidates


def infer_problem_type(df, target_column):

    target = df[target_column]

    if pd.api.types.is_numeric_dtype(target):

        unique_values = target.nunique()

        if unique_values <= 10:
            return "classification"

        return "regression"

    return "classification"


def analyze_class_balance(df, target_column):

    distribution = (
        df[target_column]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .to_dict()
    )

    return distribution


def detect_class_imbalance(class_balance):

    if not class_balance:
        return False

    values = list(class_balance.values())

    if min(values) == 0:
        return True

    imbalance_ratio = max(values) / min(values)

    return imbalance_ratio >= 3