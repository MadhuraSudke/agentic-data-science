def generate_quality_warnings(profile):
    """
    Generate human-readable warnings from dataset profile.
    """

    warnings = []

    # Missing values
    missing = profile["data_quality"]["missing_percentage"]

    for column, percentage in missing.items():

        if percentage > 50:
            warnings.append(
                f"CRITICAL: {column} has {percentage}% missing values."
            )

        elif percentage > 20:
            warnings.append(
                f"WARNING: {column} has {percentage}% missing values."
            )

        elif percentage > 0:
            warnings.append(
                f"INFO: {column} has {percentage}% missing values."
            )

    # Duplicate rows
    duplicate_percentage = profile[
        "data_quality"
    ]["duplicate_percentage"]

    if duplicate_percentage > 10:
        warnings.append(
            f"WARNING: {duplicate_percentage}% of rows are duplicates."
        )

    elif duplicate_percentage > 0:
        warnings.append(
            f"INFO: {duplicate_percentage}% duplicate rows detected."
        )

    # Potential IDs
    potential_ids = profile["potential_id_columns"]

    for column in potential_ids:
        warnings.append(
            f"INFO: '{column}' may be an ID column because "
            f"most values are unique."
        )

    return warnings