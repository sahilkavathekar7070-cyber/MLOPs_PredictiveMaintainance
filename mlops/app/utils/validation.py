
import pandas as pd


def validate_features(df, feature_columns):

    missing_features = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Select exact training feature order
    X = df[feature_columns].copy()

    # Missing values
    if X.isnull().any().any():

        missing = X.columns[
            X.isnull().any()
        ].tolist()

        raise ValueError(
            f"Missing values in columns: {missing}"
        )

    # Infinite numeric values
    numeric_columns = X.select_dtypes(
        include="number"
    ).columns

    for col in numeric_columns:

        if not pd.Series(
            X[col]
        ).map(
            lambda x: pd.notna(x) and abs(x) != float("inf")
        ).all():

            raise ValueError(
                f"Invalid infinite value in {col}"
            )

    return X
