
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from app.config.settings import (
    MODEL_PATH,
    TRANSFORMER_PATH,
    FEATURES_PATH,
    LOW_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD
)

from app.utils.validation import validate_features


class BearingPredictor:

    def __init__(self):

        # Load trained artifacts
        self.model = joblib.load(MODEL_PATH)

        self.transformer = joblib.load(
            TRANSFORMER_PATH
        )

        self.feature_columns = (
            self.load_feature_columns()
        )

    # ========================================
    # LOAD FEATURE NAMES
    # ========================================

    def load_feature_columns(self):

        if FEATURES_PATH.exists():

            with open(FEATURES_PATH, "r") as file:

                return json.load(file)

        if hasattr(
            self.transformer,
            "feature_names_in_"
        ):

            return list(
                self.transformer.feature_names_in_
            )

        raise RuntimeError(
            "Original feature names are unavailable. "
            "Create models/feature_columns.json "
            "using the original X.columns.tolist()."
        )

    # ========================================
    # RISK CLASSIFICATION
    # ========================================

    def classify_risk(self, probability):

        if probability is None:
            return "Unavailable"

        if probability >= HIGH_RISK_THRESHOLD:
            return "High"

        if probability >= LOW_RISK_THRESHOLD:
            return "Medium"

        return "Low"

    # ========================================
    # PREDICTION
    # ========================================

    def predict(self, df):

        # Validate incoming features
        X = validate_features(
            df,
            self.feature_columns
        )

        # Apply fitted transformer
        X_transformed = self.transformer.transform(X)

        # Generate predictions
        predictions = self.model.predict(
            X_transformed
        )

        # Generate probabilities if supported
        probabilities = None

        if hasattr(self.model, "predict_proba"):

            classes = list(self.model.classes_)

            positive_index = next(
                (
                    i for i, cls in enumerate(classes)
                    if cls == 1
                ),
                None
            )

            if positive_index is None:

                raise ValueError(
                    "Failure class 1 not found."
                )

            probabilities = self.model.predict_proba(
                X_transformed
            )[:, positive_index]

        results = []

        for i, prediction in enumerate(predictions):

            prediction = int(prediction)

            probability = (
                float(probabilities[i])
                if probabilities is not None
                else None
            )

            results.append({

                "prediction": prediction,

                "prediction_label": (
                    "Failure"
                    if prediction == 1
                    else "No Failure"
                ),

                "failure_probability": probability,

                "risk_level": self.classify_risk(
                    probability
                )

            })

        return results
