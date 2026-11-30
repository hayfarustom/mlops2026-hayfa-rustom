import pandas as pd

from rental_pricing.preprocessing import Preprocessing
from rental_pricing.features import FeatureEngineering


class RentalPricePipeline:
    """
    Complete rental price prediction pipeline.

    Raw data -> Preprocessing -> Features -> Model -> Predictions
    """

    def __init__(self, model):
        self.preprocessor = Preprocessing()
        self.features = FeatureEngineering()
        self.model = model

    def fit(self, X_train: pd.DataFrame, y_train):
        """Train the complete pipeline."""

        # Clean the training data
        X_clean = self.preprocessor.run(X_train)

        # Learn feature transformations from training data only
        self.features.fit(X_clean)

        # Convert raw data into numerical features
        X_features = self.features.transform(X_clean)

        # Train the model
        self.model.fit(X_features, y_train)

        return self

    def predict(self, X: pd.DataFrame):
        """Predict nightly prices from raw rental listings."""

        # Clean incoming data
        X_clean = self.preprocessor.run(X)

        # Apply the SAME feature transformations
        X_features = self.features.transform(X_clean)

        # Generate predictions
        predictions = self.model.predict(X_features)

        return predictions