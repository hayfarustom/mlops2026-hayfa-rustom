import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from rental_pricing.pipeline import PipelineStage

class FeatureEngineering(PipelineStage):
    def __init__(self):
        self.numeric_columns = [
            "guests",
            "bedrooms",
            "beds",
            "rating",
            "reviews_total",
            "reviews_last_year",
            "min_nights",
            "max_nights",
            "avail_30",
            "avail_365",
            "host_listings",
            "rating_location",
            "rating_value",
            "rating_clean",
        ]

        self.categorical_columns = [
            "room",
            "property",
        ]

        self.imputer = SimpleImputer(strategy="median")

        self.encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare numerical and categorical columns.
        """
        df = df.copy()

        for col in self.numeric_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in self.categorical_columns:
            df[col] = df[col].astype("string").fillna("unknown")

        return df

    def fit(self, df: pd.DataFrame):
        """
        Learn medians and categories from training data only.
        """
        prepared_df = self.run(df)

        self.imputer.fit(
            prepared_df[self.numeric_columns]
        )

        self.encoder.fit(
            prepared_df[self.categorical_columns]
        )

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform listings into model-ready numerical features.
        """
        prepared_df = self.run(df)

        numeric_data = self.imputer.transform(
            prepared_df[self.numeric_columns]
        )

        numeric_df = pd.DataFrame(
            numeric_data,
            columns=self.numeric_columns,
            index=prepared_df.index,
        )

        categorical_data = self.encoder.transform(
            prepared_df[self.categorical_columns]
        )

        categorical_names = self.encoder.get_feature_names_out(
            self.categorical_columns
        )

        categorical_df = pd.DataFrame(
            categorical_data,
            columns=categorical_names,
            index=prepared_df.index,
        )

        result = pd.concat(
            [numeric_df, categorical_df],
            axis=1,
        )

        return result