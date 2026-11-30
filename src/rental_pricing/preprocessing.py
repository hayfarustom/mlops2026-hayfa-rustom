import pandas as pd
from rental_pricing.pipeline import PipelineStage

class Preprocessing(PipelineStage):    
    def __init__(self):
        pass

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean rental listing data.
        """
        df = df.copy()

        # Standardize room categories
        df["room"] = (
            df["room"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        df["room"] = df["room"].replace({
            "entire home": "entire home/apt"
        })

        # Standardize property categories
        df["property"] = (
            df["property"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        df["property"] = df["property"].replace({
            "entire rental": "entire rental unit",
            "entire guest": "entire guesthouse",
            "private room": "private room in rental unit"
        })
        
                # Handle impossible numerical values
        df["guests"] = pd.to_numeric(df["guests"], errors="coerce")
        df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
        df["beds"] = pd.to_numeric(df["beds"], errors="coerce")

        # Replace impossible values with missing values
        df.loc[df["guests"] <= 0, "guests"] = float("nan")
        df.loc[df["bedrooms"] < 0, "bedrooms"] = float("nan")
        df.loc[df["beds"] < 0, "beds"] = float("nan")

        return df