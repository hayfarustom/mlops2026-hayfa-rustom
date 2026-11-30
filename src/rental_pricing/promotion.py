import os

import mlflow

from rental_pricing.pipeline import PipelineStage


class Promotion(PipelineStage):
    """
    Promote the challenger to champion only when
    its holdout MAE is lower.
    """

    def __init__(self, model_name="rental-nightly-price"):
        self.model_name = model_name

        mlflow.set_tracking_uri(
            os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        )

        self.client = mlflow.MlflowClient()

    def run(self, champion_mae, challenger_mae):

        champion = self.client.get_model_version_by_alias(
            self.model_name,
            "champion",
        )

        challenger = self.client.get_model_version_by_alias(
            self.model_name,
            "challenger",
        )

        print("\nMODEL PROMOTION CHECK")
        print("--------------------------")

        print("Current champion version:", champion.version)
        print("Challenger version:", challenger.version)

        print("Champion MAE:", champion_mae)
        print("Challenger MAE:", challenger_mae)

        if challenger_mae < champion_mae:

            self.client.set_registered_model_alias(
                name=self.model_name,
                alias="champion",
                version=challenger.version,
            )

            print("\nPROMOTION APPROVED!")
            print(
                "New champion version:",
                challenger.version,
            )

            return True

        print("\nPROMOTION REJECTED!")
        print("Current champion remains unchanged.")

        return False