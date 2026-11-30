from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)

from rental_pricing.pipeline import PipelineStage


class Training(PipelineStage):
    """
    Train a rental listing price prediction model.
    """

    def __init__(self, model_type="random_forest"):

        self.model_type = model_type

        if model_type == "random_forest":

            self.model = RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            )

        elif model_type == "gradient_boosting":

            self.model = HistGradientBoostingRegressor(
                max_iter=100,
                random_state=42,
            )

        else:
            raise ValueError(
                f"Unknown model type: {model_type}"
            )

    def run(self, X_train, y_train):
        """
        Train the selected model.
        """

        self.model.fit(X_train, y_train)

        return self.model