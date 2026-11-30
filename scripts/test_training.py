import subprocess

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error

from rental_pricing.preprocessing import Preprocessing
from rental_pricing.features import FeatureEngineering
from rental_pricing.training import Training


# 1. Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("rental-pricing-drop1")


# 2. Load Drop 1
df = pd.read_csv("data/listings 1.csv")

X = df.drop(columns=["nightly_price"])
y = df["nightly_price"]


# 3. Split data by listing_key to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

train_idx, val_idx = next(
    splitter.split(X, y, groups=df["listing_key"])
)

X_train = X.iloc[train_idx]
X_val = X.iloc[val_idx]

y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]


# 4. Preprocess training and validation data
preprocessor = Preprocessing()

X_train_clean = preprocessor.run(X_train)
X_val_clean = preprocessor.run(X_val)


# 5. Fit feature engineering on training data ONLY
features = FeatureEngineering()

features.fit(X_train_clean)

X_train_features = features.transform(X_train_clean)
X_val_features = features.transform(X_val_clean)


# 6. Get current Git commit
git_commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    text=True,
).strip()


# 7. Train and track both model families
for model_type in ["random_forest", "gradient_boosting"]:

    with mlflow.start_run(run_name=model_type):

        print(f"\nTRAINING MODEL: {model_type}")

        # Initialize model
        trainer = Training(model_type=model_type)

        # Train model
        model = trainer.run(
            X_train_features,
            y_train,
        )

        # Generate predictions
        predictions = model.predict(X_val_features)

        # Calculate MAE
        mae = mean_absolute_error(
            y_val,
            predictions,
        )

        # Log training parameters
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("validation_rows", len(X_val))
        mlflow.log_param("split_random_state", 42)

        # Log model hyperparameters
        mlflow.log_params(model.get_params())

        # Log validation metric
        mlflow.log_metric("val_mae", mae)

        # Log Git commit
        mlflow.set_tag("git_commit", git_commit)

        # Trusted types for models trained locally
        trusted_types = [
            "sklearn.tree._tree.Tree",
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        ]

        # Save model to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=trusted_types,
        )

        print(f"Validation MAE: {mae:.2f} credits")
        print("MLflow run logged successfully!")


print("\nALL TRAINING EXPERIMENTS COMPLETED!")