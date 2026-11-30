# Rental Price Prediction — MLOps Project

## Project Overview

This project focuses on developing a machine learning system that predicts the nightly rental price of a property based on its characteristics.

The main objective is not only to train an accurate prediction model but also to build a complete workflow that supports model tracking, evaluation, deployment, and monitoring.

The project follows an MLOps approach, bringing together machine learning development and software engineering practices to create a reproducible and maintainable system.

The implementation covers the main stages of the machine learning lifecycle, from preparing the dataset to serving predictions through an API.

## Technologies Used

The project was developed using the following technologies:

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| pandas and NumPy | Data processing and manipulation |
| scikit-learn | Machine learning model development |
| MLflow | Experiment tracking and model management |
| FastAPI | Online prediction API |
| PostgreSQL | Database for MLflow |
| Adminer | Database management interface |
| Docker | Application containerization |
| Docker Compose | Managing application services |
| GitHub Actions | Continuous integration and deployment |
| uv | Python dependency management |

## 1. Data Preparation

The first stage of the project involves preparing the rental property data for machine learning.

The preprocessing workflow handles the input features and transforms the original dataset into a format suitable for model training and prediction.

Feature engineering is also used to ensure that the model receives consistent and meaningful information.

The preprocessing logic is implemented in the `src/rental_pricing/` directory and is reused during training and inference.

This helps maintain consistency between the data used to train the model and the data provided when generating predictions.

## 2. Model Training and Evaluation

The prediction model was developed using scikit-learn.

During development, different training configurations and datasets were evaluated to compare model performance.

MLflow was used to track experiments, record evaluation results, and manage trained models.

This makes it possible to review previous experiments and compare models without losing information about their performance.

### Champion and Challenger Models

The project follows a champion/challenger strategy.

The **champion** represents the currently selected model, while the **challenger** is a candidate evaluated against it.

The purpose of this approach is to support model improvements while keeping track of which model is selected for use.

The registered model is named:

`rental-nightly-price`

The selected champion is **version 5**.

## 3. Project Setup

### Requirements

Before running the project, make sure the following tools are installed:

- Python 3.11
- uv
- Git
- Docker Desktop

### Clone the Repository

```bash
git clone https://github.com/hayfarustom/mlops2026-hayfa-rustom.git
cd mlops2026-hayfa-rustom
```

### Install Dependencies

The project uses uv to manage Python dependencies.

```bash
uv sync
```

This installs the dependencies defined in `pyproject.toml` and `uv.lock`.

## 4. Running the Application with Docker

Docker Compose is used to run the different services required by the application.

Before starting the API on a new machine, download the portable model from the GitHub release and extract it into `release/model`.

To start the services, run:

```bash
docker compose up -d
```

Once the containers are running, the following interfaces are available:

| Service | Address |
|---|---|
| FastAPI | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Adminer | http://localhost:8080 |

To check the status of the containers:

```bash
docker compose ps
```

The Docker environment includes PostgreSQL, Adminer, MLflow, and the prediction API.

The batch prediction service can also be executed when needed.

## 5. Batch Prediction

Batch prediction allows the model to process multiple rental properties from a CSV file.

Instead of predicting one property at a time, the application reads a dataset and generates predictions for its rows.

The batch scoring functionality is implemented in:

`src/rental_pricing/batch_scoring.py`

The following command runs batch prediction using the portable model:

```bash
uv run python scripts/batch_score.py --input "data/listings - drop 2.csv" --output outputs/predictions.csv --model-uri release/model
```

The generated predictions are saved in the specified output CSV file.

The batch process also records prediction information in the `logs/` directory.

Alternatively, batch scoring can be executed through Docker:

```bash
docker compose --profile jobs run --rm batch
```

## 6. Online Prediction with FastAPI

In addition to batch processing, the project provides a FastAPI application for individual predictions.

This allows users to submit information about a rental property and receive an estimated nightly price.

The API includes two main endpoints.

**GET `/health`**

Checks whether the API is running and provides information about the loaded model.

**POST `/predict`**

Receives rental property characteristics and returns the predicted price.

### Example Prediction

A request can contain the following information:

```json
{
  "guests": 2,
  "bedrooms": 1,
  "beds": 1,
  "room": "Entire Home",
  "property": "Entire Rental"
}
```

The API processes these features and returns a prediction along with model information and execution latency.

The API can be tested through the interactive documentation available at:

`http://localhost:8000/docs`

## 7. Prediction Logging

Prediction logging was implemented to keep a record of the predictions generated by the system.

This is useful for monitoring model usage and reviewing the inputs and outputs of the prediction process.

For online predictions, records are stored in:

`logs/online/<run-id>/predictions.csv`

Each record contains the following information:

| Field | Description |
|---|---|
| `logged_at` | Date and time of the prediction |
| `inputs` | Input features used for prediction |
| `prediction` | Predicted nightly rental price |
| `model_name` | Name of the prediction model |
| `model_version` | Model version, when available |
| `model_alias` | Model alias, when available |
| `latency_ms` | Time required to generate the prediction |

Batch predictions also generate CSV logs in run-specific directories.

When predictions are made using a locally exported model, the version and alias fields are left empty.

## 8. Model Registry and MLflow

MLflow plays an important role in the project by supporting experiment tracking and model management.

It allows training results to be recorded and models to be registered for future use.

The model registry is also used to manage the champion and challenger models.

The MLflow interface can be accessed at:

`http://localhost:5000`

In the Docker environment, PostgreSQL is used as the backend database for MLflow.

## 9. Continuous Integration and Deployment

GitHub Actions was used to automate parts of the development and deployment workflow.

The workflow files are located in:

`.github/workflows/`

### Continuous Integration

The CI workflow checks the project when changes are proposed.

It installs the required dependencies and runs validation steps, including preprocessing tests.

These checks help identify problems before changes are merged into the main branch.

### Continuous Deployment

The CD workflow builds the Docker image and publishes it to GitHub Container Registry.

This provides a repeatable way to package and distribute the application.

## 10. Model Release

A portable version of the selected model was published through GitHub Releases.

**Release:** `model-v5`

**Asset:** `model.zip`

The release allows the model to be downloaded and used independently of the MLflow registry.

After extracting the model into the `release/model` directory, it can be used for both batch and online predictions.

This makes it possible to run the prediction system on another machine without repeating the training process.

## 11. Project Structure

The main project files are organized as follows:

| Directory / File | Description |
|---|---|
| `src/rental_pricing/` | Main machine learning and application code |
| `scripts/` | Scripts for model development, evaluation, and prediction |
| `tests/` | Automated tests |
| `data/` | Input datasets |
| `release/` | Exported portable model |
| `logs/` | Prediction logs |
| `outputs/` | Batch prediction results |
| `compose.yaml` | Docker Compose configuration |
| `Dockerfile` | Docker image configuration |
| `pyproject.toml` | Project dependencies and configuration |
| `.github/workflows/` | CI/CD workflows |

## Conclusion

This project demonstrates how a machine learning model can be integrated into a complete MLOps workflow.

Beyond model training, the implementation includes experiment tracking, model management, automated testing, deployment, and prediction logging.

Using tools such as MLflow, Docker, FastAPI, and GitHub Actions makes the workflow more organized, reproducible, and easier to maintain.

The final result is a rental price prediction system that supports both batch processing and online inference.

---

**Author:** Hayfa Rustom  
**Project:** MLOps — Rental Price Prediction