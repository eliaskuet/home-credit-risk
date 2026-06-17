"""
FastAPI deployment app for Home Credit Default Risk Prediction.

This API loads:
- final trained LightGBM model
- selected feature list
- optimal threshold

Files inside deployment/models/:
- 06_final_trained_model.pkl
- 06_selected_features.json
- 06_optimal_threshold.json

"""

from pathlib import Path
from typing import Dict, Any, List
import json
import joblib

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ============================================================
# App and Model Path Configuration
# ============================================================

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"

MODEL_PATH = MODEL_DIR / "06_final_trained_model.pkl"
FEATURES_PATH = MODEL_DIR / "06_selected_features.json"
THRESHOLD_PATH = MODEL_DIR / "06_optimal_threshold.json"
DATASET_PATH = APP_DIR / "data" / "04_selected_modeling_dataset.csv"


# ============================================================
# Request and Response Schemas
# ============================================================

class PredictionRequest(BaseModel):
    features: Dict[str, Any] = Field(
        ...,
        example={
            "EXT_SOURCE_2": 0.55,
            "EXT_SOURCE_3": 0.42,
            "AMT_CREDIT": 500000,
            "AMT_INCOME_TOTAL": 150000,
            "DAYS_BIRTH": -15000,
            "DAYS_EMPLOYED": -3000
        }
    )

# ============================================================
# Load Model and Artifacts
# ============================================================


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file and return its content as a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    loaded_model = joblib.load(MODEL_PATH)

    features_data = load_json(FEATURES_PATH)
    feature_names = features_data.get("selected_features")

    if not feature_names:
        raise ValueError(
            "Selected features were not found in 06_selected_features.json. "
            "Expected key: selected_features"
        )

    threshold_data = load_json(THRESHOLD_PATH)
    threshold = float(threshold_data.get("optimal_threshold", 0.50))

    return loaded_model, feature_names, threshold


try:
    model, selected_features, optimal_threshold = load_artifacts()
    model_loaded = True
    startup_error = None
except Exception as error:
    model = None
    selected_features = []
    optimal_threshold = 0.50
    model_loaded = False
    startup_error = str(error)


# ============================================================
# FastAPI App
# ============================================================

app = FastAPI(
    title="Home Credit Default Risk Prediction API",
    description=(
        "FastAPI app for predicting loan default risk using the final "
        "LightGBM model trained for the Home Credit Default Risk project."
    ),
    version="1.1.0"
)

# ============================================================
# Helper Functions
# ============================================================


def prepare_input_dataframe(record: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert a single record into a DataFrame with selected feature order.
    """
    input_data = {}

    for feature in selected_features:
        input_data[feature] = record.get(feature, np.nan)

    df = pd.DataFrame([input_data], columns=selected_features)
    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def predict_probability(input_df: pd.DataFrame) -> np.ndarray:
    """
    Predict default probability from the loaded model.
    """

    if model is None:
        raise RuntimeError("Model is not loaded.")

    return model.predict_proba(input_df)[:, 1]


def create_sample_template(default_value=0.0) -> Dict[str, Any]:
    """Create a sample input template with all selected features set to a default value."""
    return {
        "features": {
            feature: default_value
            for feature in selected_features
        }
    }


def get_random_row_sample(repaid: int = 0):
    """Return a random row sample from the selected modeling dataset as a template."""

    if not DATASET_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Selected modeling dataset not found: {DATASET_PATH}"
        )

    try:
        df = pd.read_csv(DATASET_PATH)
        # feature_cols = [col for col in df.columns if col not in [
        #     "SK_ID_CURR", "TARGET"]]
        feature_cols = [col for col in df.columns if col not in ["SK_ID_CURR"]]
        print(feature_cols)

        if not feature_cols:
            raise ValueError("No feature columns found in the dataset.")

        # random_row = df.sample(n=1).iloc[0]
        # features_dict = random_row.drop("TARGET").to_dict()
        # target_value = random_row["TARGET"]

        random_row = df[df['TARGET'] ==
                        repaid][feature_cols].sample(n=1).iloc[0]
        # random_row = df[feature_cols].sample(n=1).iloc[0]
        target_value = int(random_row['TARGET'])
        # features_dict = random_row.drop("TARGET").to_dict()

        return {
            "message": "This is a random row sample from the selected modeling dataset.",
            "number_of_features": len(feature_cols) - 1,
            "TARGET": target_value,
            "sample_request": {
                "features": random_row.drop('TARGET').to_dict()
            }
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load sample data: {str(error)}"
        )

# ============================================================
# API Endpoints
# ============================================================


@app.get("/")
def root():
    return {
        "message": "Home Credit Default Risk Prediction API is running.",
        "model_loaded": model_loaded,
        "model_type": "LightGBM",
        "docs": "/docs",
        "health": "/health",
        "sample_input": "/sample-input"
    }


@app.get("/features")
def features_list():
    """
    Return the features list required by the model.
    """

    if not selected_features:
        raise HTTPException(
            status_code=500,
            detail="Selected features are not loaded."
        )

    return {
        "number_of_features": len(selected_features),
        "selected_features": selected_features
    }


@app.get("/random-a-random-repaid-sample")
def get_repaid_sample():
    return get_random_row_sample(0)


@app.get("/random-a-random-default-sample")
def get_default_sample():
    return get_random_row_sample(1)


@app.post("/predict")
def predict(request: PredictionRequest):
    if not model_loaded:
        raise HTTPException(
            status_code=500,
            detail=f"Model is not loaded. Error: {startup_error}"
        )

    try:
        input_df = prepare_input_dataframe(request.features)
        provided_feature_count = len(request.features)
        missing_feature_count = len([
            feature for feature in selected_features
            if feature not in request.features
        ])

        probability_default = float(predict_probability(input_df)[0])
        prediction = int(probability_default >= optimal_threshold)

        return {
            "prediction": prediction,
            "prediction_label": "Default" if prediction == 1 else "Repaid",
            "model_type": "LightGBM",
            "expected_feature_count": len(selected_features),
            "provided_feature_count": provided_feature_count,
            "probability_default": probability_default,
            "optimal_threshold": optimal_threshold,
            "missing_feature_count": missing_feature_count,
            "note": (
                "Missing features are filled as NaN and handled by the model imputer. "
                "Sample features can be obtained from the /sample-input endpoint. "
                "For best prediction quality, provide all selected features."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(error)}"
        )
