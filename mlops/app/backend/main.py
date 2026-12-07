
from fastapi import FastAPI, HTTPException

from app.backend.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    FeatureResponse
)

from app.backend.predictor import BearingPredictor

from app.config.settings import API_TITLE, API_VERSION


# ============================================
# FASTAPI INITIALIZATION
# ============================================

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "Machine Learning API for Coal Mine "
        "Bearing Failure Prediction"
    )
)


# ============================================
# LOAD PREDICTOR ONCE
# ============================================

try:

    predictor = BearingPredictor()

    MODEL_READY = True

    MODEL_ERROR = None

except Exception as error:

    predictor = None

    MODEL_READY = False

    MODEL_ERROR = str(error)


# ============================================
# HOME
# ============================================

@app.get("/")
def home():

    return {
        "application": API_TITLE,
        "status": "Running"
    }


# ============================================
# HEALTH CHECK
# ============================================

@app.get(
    "/health",
    response_model=HealthResponse
)
def health():

    return HealthResponse(

        status=(
            "healthy"
            if MODEL_READY
            else "model_error"
        ),

        model_loaded=MODEL_READY,

        transformer_loaded=MODEL_READY,

        total_features=(
            len(predictor.feature_columns)
            if MODEL_READY
            else 0
        )
    )


# ============================================
# FEATURE ENDPOINT
# ============================================

@app.get(
    "/features",
    response_model=FeatureResponse
)
def get_features():

    if not MODEL_READY:

        raise HTTPException(
            status_code=503,
            detail=MODEL_ERROR
        )

    return FeatureResponse(

        features=predictor.feature_columns,

        total_features=len(
            predictor.feature_columns
        )
    )


# ============================================
# PREDICTION ENDPOINT
# ============================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    if not MODEL_READY:

        raise HTTPException(
            status_code=503,
            detail=MODEL_ERROR
        )

    try:

        import pandas as pd

        df = pd.DataFrame(request.records)

        results = predictor.predict(df)

        return PredictionResponse(

            status="success",

            total_records=len(results),

            results=results
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
