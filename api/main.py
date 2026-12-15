from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI, HTTPException

from api.schemas import(
    PredictionRequest,
    PredictionResponse
)


from src.inference import RULPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.predictor = RULPredictor()
    yield


app = FastAPI(
    title="NASA Predictive Maintentance API",
    description="GRU-base Remaining Useful Life Prediction",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
def root():

    return{
        "message":"NASA Predicitve Maintenance API",
        "Model" : "GRU"
      }


  
@app.get("/health")  
def helath():
    return {
        "status":"healthy",
        "model_loaded":hasattr(
            app.state, "predictor"
        )
    }
@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request:PredictionRequest):

    try:
        df = pd.DataFrame(request.records)
        
        predicttion = app.state.predictor.predict(df)
        

        return PredictionResponse(
            predicted_rul=round(predicttion, 2),
            model="GRU",
            unit="cycles",
            cycles_received=len(df))
    
    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        ) from e

