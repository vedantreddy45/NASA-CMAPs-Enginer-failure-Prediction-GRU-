from pydantic import BaseModel, Field, FiniteFloat

class PredictionRequest(BaseModel):

    records : list[dict[str, FiniteFloat]] =Field(
        min_length=1,
        max_length=10000
    )

class PredictionResponse(BaseModel):
        predicted_rul: float
        model : str
        unit: str
        cycles_received: int


        ## Pydentic validates incoming data before it recahes our model.

        # e.g, if a user submits invalid sensor values instead of numbers,
        # fastAPI will reject the request automatically

    # this is also widely used in GenAI engineering for structured LLM outputs,
    # tool calling and agent interfaces