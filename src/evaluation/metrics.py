import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)





## NASA score

def nasa_score(y_true, y_pred):

    errors = y_pred - y_true

    scores = np.where(
        errors < 0,
        np.expm1(-errors / 13),
        np.expm1(errors / 10)
    )

    return np.sum(scores)


## ALL metrics evaluation

def evaluate_model(y_true, y_pred):

    mse = mean_squared_error(y_true, y_pred)

    return {
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "NASA_Score": nasa_score(y_true, y_pred)
    }

    