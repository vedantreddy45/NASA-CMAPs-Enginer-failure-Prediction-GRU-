import pandas as pd

from src.inference import RULPredictor


columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

test_df = pd.read_csv(
    "data/raw/CMaps/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

predictor = RULPredictor()

engine_data = test_df[
    test_df["engine_id"] == 1
]

prediction = predictor.predict(engine_data)

print(f"Predicted RUL: {prediction:.2f} cycles")