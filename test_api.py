import pandas as pd
import requests

columns = (
    ["engine_id", "cycle"]
    +[f"setting_{i}" for i in range (1, 4)]
    +[f"sensor_{i}" for i in range(1, 22)]
)

df = pd.read_csv(
    "data/raw/CMaps/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

engine_data = df[
    df["engine_id"]==1].sort_values("cycle").tail(30)

print("Engine data shape:", engine_data.shape)

assert not engine_data.empty

payload={
    "records":engine_data.to_dict(
        orient="records"
    )
}

response = requests.post(
    "http://127.0.01:8000/predict",
    json=payload,
    timeout=30
)

print("status code:", response.status_code)
print("Response:", response.json())