import numpy as np
import pandas as pd
import torch


def preprocess_input(df, scaler, config):   

    feature_cols = config["feature_cols"]
    sequence_length = config["sequence_length"]

    if df.empty:
        raise ValueError("Input data is empty")

    required_cols = ["cycle"] + feature_cols

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing columns: {missing_cols}"
        )

    if "engine_id" in df.columns:
        if df["engine_id"].nunique() != 1:
            raise ValueError("Provide one engine at a time")

    df = df.sort_values("cycle").copy()

    features = df[feature_cols].apply(
        pd.to_numeric, errors="raise"
    )

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Invalid sensor values")

    scaled_features = scaler.transform(features)

    if len(scaled_features) >= sequence_length:

        sequence = scaled_features[-sequence_length:]

    else:

        padding_length = (
            sequence_length - len(scaled_features)
        )

        padding = np.repeat(
            scaled_features[:1],
            padding_length,
            axis=0
        )

        sequence = np.concatenate(
            [padding, scaled_features],
            axis=0
        )

    tensor = torch.tensor(
        sequence,
        dtype=torch.float32
    )

    return tensor.unsqueeze(0)