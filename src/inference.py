import json
import joblib
import torch

from pathlib import Path

from src.models import GRUModel
from src.data.preprocessing import preprocess_input


class RULPredictor:

    def __init__(self):

        self.device = torch.device("cpu")

        self.artifact_dir = (
            Path(__file__).resolve().parents[1]
            / "artifacts"
        )

        with open(
            self.artifact_dir / "model_config.json"
        ) as f:
            self.model_config = json.load(f)

        with open(
            self.artifact_dir / "preprocessing_config.json"
        ) as f:
            self.preprocessing_config = json.load(f)

        self.scaler = joblib.load(
            self.artifact_dir / "scaler_FD001.pkl"
        )

        self.model = GRUModel(
            input_size=self.model_config["input_size"],
            hidden_size=self.model_config["hidden_size"],
            num_layers=self.model_config["num_layers"]
        ).to(self.device)

        self.model.load_state_dict(
            torch.load(
                self.artifact_dir /
                self.model_config["checkpoint"],
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.eval()

    def predict(self, df):

        tensor = preprocess_input(
            df,
            self.scaler,
            self.preprocessing_config
        ).to(self.device)

        with torch.inference_mode():

            prediction = self.model(tensor).item()

        return float(prediction)