# Aero Predictive Maintenance

An end-to-end deep learning system for predicting the Remaining Useful Life (RUL) of turbofan engines using the NASA C-MAPSS dataset.

## Project Overview

This project explores recurrent neural network architectures for predictive maintenance using multivariate time-series sensor data.

Three architectures were implemented, trained and evaluated:

- Recurrent Neural Network (RNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)

The GRU model was selected for deployment based on its validation performance.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch |
| Data processing | NumPy, Pandas |
| Machine learning | Scikit-learn |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib |
| Containerization | Docker, Docker Compose |
| Version control | Git, GitHub |

## Dataset

NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS), FD001.

- Training observations: 20,631
- Testing observations: 13,096
- Training engines: 100
- Testing engines: 100
- Sensor measurements: 21
- Selected input features: 16
- Sequence length: 30 cycles
- Training RUL cap: 125 cycles

Dataset source: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps

## Machine Learning Pipeline

1. Exploratory data analysis
2. Engine-wise training and validation split
3. Feature selection
4. Remaining Useful Life calculation
5. Min-Max normalization
6. Sliding window sequence generation
7. RNN, LSTM and GRU training
8. Model evaluation and selection
9. REST API deployment
10. Interactive dashboard development
11. Docker containerization

## Experimental Results

| Model | RMSE | MAE | R² | NASA Score |
|---|---:|---:|---:|---:|
| RNN | 17.24 | 13.02 | 0.8278 | 641.71 |
| LSTM | 41.80 | 36.21 | -0.0120 | 1,787,497 |
| GRU | 14.88 | 11.15 | 0.8718 | 399.16 |

The GRU model achieved approximately:

- 13.72% reduction in RMSE compared with the baseline RNN.
- 37.8% reduction in NASA penalty score.
- Validation RMSE of 11.86 cycles.

## System Architecture

```mermaid
flowchart TD
    A[Sensor Data] --> B[Streamlit Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Input Validation]
    D --> E[Preprocessing Pipeline]
    E --> F[Trained GRU Model]
    F --> G[RUL Prediction]
    G --> B
```

## Features

- Interactive engine selection
- Custom CSV data upload
- Remaining Useful Life prediction
- Illustrative maintenance indicators
- Interactive sensor monitoring
- Model performance comparison
- REST API documentation
- Independent frontend and backend containers

## Project Structure

```text
nasa-predictive-maintenance/
├── api/
├── artifacts/
├── dashboard/
├── data/
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── inference.py
├── .streamlit/
├── Dockerfile.api
├── Dockerfile.dashboard
├── compose.yaml
├── requirements-api.txt
├── requirements-dashboard.txt
└── README.md
```

## Getting Started

### Prerequisites

- Docker
- Docker Compose
- Git

Clone the repository using its GitHub clone URL.

Download the NASA C-MAPSS dataset from the dataset source and place `test_FD001.txt` inside:

```text
data/raw/CMaps/
```

Start the application:

```bash
docker compose up -d --build
```

Access the services:

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| API documentation | http://localhost:8000/docs |
| Health check | http://localhost:8000/health |

Stop the application:

```bash
docker compose down
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Model and server status |
| POST | `/predict` | Predict Remaining Useful Life |

## Limitations

- Experiments are limited to the FD001 subset.
- The LSTM model did not converge effectively under the tested configuration.
- Training configurations differed slightly between architectures.
- Validation uses capped RUL targets across windows, while testing uses uncapped endpoint targets.
- Maintenance thresholds are illustrative and not operationally validated.
- The system is a research prototype and is not certified for real-world aviation maintenance decisions.

## Future Improvements

- Attention-based time-series architectures
- Transformer-based RUL prediction
- Evaluation across FD002, FD003 and FD004
- Hyperparameter optimization
- Prediction uncertainty estimation
- Model monitoring and drift detection
- CI/CD and cloud deployment

## Acknowledgements

NASA Prognostics Center of Excellence for providing the C-MAPSS turbofan engine degradation dataset.


## Dashboard Preview

![Dashboard](screenshots/dashboard.png)