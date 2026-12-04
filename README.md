# FlowCast – AI-Powered Smart Traffic Flow Prediction Platform

## Project Overview

FlowCast is an AI-powered traffic analytics and prediction platform designed for the Northline Corridor.

The system analyzes historical traffic sensor data, weather observations, and calendar events to predict:

- Traffic Volume
- Traffic Congestion
- Travel Time
- Accident Risk

FlowCast provides traffic insights and next-window predictions to support traffic analysis and decision-making.

**Note:** FlowCast is a traffic decision-support system. It does not directly control traffic signals or use a live streaming sensor feed.

## Project Objectives

- Analyze historical traffic patterns across 25 road segments.
- Process and integrate traffic, weather, and calendar datasets.
- Perform data cleaning and feature engineering.
- Develop machine learning models for traffic prediction.
- Implement an LSTM-based deep learning model.
- Evaluate model performance using appropriate metrics.
- Visualize traffic patterns and predictions through an interactive dashboard.

## Project Documentation

The `docs` folder contains the original project documents:

- **FlowCast_PRD.docx** – Project requirements, objectives, scope, functional requirements, and success criteria.
- **FlowCast_Data_Dictionary.docx** – Dataset descriptions, column definitions, and data information.

## Dataset Information

The project uses three datasets:

1. `traffic_sensor_log.csv`
2. `weather_observations.csv`
3. `calendar_events.csv`

- Dataset period: January 1, 2025 – May 31, 2025
- Number of road segments: 25
- Processed traffic records: 176,701

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Jupyter Notebook
- Joblib

## Data Processing

The data processing pipeline includes:

- Data ingestion and validation
- Duplicate record handling
- Missing value treatment
- Invalid value detection
- Outlier analysis
- Congestion level derivation using the Volume-to-Capacity ratio
- Weather and calendar data integration
- Feature engineering

## Machine Learning Models

### Traffic Volume Prediction

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

### Congestion Classification

- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine

### Accident Risk Prediction

- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine
- XGBoost Classifier

### Deep Learning

- LSTM Neural Network

## Streamlit Dashboard

The interactive dashboard includes nine views:

1. Live Prediction
2. Historical Trends
3. Congestion Heatmap
4. Road Comparison
5. Model Performance
6. Feature Importance
7. Forecast Visualisation
8. Prediction Confidence
9. Weather vs Traffic

The Live Prediction view uses the latest available historical records to generate next-window predictions. It is not a live sensor streaming system.

## Model Evaluation Results

All results below are from the current chronological test evaluation.

### Traffic Volume Prediction – Random Forest

| Metric | Result |
|---|---:|
| RMSE | 60.34 |
| MAE | 40.76 |
| MAPE | 9.68% |
| R² Score | 0.9557 |

### Congestion Classification

| Metric | Result |
|---|---:|
| Accuracy | 0.8658 |
| Precision | 0.7475 |
| Recall | 0.7733 |
| F1 Score | 0.7597 |
| ROC-AUC | 0.9711 |

### Accident Risk Prediction

| Metric | Result |
|---|---:|
| Accuracy | 0.9437 |
| Precision | 0.0313 |
| Recall | 0.1626 |
| F1 Score | 0.0525 |
| ROC-AUC | 0.6377 |

### LSTM Traffic Volume Prediction

| Metric | Result |
|---|---:|
| RMSE | 61.09 |
| MAE | 40.98 |
| MAPE | 10.00% |
| R² Score | 0.9546 |

### Model Comparison

The Random Forest model achieved a lower test RMSE of 60.34 compared with the LSTM model's RMSE of 61.09.

Therefore, the LSTM model did not outperform the best classical model in the current experiment.

## Current Limitations

- Congestion classification has not yet reached the PRD target F1 score of 0.80.
- Accident risk prediction has not yet reached the PRD target ROC-AUC of 0.75.
- LSTM has not outperformed the best classical traffic volume model.
- Accident records are highly imbalanced.
- The dashboard uses historical data for next-window forecasting rather than live sensor streaming.
- Further work is required to complete all PRD dashboard and deployment requirements.

## Project Structure

```text
FlowCast/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── docs/
│   ├── FlowCast_Data_Dictionary.docx
│   └── FlowCast_PRD.docx
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cleaning.ipynb
│   └── 03_modelling.ipynb
│
├── reports/
│   ├── figures/
│   ├── data_quality.md
│   ├── model_scoreboard.csv
│   └── evaluation_results.csv
│
├── src/
│   ├── ingest.py
│   ├── clean.py
│   ├── features.py
│   ├── ml_models.py
│   ├── dl_model.py
│   ├── evaluate.py
│   └── utils.py
│
├── tests/
│   └── test_data.py
│
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FlowCast
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts in the following order:

```bash
python src/ingest.py
python src/clean.py
python src/features.py
python src/ml_models.py
python src/evaluate.py
python src/dl_model.py
```

### Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

## Running Tests

```bash
python -m pytest tests/test_data.py -v
```

Current dataset validation tests: 4 passed.

## Project Status

The core data ingestion, cleaning, feature engineering, machine learning, LSTM implementation, model evaluation, and nine-view Streamlit dashboard have been implemented.

The current model results and remaining limitations are documented above. Further work is required to meet all PRD success criteria and complete deployment.

## Project Scope

FlowCast is designed as a traffic decision-support platform for the Northline Corridor. It focuses on historical traffic analytics and next-window predictions using traffic, weather, and calendar information.

Direct traffic signal control, multi-city deployment, and live streaming sensor integration are outside the current project scope.