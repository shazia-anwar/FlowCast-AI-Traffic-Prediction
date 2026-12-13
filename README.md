# FlowCast – AI-Powered Smart Traffic Flow Prediction Platform

## Project Overview

FlowCast is an AI-powered traffic analytics and prediction platform developed for the Northline Corridor.

It analyzes historical traffic sensor data, weather observations, and calendar events to understand traffic conditions and generate next-window predictions.

The platform focuses on:

- Traffic Volume Prediction
- Traffic Congestion Classification
- Travel Time Analysis
- Accident Risk Prediction

FlowCast provides an interactive Streamlit dashboard for exploring traffic patterns, comparing road segments, and viewing prediction results.

**Note:** FlowCast is a historical-data-based traffic decision-support system. It does not use live sensor streaming or directly control traffic signals.

## Project Objectives

- Analyze traffic patterns across 25 road segments.
- Integrate traffic, weather, and calendar datasets.
- Clean and preprocess the collected data.
- Perform feature engineering.
- Develop machine learning and deep learning models.
- Evaluate model performance.
- Visualize traffic trends and predictions through an interactive dashboard.

## Dataset Information

FlowCast uses three datasets:

1. `traffic_sensor_log.csv`
2. `weather_observations.csv`
3. `calendar_events.csv`

**Dataset details:**

- Dataset period: January 1, 2025 – May 31, 2025
- Number of road segments: 25
- Processed traffic records: 176,701

### Data Directory

**Raw Data – `data/raw/`**

Contains the original input datasets:

- `traffic_sensor_log.csv`
- `weather_observations.csv`
- `calendar_events.csv`

**Interim Data – `data/interim/`**

Contains cleaned and intermediate datasets:

- `cleaned_calendar_data.csv`
- `cleaned_traffic_data.csv`
- `cleaned_weather_data.csv`
- `rejected_traffic_records.csv`

**Processed Data – `data/processed/`**

Contains the final processed dataset:

- `flowcast_processed_data.csv`

Note: Dataset files are maintained locally and are excluded from Git tracking. They must be available in the configured locations to run the complete pipeline.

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
- Joblib
- Jupyter Notebook

## Data Processing

The data processing workflow includes:

- Data ingestion and validation
- Duplicate record handling
- Missing value treatment
- Invalid record detection
- Traffic, weather, and calendar data integration
- Congestion level calculation
- Feature engineering
- Historical lag and rolling features
- Chronological data preparation
- Leakage-aware model evaluation

## Machine Learning Models

### Traffic Volume Prediction

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

### Congestion Classification

- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)

### Accident Risk Prediction

- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- XGBoost Classifier

### Deep Learning

- LSTM Neural Network

## Streamlit Dashboard

The FlowCast dashboard provides nine views:

1. Live Prediction
2. Historical Trends
3. Congestion Heatmap
4. Road Comparison
5. Model Performance
6. Feature Importance
7. Forecast Visualisation
8. Prediction Confidence
9. Weather vs Traffic

The prediction view uses the latest available historical records to generate a next 30-minute prediction. It is not a live sensor feed.

## Model Performance

The following results are from the saved `flowcast_repro_v2` chronological test evaluation.

### Traffic Volume Prediction

| Metric | XGBoost | LSTM |
|---|---:|---:|
| RMSE | 60.9396 | 59.9459 |
| MAE | 41.4996 | 40.4844 |
| MAPE | 9.9135% | 9.6321% |
| R² | 0.9559 | 0.9574 |

### Congestion Classification – Random Forest

| Metric | Result |
|---|---:|
| Accuracy | 0.8633 |
| Precision | 0.7465 |
| Recall | 0.7741 |
| Macro-F1 | 0.7594 |
| ROC-AUC | 0.9703 |

### Accident Risk Prediction – Linear SVM

| Metric | Result |
|---|---:|
| Accuracy | 0.9390 |
| Precision | 0.0325 |
| Recall | 0.1847 |
| F1-score | 0.0552 |
| ROC-AUC | 0.6415 |

### Performance Summary

- Traffic volume MAPE meets the PRD target of 12% or below.
- Congestion Macro-F1 is below the PRD target of 0.80.
- Accident risk ROC-AUC is below the PRD target of 0.75.

These metrics belong to the `flowcast_repro_v2` run. The separate Priority 1 dashboard artifacts should not be confused with these evaluation results.

## Project Structure

```text
FlowCast/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   ├── calendar_events.csv
│   │   ├── traffic_sensor_log.csv
│   │   └── weather_observations.csv
│   │
│   ├── interim/
│   │   ├── cleaned_calendar_data.csv
│   │   ├── cleaned_traffic_data.csv
│   │   ├── cleaned_weather_data.csv
│   │   └── rejected_traffic_records.csv
│   │
│   └── processed/
│       └── flowcast_processed_data.csv
│
├── docs/
│   ├── FlowCast_Data_Dictionary.docx
│   └── FlowCast_PRD.docx
│
├── models/
│   ├── model_features.pkl
│   ├── volume_decision_tree.pkl
│   └── volume_linear_regression.pkl
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cleaning.ipynb
│   └── 03_modelling.ipynb
│
├── reports/
│   │
│   ├── figures/
│   │   ├── accident_risk_confusion_matrix.png
│   │   ├── congestion_confusion_matrix.png
│   │   ├── congestion_distribution.png
│   │   ├── correlation_heatmap.png
│   │   ├── hourly_traffic.png
│   │   ├── missing_values.png
│   │   ├── road_wise_traffic.png
│   │   ├── traffic_volume_distribution.png
│   │   ├── traffic_volume_outliers.png
│   │   └── weather_vs_traffic.png
│   │
│   ├── model_cards/
│   │   └── flowcast_repro_v2/
│   │       ├── accident_decision_tree.md
│   │       ├── accident_random_forest.md
│   │       ├── accident_svm.md
│   │       ├── accident_xgboost.md
│   │       ├── congestion_decision_tree.md
│   │       ├── congestion_random_forest.md
│   │       ├── congestion_svm.md
│   │       ├── lstm_traffic_volume.md
│   │       ├── volume_decision_tree.md
│   │       ├── volume_linear_regression.md
│   │       ├── volume_random_forest.md
│   │       └── volume_xgboost.md
│   │
│   ├── runs/
│   │   │
│   │   ├── flowcast_repro_v1/
│   │   │   ├── figures/
│   │   │   │   ├── accident_risk_confusion_matrix.png
│   │   │   │   └── congestion_confusion_matrix.png
│   │   │   ├── ingest/
│   │   │   │   └── rejected_traffic_records.csv
│   │   │   ├── interim/
│   │   │   │   ├── descriptive/
│   │   │   │   │   ├── cleaned_calendar_data.csv
│   │   │   │   │   ├── cleaned_traffic_data.csv
│   │   │   │   │   └── cleaned_weather_data.csv
│   │   │   │   ├── model_calendar_data.csv
│   │   │   │   ├── model_traffic_data.csv
│   │   │   │   ├── model_weather_data.csv
│   │   │   │   └── rejected_traffic_records.csv
│   │   │   ├── processed/
│   │   │   │   └── flowcast_processed_data.csv
│   │   │   ├── reports/
│   │   │   │   └── data_quality.md
│   │   │   ├── baseline_artifact_replay.csv
│   │   │   ├── classical_volume_test_predictions.csv
│   │   │   ├── classification_test_keys.csv
│   │   │   ├── eligibility_summary.csv
│   │   │   ├── evaluation_eligibility.csv
│   │   │   ├── evaluation_results.csv
│   │   │   ├── lstm_evaluation_results.csv
│   │   │   ├── lstm_volume_test_predictions.csv
│   │   │   ├── model_scoreboard.csv
│   │   │   └── volume_test_keys.csv
│   │   │
│   │   ├── flowcast_repro_v2/
│   │   │   ├── figures/
│   │   │   │   ├── accident_risk_confusion_matrix.png
│   │   │   │   └── congestion_confusion_matrix.png
│   │   │   ├── ingest/
│   │   │   │   └── rejected_traffic_records.csv
│   │   │   ├── interim/
│   │   │   │   ├── descriptive/
│   │   │   │   │   ├── cleaned_calendar_data.csv
│   │   │   │   │   ├── cleaned_traffic_data.csv
│   │   │   │   │   └── cleaned_weather_data.csv
│   │   │   │   ├── model_calendar_data.csv
│   │   │   │   ├── model_traffic_data.csv
│   │   │   │   ├── model_weather_data.csv
│   │   │   │   └── rejected_traffic_records.csv
│   │   │   ├── processed/
│   │   │   │   └── flowcast_processed_data.csv
│   │   │   ├── reports/
│   │   │   │   └── data_quality.md
│   │   │   ├── baseline_artifact_replay.csv
│   │   │   ├── classical_volume_test_predictions.csv
│   │   │   ├── classification_test_keys.csv
│   │   │   ├── eligibility_summary.csv
│   │   │   ├── evaluation_eligibility.csv
│   │   │   ├── evaluation_results.csv
│   │   │   ├── lstm_evaluation_results.csv
│   │   │   ├── lstm_volume_test_predictions.csv
│   │   │   ├── model_scoreboard.csv
│   │   │   └── volume_test_keys.csv
│   │   │
│   │   ├── priority1_causal_v1/
│   │   ├── priority2_controlled_experiments_v1/
│   │   ├── priority2_controlled_experiments_v2/
│   │   └── priority2_horizon_safe_v1/
│   │
│   ├── data_quality.md
│   ├── evaluation_results.csv
│   ├── FlowCast_Final_Technical_Report.md
│   └── model_scoreboard.csv
│
├── src/
│   ├── classification_experiments.py
│   ├── classification_workflow.py
│   ├── clean.py
│   ├── dl_model.py
│   ├── evaluate.py
│   ├── features.py
│   ├── ingest.py
│   ├── ml_models.py
│   ├── project_config.py
│   ├── run_pipeline.py
│   └── utils.py
│
├── tests/
│   ├── test_classification_experiments.py
│   ├── test_classification_split.py
│   ├── test_dashboard_integration.py
│   ├── test_data.py
│   ├── test_evaluation_output_protection.py
│   ├── test_ml_forecast_horizons.py
│   ├── test_ml_model_split.py
│   ├── test_project_config.py
│   ├── test_run_output_safety.py
│   ├── test_run_pipeline.py
│   └── test_speed_forecast_features.py
│
├── .gitignore
├── config.yaml
├── README.md
├── requirements-dashboard.txt
└── requirements.txt
```

Note: The versioned run folders preserve outputs from separate pipeline and classification experiments. They are retained separately to maintain experiment history and result provenance.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FlowCast
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```cmd
.venv\Scripts\activate
```

### 3. Install dependencies

For the pipeline:

```bash
pip install -r requirements.txt
```

For the dashboard:

```bash
pip install -r requirements-dashboard.txt
```

The required datasets and trained model artifacts must also be available in the locations configured by `config.yaml` and `project_config.py`. They are not automatically downloaded when cloning the repository.

## Running the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

## Running Tests

```bash
python -m pytest -q
```

Latest local test result: **38 passed**.

## Project Documentation

- `docs/FlowCast_PRD.docx` – Project requirements and objectives.
- `docs/FlowCast_Data_Dictionary.docx` – Dataset and column descriptions.
- `reports/FlowCast_Final_Technical_Report.md` – Detailed project evaluation and findings.
- `reports/model_cards/` – Individual model documentation.
- `reports/runs/` – Versioned pipeline and experiment outputs.

## Current Limitations

- Congestion Macro-F1 is below the required PRD target.
- Accident risk ROC-AUC is below the required PRD target.
- Travel time and average-speed evaluation results are incomplete.
- Prediction confidence calibration has not been established.
- Live sensor streaming and direct traffic signal control are outside the implemented project scope.

## Project Scope

FlowCast focuses on historical traffic analysis, machine learning-based prediction, and interactive traffic visualization for the Northline Corridor.
