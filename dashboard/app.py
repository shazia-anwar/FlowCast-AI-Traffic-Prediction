import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
import xgboost

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from project_config import get_model_dir, get_run_dir, get_run_id

RUN_ID = get_run_id("dashboard")
RUN_DIR = get_run_dir(RUN_ID)

DATA_PATH = RUN_DIR / "processed" / "flowcast_processed_data.csv"
MODEL_DIR = get_model_dir(RUN_ID, "existing")
EVALUATION_PATH = RUN_DIR / "evaluation_results.csv"

ARTIFACT_SKLEARN_VERSION = "1.9.1"
ARTIFACT_XGBOOST_VERSION = "3.4.1"

def validate_artifact_runtime():
    installed_versions = {
        "scikit-learn": sklearn.__version__,
        "XGBoost": xgboost.__version__,
    }
    
    expected_versions = {
        "scikit-learn": ARTIFACT_SKLEARN_VERSION,
        "XGBoost": ARTIFACT_XGBOOST_VERSION,
    }
    
    errors = []
    
    for library, expected in expected_versions.items():
        installed = installed_versions[library]
        
        if installed != expected:
            errors.append(
                f"{library}: required {expected}, installed {installed}"
            )
    
    if errors:
        raise RuntimeError(
            "Incompatible model runtime. "
            + "; ".join(errors)
            + ". Activate the project's existing .venv before starting "
            "the dashboard. No environment was changed."
        )

st.set_page_config(
    page_title="FlowCast Traffic Dashboard",
    page_icon="🚦",
    layout="wide"
)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    
    data = data.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)
    
    return data

@st.cache_resource
def load_models():
    validate_artifact_runtime()
    
    model_files = {
        "volume": "volume_best_model.pkl",
        "congestion": "congestion_best_model.pkl",
        "accident": "accident_best_model.pkl",
    }
    
    models = {}
    
    for model_name, filename in model_files.items():
        model_path = MODEL_DIR / filename
        
        if not model_path.exists():
            raise FileNotFoundError(
                f"Required Priority 1 model is missing: {model_path}"
            )
        
        models[model_name] = joblib.load(model_path)
    
    feature_path = MODEL_DIR / "model_features.pkl"
    
    if not feature_path.exists():
        raise FileNotFoundError(
            f"Priority 1 feature list is missing: {feature_path}"
        )
    
    models["features"] = joblib.load(feature_path)
    
    threshold_path = MODEL_DIR / "accident_best_threshold.pkl"
    
    if not threshold_path.exists():
        raise FileNotFoundError(
            f"Priority 1 risk threshold is missing: {threshold_path}"
        )
    
    models["threshold"] = joblib.load(threshold_path)
    
    return models

def prepare_model_data(data, model_features):
    columns_to_remove = [
        "target_volume",
        "target_congestion",
        "target_accident",
        "next_timestamp",
        "timestamp",
    ]
    
    features = data.drop(
        columns=columns_to_remove,
        errors="ignore"
    )
    
    features = pd.get_dummies(features, dtype=int)
    
    features = features.reindex(
        columns=model_features,
        fill_value=0
    )
    
    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )
    
    return features

def get_feature_importance(model, feature_names):
    estimator = model
    
    if hasattr(model, "steps"):
        estimator = model.steps[-1][1]
    
    importance = getattr(
        estimator,
        "feature_importances_",
        None
    )
    
    if importance is None:
        return None
    
    if len(importance) != len(feature_names):
        raise ValueError(
            "Model feature importance count does not match "
            "the saved feature list."
        )
    
    return importance

def build_volume_comparison(results, volume_model):
    required_columns = {"Task", "RMSE", "MAE", "MAPE"}
    
    if not required_columns.issubset(results.columns):
        raise ValueError(
            "Priority 1 evaluation results are missing volume metric columns."
        )
    
    volume_results = results.set_index("Task").reindex(
        ["Traffic Volume", "LSTM Traffic Volume"]
    )
    
    metrics = ["RMSE", "MAE", "MAPE"]
    
    if volume_results[metrics].isna().any().any():
        raise ValueError(
            "Priority 1 evaluation results do not contain both volume models."
        )
    
    estimator = volume_model
    
    if hasattr(volume_model, "steps"):
        estimator = volume_model.steps[-1][1]
    
    model_name = type(estimator).__name__.replace("Regressor", "")
    
    comparison = volume_results[metrics].copy()
    
    comparison.insert(
        0,
        "Model",
        [f"Classical ({model_name})", "LSTM"]
    )
    
    return comparison.reset_index(drop=True)

def generate_predictions(data, models):
    model_features = models["features"]
    
    latest_rows = (
        data.sort_values("timestamp")
        .groupby("road_id")
        .tail(1)
        .copy()
        .reset_index(drop=True)
    )
    
    latest_features = prepare_model_data(
        latest_rows,
        model_features
    )
    
    predictions = latest_rows[
        ["road_id", "timestamp"]
    ].copy()
    
    # Predict traffic volume
    if "volume" in models:
        predictions["predicted_volume"] = (
            models["volume"].predict(latest_features)
        )
    
    # Predict congestion level
    if "congestion" in models:
        predictions["predicted_congestion"] = (
            models["congestion"].predict(latest_features)
        )
    
    # Predict accident risk
    if "accident" in models:
        accident_model = models["accident"]
        
        if hasattr(accident_model, "decision_function"):
            accident_scores = accident_model.decision_function(
                latest_features
            )
        
        elif hasattr(accident_model, "predict_proba"):
            accident_scores = accident_model.predict_proba(
                latest_features
            )[:, 1]
        
        else:
            accident_scores = accident_model.predict(latest_features)
        
        threshold = models.get("threshold", 0.5)
        
        predictions["accident_score"] = accident_scores
        
        predictions["accident_prediction"] = (
            accident_scores >= threshold
        ).astype(int)
    
    return predictions

def show_dataset_information(data):
    st.sidebar.divider()
    st.sidebar.write("Dataset Information")
    st.sidebar.write("Records:", len(data))
    st.sidebar.write("Roads:", data["road_id"].nunique())
    
    st.sidebar.write(
        "Date range:",
        str(data["timestamp"].min().date()),
        "to",
        str(data["timestamp"].max().date())
    )

def show_live_prediction(predictions, selected_road):
    st.header("Next 30-Minute Traffic Prediction")
    
    st.info(
        "Forecasts use the latest available historical data. "
        "This is not a live sensor feed."
    )
    
    if predictions is None:
        st.warning("Prediction outputs are not available.")
        return
    
    road_prediction = predictions[
        predictions["road_id"] == selected_road
    ]
    
    if road_prediction.empty:
        st.warning("No prediction available for this road.")
        return
    
    result = road_prediction.iloc[0]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if "predicted_volume" in result.index:
            st.metric(
                "Predicted Traffic Volume",
                round(result["predicted_volume"], 2)
            )
    
    with col2:
        if "predicted_congestion" in result.index:
            st.metric(
                "Predicted Congestion",
                result["predicted_congestion"]
            )
    
    with col3:
        if "accident_prediction" in result.index:
            status = (
                "Higher risk signal"
                if result["accident_prediction"] == 1
                else "Lower risk signal"
            )
            
            st.metric("Accident Risk Output", status)
    
    st.write("Latest input timestamp:", result["timestamp"])
    
    st.dataframe(
        road_prediction,
        use_container_width=True
    )

def show_historical_trends(road_data):
    st.header("Historical Traffic Trends")
    
    daily_data = (
        road_data.groupby(road_data["timestamp"].dt.date)
        ["traffic_volume"]
        .mean()
        .reset_index()
    )
    
    daily_data.columns = [
        "Date",
        "Average Traffic Volume"
    ]
    
    fig = px.line(
        daily_data,
        x="Date",
        y="Average Traffic Volume",
        title="Daily Average Traffic Volume"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    hourly_data = (
        road_data.groupby("hour")["traffic_volume"]
        .mean()
        .reset_index()
    )
    
    fig = px.bar(
        hourly_data,
        x="hour",
        y="traffic_volume",
        title="Average Traffic by Hour"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_congestion_heatmap(data):
    st.header("Traffic Congestion Heatmap")
    
    heatmap_data = data.pivot_table(
        index="road_id",
        columns="hour",
        values="traffic_volume",
        aggfunc="mean"
    )
    
    fig = px.imshow(
        heatmap_data,
        labels={
            "x": "Hour",
            "y": "Road",
            "color": "Traffic Volume"
        },
        title="Road-wise Traffic Volume by Hour",
        aspect="auto"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_road_comparison(data):
    st.header("Road-wise Traffic Comparison")
    
    road_comparison = (
        data.groupby("road_id")
        .agg(
            average_volume=("traffic_volume", "mean"),
            average_speed=("avg_speed", "mean"),
            average_travel_time=("travel_time", "mean")
        )
        .reset_index()
    )
    
    fig = px.bar(
        road_comparison.sort_values(
            "average_volume",
            ascending=False
        ),
        x="road_id",
        y="average_volume",
        title="Average Traffic Volume by Road"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.dataframe(
        road_comparison,
        use_container_width=True
    )

def show_model_performance(evaluation_results, volume_model):
    st.header("Model Performance")
    
    st.dataframe(
        evaluation_results,
        use_container_width=True
    )
    
    st.subheader("LSTM vs Best Classical Model")
    
    comparison = build_volume_comparison(
        evaluation_results,
        volume_model
    )
    
    st.dataframe(
        comparison,
        use_container_width=True
    )
    
    fig = px.bar(
        comparison,
        x="Model",
        y="RMSE",
        title="Volume Prediction RMSE Comparison"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_feature_importance(models):
    st.header("Feature Importance")
    
    model = models.get("volume")
    
    if model is None:
        st.warning("Volume model not found.")
        return
    
    importance = get_feature_importance(
        model,
        models.get("features", [])
    )
    
    if importance is None or "features" not in models:
        st.info("Feature importance is not available for this model.")
        return
    
    importance_data = pd.DataFrame({
        "Feature": models["features"],
        "Importance": importance
    })
    
    importance_data = importance_data.sort_values(
        "Importance",
        ascending=False
    ).head(15)
    
    fig = px.bar(
        importance_data.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 15 Important Features"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_forecast_visualisation(road_data, predictions, selected_road):
    st.header("Traffic Forecast Visualisation")
    
    if (
        predictions is None
        or "predicted_volume" not in predictions.columns
    ):
        st.warning("Volume prediction is not available.")
        return
    
    actual = road_data.sort_values("timestamp").tail(48)
    
    if actual.empty:
        st.warning("Historical traffic data is not available.")
        return
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=actual["timestamp"],
            y=actual["traffic_volume"],
            mode="lines",
            name="Historical Traffic"
        )
    )
    
    road_prediction = predictions[
        predictions["road_id"] == selected_road
    ]
    
    if not road_prediction.empty:
        result = road_prediction.iloc[0]
        
        next_time = (
            result["timestamp"] + pd.Timedelta(minutes=30)
        )
        
        fig.add_trace(
            go.Scatter(
                x=[result["timestamp"], next_time],
                y=[
                    actual["traffic_volume"].iloc[-1],
                    result["predicted_volume"]
                ],
                mode="lines+markers",
                name="Next Window Forecast"
            )
        )
    
    fig.update_layout(
        title="Historical Traffic and Next Window Forecast",
        xaxis_title="Time",
        yaxis_title="Traffic Volume"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def show_prediction_confidence(predictions):
    st.header("Prediction Confidence")
    
    st.info(
        "These outputs are model scores, not calibrated probabilities "
        "or guaranteed confidence estimates."
    )
    
    if predictions is None:
        st.warning("Prediction outputs are not available.")
        return
    
    if "predicted_congestion" in predictions.columns:
        st.subheader("Congestion Prediction")
        
        st.dataframe(
            predictions[
                ["road_id", "predicted_congestion"]
            ],
            use_container_width=True
        )
    
    if "accident_score" in predictions.columns:
        st.subheader("Accident Risk Model Score")
        
        st.dataframe(
            predictions[
                ["road_id", "accident_score", "accident_prediction"]
            ],
            use_container_width=True
        )

def show_weather_analysis(data):
    st.header("Weather vs Traffic Analysis")
    
    if "weather_condition" not in data.columns:
        st.warning("Weather information is not available.")
        return
    
    weather_data = (
        data.groupby("weather_condition")
        .agg(
            average_volume=("traffic_volume", "mean"),
            average_speed=("avg_speed", "mean")
        )
        .reset_index()
    )
    
    fig = px.bar(
        weather_data,
        x="weather_condition",
        y="average_volume",
        title="Average Traffic Volume by Weather"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    fig = px.bar(
        weather_data,
        x="weather_condition",
        y="average_speed",
        title="Average Speed by Weather"
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Load dashboard data and saved models
try:
    data = load_data()
    models = load_models()
    
    if not EVALUATION_PATH.exists():
        raise FileNotFoundError(
            f"Priority 1 evaluation report is missing: {EVALUATION_PATH}"
        )
    
    evaluation_results = pd.read_csv(EVALUATION_PATH)

except Exception as error:
    st.error("Dashboard data could not be loaded.")
    st.write(error)
    st.stop()

# Dashboard heading
st.title("FlowCast - Smart Traffic Flow Prediction")
st.caption(
    "AI-powered traffic analytics and next-window prediction platform"
)

# Sidebar navigation
st.sidebar.title("FlowCast Navigation")

views = [
    "Live Prediction",
    "Historical Trends",
    "Congestion Heatmap",
    "Road Comparison",
    "Model Performance",
    "Feature Importance",
    "Forecast Visualisation",
    "Prediction Confidence",
    "Weather vs Traffic"
]

selected_view = st.sidebar.selectbox(
    "Select Dashboard View",
    views
)

roads = sorted(data["road_id"].dropna().unique())

selected_road = st.sidebar.selectbox(
    "Select Road",
    roads
)

road_data = data[
    data["road_id"] == selected_road
].copy()

show_dataset_information(data)

# Generate predictions
predictions = None

try:
    predictions = generate_predictions(data, models)

except Exception as error:
    st.warning("Prediction could not be generated.")
    st.write(error)

# Display the selected dashboard view
if selected_view == "Live Prediction":
    show_live_prediction(predictions, selected_road)

elif selected_view == "Historical Trends":
    show_historical_trends(road_data)

elif selected_view == "Congestion Heatmap":
    show_congestion_heatmap(data)

elif selected_view == "Road Comparison":
    show_road_comparison(data)

elif selected_view == "Model Performance":
    show_model_performance(
        evaluation_results,
        models["volume"]
    )

elif selected_view == "Feature Importance":
    show_feature_importance(models)

elif selected_view == "Forecast Visualisation":
    show_forecast_visualisation(
        road_data,
        predictions,
        selected_road
    )

elif selected_view == "Prediction Confidence":
    show_prediction_confidence(predictions)

elif selected_view == "Weather vs Traffic":
    show_weather_analysis(data)

# Sidebar footer
st.sidebar.divider()
st.sidebar.caption("FlowCast | Traffic Decision Support System")
