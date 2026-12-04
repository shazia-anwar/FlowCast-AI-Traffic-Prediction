import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "flowcast_processed_data.csv"
MODEL_DIR = Path(r"C:\FlowCast_Models")
REPORT_DIR = BASE_DIR / "reports"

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
    models = {}
    
    files = {
        "volume": "volume_best_model.pkl",
        "congestion": "congestion_best_model.pkl",
        "accident": "accident_best_model.pkl"
    }
    
    for name, filename in files.items():
        path = MODEL_DIR / filename
        
        if path.exists():
            models[name] = joblib.load(path)
    
    feature_path = MODEL_DIR / "model_features.pkl"
    
    if feature_path.exists():
        models["features"] = joblib.load(feature_path)
    
    threshold_path = MODEL_DIR / "accident_best_threshold.pkl"
    
    if threshold_path.exists():
        models["threshold"] = joblib.load(threshold_path)
    
    return models

def prepare_model_data(data, model_features):
    drop_columns = [
        "target_volume",
        "target_congestion",
        "target_accident",
        "next_timestamp",
        "timestamp"
    ]
    
    features = data.drop(
        columns=drop_columns,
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
    ).fillna(0)
    
    return features

def show_metric(label, value):
    st.metric(label, value)

try:
    data = load_data()
    models = load_models()

except Exception as error:
    st.error("Dashboard data could not be loaded.")
    st.write(error)
    st.stop()

st.title("FlowCast - Smart Traffic Flow Prediction")
st.caption("AI-powered traffic analytics and next-window prediction platform")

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

road_data = data[data["road_id"] == selected_road].copy()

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

predictions = None

if "features" in models:
    model_features = models["features"]
    
    latest_rows = (
        data.sort_values("timestamp")
        .groupby("road_id")
        .tail(1)
        .copy()
        .reset_index(drop=True)
    )
    
    try:
        latest_features = prepare_model_data(
            latest_rows,
            model_features
        )
        
        predictions = latest_rows[
            ["road_id", "timestamp"]
        ].copy()
        
        if "volume" in models:
            predictions["predicted_volume"] = (
                models["volume"].predict(latest_features)
            )
        
        if "congestion" in models:
            predictions["predicted_congestion"] = (
                models["congestion"].predict(latest_features)
            )
        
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
                accident_scores = accident_model.predict(
                    latest_features
                )
            
            threshold = models.get("threshold", 0.5)
            
            predictions["accident_score"] = accident_scores
            
            predictions["accident_prediction"] = (
                accident_scores >= threshold
            ).astype(int)
    
    except Exception as error:
        st.warning("Prediction could not be generated.")
        st.write(error)

# LIVE PREDICTION
if selected_view == "Live Prediction":
    st.header("Next 30-Minute Traffic Prediction")
    
    st.info(
        "Forecasts use the latest available historical data. "
        "This is not a live sensor feed."
    )
    
    if predictions is not None:
        road_prediction = predictions[
            predictions["road_id"] == selected_road
        ]
        
        if not road_prediction.empty:
            result = road_prediction.iloc[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if "predicted_volume" in result.index:
                    show_metric(
                        "Predicted Traffic Volume",
                        round(result["predicted_volume"], 2)
                    )
            
            with col2:
                if "predicted_congestion" in result.index:
                    show_metric(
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
                    
                    show_metric("Accident Risk Output", status)
            
            st.write("Latest input timestamp:", result["timestamp"])
            
            st.dataframe(road_prediction, use_container_width=True)
        
        else:
            st.warning("No prediction available for this road.")
    
    else:
        st.warning("Saved prediction models or feature file are missing.")

# HISTORICAL TRENDS
elif selected_view == "Historical Trends":
    st.header("Historical Traffic Trends")
    
    daily_data = (
        road_data.groupby(road_data["timestamp"].dt.date)
        ["traffic_volume"].mean()
        .reset_index()
    )
    
    daily_data.columns = ["Date", "Average Traffic Volume"]
    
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

# CONGESTION HEATMAP
elif selected_view == "Congestion Heatmap":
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

# ROAD COMPARISON
elif selected_view == "Road Comparison":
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

# MODEL PERFORMANCE
elif selected_view == "Model Performance":
    st.header("Model Performance")
    
    result_path = REPORT_DIR / "evaluation_results.csv"
    
    if result_path.exists():
        results = pd.read_csv(result_path)
        
        st.dataframe(
            results,
            use_container_width=True
        )
    
    else:
        st.warning("Evaluation results file not found.")
    
    st.subheader("LSTM vs Random Forest")
    
    comparison = pd.DataFrame({
        "Model": ["Random Forest", "LSTM"],
        "RMSE": [60.34, 61.09],
        "MAE": [40.76, 40.98],
        "MAPE": [9.68, 10.00]
    })
    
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

# FEATURE IMPORTANCE
elif selected_view == "Feature Importance":
    st.header("Feature Importance")
    
    model = models.get("volume")
    
    if model is not None:
        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
        
        elif hasattr(model, "named_steps"):
            final_model = list(
                model.named_steps.values()
            )[-1]
            
            importance = getattr(
                final_model,
                "feature_importances_",
                None
            )
        
        else:
            importance = None
        
        if importance is not None and "features" in models:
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
            
            st.plotly_chart(
                fig,
                use_container_width=True
            )
        
        else:
            st.info("Feature importance is not available for this model.")
    
    else:
        st.warning("Volume model not found.")

# FORECAST VISUALISATION
elif selected_view == "Forecast Visualisation":
    st.header("Traffic Forecast Visualisation")
    
    if predictions is not None and "predicted_volume" in predictions.columns:
        actual = road_data.sort_values("timestamp").tail(48)
        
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
            
            next_time = result["timestamp"] + pd.Timedelta(minutes=30)
            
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
    
    else:
        st.warning("Volume prediction is not available.")

# PREDICTION CONFIDENCE
elif selected_view == "Prediction Confidence":
    st.header("Prediction Confidence")
    
    st.info(
        "These outputs are model scores, not calibrated probabilities "
        "or guaranteed confidence estimates."
    )
    
    if predictions is not None:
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
    
    else:
        st.warning("Prediction outputs are not available.")

# WEATHER VS TRAFFIC
elif selected_view == "Weather vs Traffic":
    st.header("Weather vs Traffic Analysis")
    
    if "weather_condition" in data.columns:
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
        
        st.plotly_chart(
            fig,
            use_container_width=True
        )
        
        fig = px.bar(
            weather_data,
            x="weather_condition",
            y="average_speed",
            title="Average Speed by Weather"
        )
        
        st.plotly_chart(
            fig,
            use_container_width=True
        )
    
    else:
        st.warning("Weather information is not available.")

st.sidebar.divider()

st.sidebar.caption("FlowCast | Traffic Decision Support System")
