import numpy as np
import pandas as pd

from pathlib import Path

project_path = Path(__file__).resolve().parent.parent

interim_path = project_path / "data" / "interim"
processed_path = project_path / "data" / "processed"

def load_cleaned_data():
    print("Loading cleaned datasets...")
    
    traffic_data = pd.read_csv(
        interim_path / "cleaned_traffic_data.csv"
    )
    
    weather_data = pd.read_csv(
        interim_path / "cleaned_weather_data.csv"
    )
    
    calendar_data = pd.read_csv(
        interim_path / "cleaned_calendar_data.csv"
    )
    
    print("Cleaned datasets loaded successfully!")
    
    return traffic_data, weather_data, calendar_data

def prepare_calendar_data(calendar_data):
    calendar_data["date"] = pd.to_datetime(
        calendar_data["date"]
    ).dt.normalize()
    
    for column in ["public_holiday", "event_flag", "roadwork_flag"]:
        if column in calendar_data.columns:
            calendar_data[column] = (
                calendar_data[column]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({
                    "true": 1,
                    "1": 1,
                    "1.0": 1,
                    "yes": 1,
                    "false": 0,
                    "0": 0,
                    "0.0": 0,
                    "no": 0
                })
                .fillna(0)
                .astype(int)
            )
    
    return calendar_data

def merge_weather_data(traffic_data, weather_data):
    print("\n========== WEATHER DATA MERGING ==========")
    
    weather_data = weather_data.drop(columns=["timestamp"], errors="ignore")
    traffic_data["date"] = pd.to_datetime(
        traffic_data["date"]
    )
    
    weather_data["date"] = pd.to_datetime(
        weather_data["date"],
        format="%Y-%m-%d"
    )
    
    traffic_data["hour"] = (
        traffic_data["time"].astype(str).str[:2]
    )
    
    weather_data["hour"] = (
        weather_data["time"].astype(str).str[:2]
    )
    
    weather_data = weather_data.drop(
        columns=["time"],
        errors="ignore"
    )
    
    merged_data = pd.merge(
        traffic_data,
        weather_data,
        left_on=["weather_station_id", "date", "hour"],
        right_on=["station_id", "date", "hour"],
        how="left",
        validate="many_to_one"
    )
    
    print("Traffic records before merging:", len(traffic_data))
    print("Records after weather merging:", len(merged_data))
    
    print(
        "Missing weather conditions:",
        merged_data["weather_condition"].isnull().sum()
    )
    
    merged_data = merged_data.drop(
        columns=["station_id"],
        errors="ignore"
    )
    
    return merged_data

def merge_calendar_data(traffic_data, calendar_data):
    print("\n========== CALENDAR DATA MERGING ==========")
    
    calendar_data = prepare_calendar_data(calendar_data)
    
    merged_data = pd.merge(
        traffic_data,
        calendar_data,
        on="date",
        how="left",
        validate="many_to_one"
    )
    
    print("Records before merging:", len(traffic_data))
    print("Records after merging:", len(merged_data))
    
    return merged_data

def create_features(traffic_data):
    print("\n========== FEATURE ENGINEERING ==========")
    
    traffic_data["timestamp"] = pd.to_datetime(
        traffic_data["timestamp"]
    )
    
    traffic_data["date"] = pd.to_datetime(
        traffic_data["date"]
    )
    
    traffic_data = traffic_data.sort_values(
        ["road_id", "timestamp"]
    ).copy()
    
    # Time-based features
    traffic_data["hour_num"] = (
        traffic_data["timestamp"].dt.hour
    )
    
    traffic_data["day_of_week"] = (
        traffic_data["timestamp"].dt.day_of_week
    )
    
    traffic_data["is_weekend"] = (
        traffic_data["day_of_week"] >= 5
    ).astype(int)
    
    traffic_data["hour_sin"] = np.sin(
        2 * np.pi * traffic_data["hour_num"] / 24
    )
    
    traffic_data["hour_cos"] = np.cos(
        2 * np.pi * traffic_data["hour_num"] / 24
    )
    
    traffic_data["day_sin"] = np.sin(
        2 * np.pi * traffic_data["day_of_week"] / 7
    )
    
    traffic_data["day_cos"] = np.cos(
        2 * np.pi * traffic_data["day_of_week"] / 7
    )
    
    traffic_data["is_peak_period"] = (
        traffic_data["hour_num"].between(7, 10) |
        traffic_data["hour_num"].between(16, 19)
    ).astype(int)
    
    # Traffic-based features
    traffic_data["volume_capacity_ratio"] = (
        traffic_data["traffic_volume"] /
        (traffic_data["road_capacity"] / 2)
    )
    
    traffic_data["capacity_headroom"] = (
        traffic_data["road_capacity"] / 2 -
        traffic_data["traffic_volume"]
    )
    
    for lag in [1, 2, 48]:
        traffic_data[f"volume_lag_{lag}"] = (
            traffic_data.groupby("road_id")["traffic_volume"]
            .shift(lag)
        )
    
    for window in [4, 8]:
        traffic_data[f"volume_rolling_mean_{window}"] = (
            traffic_data.groupby("road_id")["traffic_volume"]
            .transform(
                lambda values: (
                    values.shift(1).rolling(window).mean()
                )
            )
        )
        
        traffic_data[f"volume_rolling_std_{window}"] = (
            traffic_data.groupby("road_id")["traffic_volume"]
            .transform(
                lambda values: (
                    values.shift(1).rolling(window).std()
                )
            )
        )
    
    # Weather-based features
    traffic_data["weather_condition"] = (
        traffic_data["weather_condition"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    
    traffic_data["rain_flag"] = (
        traffic_data["rainfall"] > 0
    ).astype(int)
    
    # Low visibility means visibility below 5000 meters
    traffic_data["low_visibility_flag"] = (
        traffic_data["visibility"] < 5000
    ).astype(int)
    
    temperature_limits = traffic_data["temperature"].quantile(
        [0.33, 0.66]
    )
    
    traffic_data["temperature_band"] = pd.cut(
        traffic_data["temperature"],
        bins=[
            -np.inf,
            temperature_limits.iloc[0],
            temperature_limits.iloc[1],
            np.inf
        ],
        labels=["Low", "Medium", "High"]
    )
    
    print("Low visibility threshold: 5000")
    print(
        "Temperature band limits:",
        temperature_limits.to_dict()
    )
    
    # Holiday and peak-period interaction
    
    if "public_holiday" in traffic_data.columns:
        traffic_data["holiday_peak_interaction"] = (
            traffic_data["public_holiday"] *
            traffic_data["is_peak_period"]
        )
    
    # Event proximity
    
    traffic_data["event_proximity"] = 0
    
    if "event_flag" in traffic_data.columns:
        event_dates = traffic_data.loc[
            traffic_data["event_flag"] == 1,
            "date"
        ].dropna().unique()
        
        nearby_event_dates = set()
        
        for event_date in event_dates:
            event_date = pd.Timestamp(event_date).normalize()
            
            nearby_event_dates.add(event_date)
            
            nearby_event_dates.add(
                event_date - pd.Timedelta(days=1)
            )
            
            nearby_event_dates.add(
                event_date + pd.Timedelta(days=1)
            )
        
        traffic_data["event_proximity"] = (
            traffic_data["date"].dt.normalize()
            .isin(nearby_event_dates)
            .astype(int)
        )
    
    print("Feature engineering completed!")
    
    return traffic_data

def validate_processed_data(traffic_data):
    print("\n========== FINAL DATA VALIDATION ==========")
    
    print("Dataset shape:", traffic_data.shape)
    
    print("\nMissing values:")
    print(traffic_data.isnull().sum())
    
    print(
        "\nDuplicate road-time records:",
        traffic_data.duplicated(
            subset=["road_id", "timestamp"]
        ).sum()
    )
    
    print(
        "\nNegative traffic volume:",
        (traffic_data["traffic_volume"] < 0).sum()
    )
    
    print(
        "\nInvalid occupancy values:",
        (
            (traffic_data["occupancy"] < 0) |
            (traffic_data["occupancy"] > 100)
        ).sum()
    )
    
    print("\nLow visibility flag distribution:")
    print(
        traffic_data["low_visibility_flag"].value_counts()
    )
    
    print("\nCongestion level counts:")
    print(traffic_data["congestion_level"].value_counts())
    
    print("\nValidation completed!")

def save_processed_data(traffic_data):
    print("\n========== SAVING PROCESSED DATA ==========")
    
    processed_path.mkdir(
        parents=True,
        exist_ok=True
    )
    
    output_file = (
        processed_path / "flowcast_processed_data.csv"
    )
    
    traffic_data.to_csv(
        output_file,
        index=False
    )
    
    print("Processed data saved:", output_file)
    print("Final dataset shape:", traffic_data.shape)

if __name__ == "__main__":
    traffic_data, weather_data, calendar_data = load_cleaned_data()
    
    traffic_data = merge_weather_data(
        traffic_data,
        weather_data
    )
    
    traffic_data = merge_calendar_data(
        traffic_data,
        calendar_data
    )
    
    traffic_data = create_features(traffic_data)
    
    validate_processed_data(traffic_data)
    
    save_processed_data(traffic_data)
