import pandas as pd
import json

from project_config import get_data_path, get_run_dir, get_run_id

data_path = get_data_path("raw_data")
RUN_DIR = get_run_dir(get_run_id("pipeline"))

def load_data():
    print("Loading FlowCast datasets...")
    
    traffic_data = pd.read_csv(
        data_path / "traffic_sensor_log.csv"
    )
    weather_data = pd.read_csv(
        data_path / "weather_observations.csv"
    )
    calendar_data = pd.read_csv(
        data_path / "calendar_events.csv"
    )
    
    print("\nAll datasets loaded successfully!")
    
    return traffic_data, weather_data, calendar_data


def check_data(traffic_data, weather_data, calendar_data):
    datasets = {
        "Traffic Data": traffic_data,
        "Weather Data": weather_data,
        "Calendar Data": calendar_data,
    }
    
    for name, data in datasets.items():
        print("\n------------------------------")
        print(name)
        print("------------------------------")
        
        print("Shape:", data.shape)
        print("\nColumns:")
        print(data.columns.tolist())
        print("\nMissing Values:")
        print(data.isnull().sum())
        print("\nDuplicate Rows:", data.duplicated().sum())


def check_schema(traffic_data, weather_data, calendar_data):
    required_columns = {
        "Traffic Data": [
            "road_id", "road_name", "latitude", "longitude",
            "weather_station_id", "date", "time", "traffic_volume",
            "vehicle_count", "vehicle_type_dist", "avg_speed",
            "occupancy", "congestion_level", "travel_time",
            "accident_count", "signal_timing", "road_capacity",
        ],
        "Weather Data": [
            "station_id", "date", "time", "weather_condition",
            "temperature", "rainfall", "visibility",
        ],
        "Calendar Data": [
            "date", "public_holiday", "holiday_name",
            "event_flag", "event_name", "roadwork_flag",
        ],
    }
    
    datasets = {
        "Traffic Data": traffic_data,
        "Weather Data": weather_data,
        "Calendar Data": calendar_data,
    }
    
    print("\n========== SCHEMA VALIDATION ==========")
    
    for name, data in datasets.items():
        missing_columns = [
            column for column in required_columns[name]
            if column not in data.columns
        ]
        
        print("\n", name)
        
        if not missing_columns:
            print("Schema validation passed!")
        else:
            print("Missing columns:", missing_columns)


def check_date_time(traffic_data, weather_data, calendar_data):
    print("\n========== DATE AND TIME VALIDATION ==========")
    
    traffic_dates = pd.to_datetime(
        traffic_data["date"],
        format="%Y-%m-%d",
        errors="coerce",
    )
    traffic_times = pd.to_datetime(
        traffic_data["time"],
        format="%H:%M",
        errors="coerce",
    )
    
    print("\nTraffic Data")
    print("Invalid dates:", traffic_dates.isna().sum())
    print("Invalid times:", traffic_times.isna().sum())
    
    weather_dates = pd.to_datetime(
        weather_data["date"],
        format="%d/%m/%Y",
        errors="coerce",
    )
    weather_times = pd.to_datetime(
        weather_data["time"],
        format="%H:%M",
        errors="coerce",
    )
    
    print("\nWeather Data")
    print("Invalid dates:", weather_dates.isna().sum())
    print("Invalid times:", weather_times.isna().sum())
    
    calendar_dates = pd.to_datetime(
        calendar_data["date"],
        format="%Y-%m-%d",
        errors="coerce",
    )
    
    print("\nCalendar Data")
    print("Invalid dates:", calendar_dates.isna().sum())


def check_traffic_quality(traffic_data, weather_data):
    print("\n========== TRAFFIC DATA VALIDATION ==========")
    
    duplicates = traffic_data.duplicated(
        subset=["road_id", "date", "time"]
    ).sum()
    
    print("Duplicate road-time records:", duplicates)
    print(
        "Negative traffic volume:",
        (traffic_data["traffic_volume"] < 0).sum(),
    )
    print(
        "Speed above 200:",
        (traffic_data["avg_speed"] > 200).sum(),
    )
    print(
        "Occupancy above 100:",
        (traffic_data["occupancy"] > 100).sum(),
    )
    
    invalid_json = 0
    
    for value in traffic_data["vehicle_type_dist"].dropna():
        try:
            json.loads(value)
        except (ValueError, TypeError):
            invalid_json += 1
    
    print("Invalid vehicle type JSON:", invalid_json)
    
    print("\n========== DATE FORMAT CHECK ==========")
    print("Traffic dates:", traffic_data["date"].head().tolist())
    print("Weather dates:", weather_data["date"].head().tolist())
    
    print("\n========== DATA TYPES ==========")
    print(traffic_data.dtypes)


def identify_invalid_records(traffic_data):
    print("\n========== INVALID RECORDS CHECK ==========")
    
    negative_volume = traffic_data[
        traffic_data["traffic_volume"] < 0
    ]
    invalid_speed = traffic_data[
        traffic_data["avg_speed"] > 200
    ]
    invalid_occupancy = traffic_data[
        traffic_data["occupancy"] > 100
    ]
    duplicate_records = traffic_data[
        traffic_data.duplicated(
            subset=["road_id", "date", "time"],
            keep="first",
        )
    ]
    
    print("Negative traffic volume:", len(negative_volume))
    print("Invalid speed:", len(invalid_speed))
    print("Invalid occupancy:", len(invalid_occupancy))
    print("Duplicate records:", len(duplicate_records))
    
    return (
        negative_volume,
        invalid_speed,
        invalid_occupancy,
        duplicate_records,
    )


def save_rejected_records(traffic_data):
    negative_volume = traffic_data["traffic_volume"] < 0
    invalid_speed = traffic_data["avg_speed"] > 200
    invalid_occupancy = traffic_data["occupancy"] > 100
    
    duplicate_records = traffic_data.duplicated(
        subset=["road_id", "date", "time"],
        keep="first",
    )
    
    invalid_mask = (
        negative_volume
        | invalid_speed
        | invalid_occupancy
        | duplicate_records
    )
    
    rejected_data = traffic_data[invalid_mask].copy()
    rejected_data["rejection_reason"] = ""
    
    rejected_data.loc[
        negative_volume[invalid_mask], "rejection_reason"
    ] += "Negative traffic volume; "
    
    rejected_data.loc[
        invalid_speed[invalid_mask], "rejection_reason"
    ] += "Speed above 200; "
    
    rejected_data.loc[
        invalid_occupancy[invalid_mask], "rejection_reason"
    ] += "Occupancy above 100; "
    
    rejected_data.loc[
        duplicate_records[invalid_mask], "rejection_reason"
    ] += "Duplicate road-time record; "
    
    ingest_path = RUN_DIR / "ingest"
    ingest_path.mkdir(parents=True, exist_ok=True)
    
    output_file = ingest_path / "rejected_traffic_records.csv"
    
    if output_file.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run output: {output_file}"
        )
    
    rejected_data.to_csv(output_file, index=False)
    
    print("Total rejected records:", len(rejected_data))
    print("Saved to:", output_file)


def check_duplicate_details(traffic_data):
    print("\n========== DUPLICATE DETAILS ==========")
    
    duplicate_data = traffic_data[
        traffic_data.duplicated(
            subset=["road_id", "date", "time"],
            keep=False,
        )
    ]
    
    print("Total rows in duplicate groups:", len(duplicate_data))
    
    print(
        "Unique duplicate road-time groups:",
        duplicate_data.groupby(
            ["road_id", "date", "time"]
        ).ngroups,
    )
    
    print(
        "Fully identical duplicate rows:",
        duplicate_data.duplicated().sum(),
    )


if __name__ == "__main__":
    traffic_data, weather_data, calendar_data = load_data()
    
    check_data(traffic_data, weather_data, calendar_data)
    check_traffic_quality(traffic_data, weather_data)
    check_schema(traffic_data, weather_data, calendar_data)
    check_date_time(traffic_data, weather_data, calendar_data)
    check_duplicate_details(traffic_data)
    
    identify_invalid_records(traffic_data)
    save_rejected_records(traffic_data)
