import json
import numpy as np
import pandas as pd

from pathlib import Path
from project_config import get_data_path, get_run_dir, get_run_id


project_path = Path(__file__).resolve().parent.parent
data_path = get_data_path("raw_data")

RUN_ID = get_run_id("pipeline")
RUN_DIR = get_run_dir(RUN_ID)


def load_data():
    print("Loading raw datasets...")
    
    traffic_data = pd.read_csv(data_path / "traffic_sensor_log.csv")
    weather_data = pd.read_csv(data_path / "weather_observations.csv")
    calendar_data = pd.read_csv(data_path / "calendar_events.csv")
    
    print("All datasets loaded successfully!")
    
    return traffic_data, weather_data, calendar_data

def prepare_dates(traffic_data, weather_data, calendar_data):
    print("\n========== DATE AND TIME PREPARATION ==========")
    
    traffic_data["date"] = pd.to_datetime(
        traffic_data["date"], errors="coerce"
    )
    
    traffic_data["timestamp"] = pd.to_datetime(
        traffic_data["date"].dt.strftime("%Y-%m-%d") + " "
        + traffic_data["time"].astype(str),
        errors="coerce"
    )
    
    weather_data["date"] = pd.to_datetime(
        weather_data["date"], dayfirst=True, errors="coerce"
    )
    
    weather_data["timestamp"] = pd.to_datetime(
        weather_data["date"].dt.strftime("%Y-%m-%d") + " "
        + weather_data["time"].astype(str),
        errors="coerce"
    )
    
    calendar_data["date"] = pd.to_datetime(
        calendar_data["date"], errors="coerce"
    )
    
    print("Invalid traffic timestamps:", traffic_data["timestamp"].isnull().sum())
    print("Invalid weather timestamps:", weather_data["timestamp"].isnull().sum())
    print("Invalid calendar dates:", calendar_data["date"].isnull().sum())
    
    return traffic_data, weather_data, calendar_data

def check_numeric_columns(traffic_data, weather_data):
    traffic_columns = [
        "traffic_volume", "vehicle_count", "avg_speed",
        "occupancy", "travel_time", "accident_count",
        "signal_timing", "road_capacity"
    ]
    
    weather_columns = ["temperature", "rainfall", "visibility"]
    
    for column in traffic_columns:
        if column in traffic_data.columns:
            traffic_data[column] = pd.to_numeric(
                traffic_data[column], errors="coerce"
            )
    
    for column in weather_columns:
        if column in weather_data.columns:
            weather_data[column] = pd.to_numeric(
                weather_data[column], errors="coerce"
            )
    
    return traffic_data, weather_data

def save_rejected_records(traffic_data):
    print("\n========== REJECTED RECORDS ==========")
    
    rejected_data = traffic_data.copy()
    
    reasons = pd.Series("", index=rejected_data.index, dtype="object")
    
    checks = {
        "duplicate": rejected_data.duplicated(
            subset=["road_id", "date", "time"], keep="first"
        ),
        "negative_traffic_volume": rejected_data["traffic_volume"] < 0,
        "invalid_speed": (
            (rejected_data["avg_speed"] < 0)
            | (rejected_data["avg_speed"] > 200)
        ),
        "invalid_occupancy": (
            (rejected_data["occupancy"] < 0)
            | (rejected_data["occupancy"] > 100)
        ),
        "invalid_timestamp": rejected_data["timestamp"].isnull(),
        "invalid_road_capacity": rejected_data["road_capacity"] <= 0
    }
    
    rejected_mask = pd.Series(False, index=rejected_data.index)
    
    for reason, mask in checks.items():
        mask = mask.fillna(False)
        rejected_mask |= mask
        reasons.loc[mask] += reason + "; "
    
    rejected_data = rejected_data.loc[rejected_mask].copy()
    rejected_data["rejection_reason"] = reasons.loc[rejected_mask]
    
    output_path = RUN_DIR / "interim"
    output_path.mkdir(parents=True, exist_ok=True)
    
    rejected_data.to_csv(
        output_path / "rejected_traffic_records.csv",
        index=False
    )
    
    print("Rejected records:", len(rejected_data))
    print("Rejected records saved successfully!")
    
    return rejected_data

def remove_duplicates(traffic_data):
    print("\n========== DUPLICATE REMOVAL ==========")
    
    before_count = len(traffic_data)
    
    traffic_data["_completeness"] = traffic_data.notna().sum(axis=1)
    
    traffic_data = traffic_data.sort_values(
        "_completeness", ascending=False
    )
    
    traffic_data = traffic_data.drop_duplicates(
        subset=["road_id", "date", "time"], keep="first"
    )
    
    traffic_data = traffic_data.drop(columns=["_completeness"])
    
    print("Records before removal:", before_count)
    print("Duplicate records removed:", before_count - len(traffic_data))
    print("Records after removal:", len(traffic_data))
    
    return traffic_data

def fix_invalid_values(traffic_data):
    print("\n========== INVALID VALUE HANDLING ==========")
    
    invalid_volume = traffic_data["traffic_volume"] < 0
    print("Negative traffic volume:", invalid_volume.sum())
    traffic_data.loc[invalid_volume, "traffic_volume"] = np.nan
    
    invalid_speed = (
        (traffic_data["avg_speed"] < 0)
        | (traffic_data["avg_speed"] > 200)
    )
    
    print("Invalid speed:", invalid_speed.sum())
    traffic_data.loc[invalid_speed, "avg_speed"] = np.nan
    
    invalid_occupancy = (
        (traffic_data["occupancy"] < 0)
        | (traffic_data["occupancy"] > 100)
    )
    
    print("Invalid occupancy:", invalid_occupancy.sum())
    traffic_data.loc[invalid_occupancy, "occupancy"] = np.nan
    
    for column in [
        "vehicle_count", "travel_time",
        "accident_count", "signal_timing"
    ]:
        if column in traffic_data.columns:
            invalid_values = traffic_data[column] < 0
            print(f"Invalid {column} values:", invalid_values.sum())
            traffic_data.loc[invalid_values, column] = np.nan
    
    return traffic_data

def check_iqr_outliers(traffic_data):
    print("\n========== IQR OUTLIER ANALYSIS ==========")
    
    outlier_summary = {}
    
    columns = [
        "traffic_volume", "vehicle_count",
        "avg_speed", "occupancy", "travel_time"
    ]
    
    for column in columns:
        if column not in traffic_data.columns:
            continue
        
        values = traffic_data[column].dropna()
        
        if len(values) == 0:
            continue
        
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        
        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr
        
        outlier_count = (
            (values < lower_limit) | (values > upper_limit)
        ).sum()
        
        outlier_summary[column] = {
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
            "outlier_count": int(outlier_count)
        }
        
        print(f"\n{column}")
        print("Lower limit:", round(lower_limit, 2))
        print("Upper limit:", round(upper_limit, 2))
        print("Outliers:", outlier_count)
    
    print("\nIQR outliers are identified for review.")
    print("Valid high traffic observations are retained.")
    
    return outlier_summary

def parse_vehicle_type_data(traffic_data):
    print("\n========== VEHICLE TYPE JSON VALIDATION ==========")
    
    invalid_count = 0
    
    def validate_json(value):
        nonlocal invalid_count
        
        if pd.isna(value):
            return np.nan
        
        try:
            parsed_value = json.loads(value)
            
            if not isinstance(parsed_value, (dict, list)):
                invalid_count += 1
                return np.nan
            
            return json.dumps(parsed_value)
        
        except (ValueError, TypeError):
            invalid_count += 1
            return np.nan
    
    traffic_data["vehicle_type_dist"] = (
        traffic_data["vehicle_type_dist"].apply(validate_json)
    )
    
    print("Invalid JSON records:", invalid_count)
    
    return traffic_data, invalid_count

def harmonize_weather(weather_data):
    print("\n========== WEATHER CATEGORY HARMONISATION ==========")
    
    weather_data["weather_condition"] = (
        weather_data["weather_condition"]
        .astype("string")
        .str.strip()
        .str.lower()
    )
    
    weather_mapping = {
        "rainy": "rain",
        "foggy": "fog"
    }
    
    weather_data["weather_condition"] = (
        weather_data["weather_condition"].replace(weather_mapping)
    )
    
    print("\nWeather categories after cleaning:")
    print(weather_data["weather_condition"].value_counts(dropna=False))
    
    return weather_data

def remove_weather_duplicates(weather_data):
    print("\n========== WEATHER DUPLICATE REMOVAL ==========")
    
    before_count = len(weather_data)
    
    weather_data = weather_data.drop_duplicates(
        subset=["station_id", "date", "time"], keep="first"
    )
    
    print("Weather duplicates removed:", before_count - len(weather_data))
    
    return weather_data

def fill_missing_column(data, column, group_columns):
    data[column] = data.groupby(group_columns)[column].transform(
        lambda values: values.interpolate(
            method="linear",
            limit=2,
            limit_area="inside"
        )
    )
    
    for group_column in group_columns:
        data[column] = data[column].fillna(
            data.groupby(group_column)[column].transform("median")
        )
    
    data[column] = data[column].fillna(data[column].median())
    
    return data

def fill_missing_column_past_only(data, column, group_columns):
    data = data.sort_values(group_columns + ["timestamp"]).copy()
    
    data[column] = data.groupby(
        group_columns, sort=False
    )[column].ffill()
    
    return data

def fill_missing_traffic_data(traffic_data):
    print("\n========== TRAFFIC DATA IMPUTATION ==========")
    
    traffic_data = traffic_data.sort_values(
        ["road_id", "timestamp"]
    ).copy()
    
    for column in ["traffic_volume", "avg_speed", "occupancy"]:
        before_count = traffic_data[column].isnull().sum()
        
        traffic_data = fill_missing_column(
            traffic_data, column, ["road_id"]
        )
        
        after_count = traffic_data[column].isnull().sum()
        
        print(f"\n{column}")
        print("Missing before:", before_count)
        print("Missing after:", after_count)
    
    return traffic_data

def fill_missing_congestion(traffic_data):
    print("\n========== CONGESTION LEVEL IMPUTATION ==========")
    
    before_count = traffic_data["congestion_level"].isnull().sum()
    
    ratio = (
        traffic_data["traffic_volume"]
        / (traffic_data["road_capacity"] / 2)
    )
    
    missing = traffic_data["congestion_level"].isnull()
    
    traffic_data.loc[
        missing & (ratio < 0.50), "congestion_level"
    ] = "Free-flow"
    
    traffic_data.loc[
        missing & (ratio >= 0.50) & (ratio < 0.80),
        "congestion_level"
    ] = "Moderate"
    
    traffic_data.loc[
        missing & (ratio >= 0.80) & (ratio < 1.00),
        "congestion_level"
    ] = "Heavy"
    
    traffic_data.loc[
        missing & (ratio >= 1.00), "congestion_level"
    ] = "Severe"
    
    print("Missing before:", before_count)
    print("Missing after:", traffic_data["congestion_level"].isnull().sum())
    
    return traffic_data

def fill_missing_weather(weather_data):
    print("\n========== WEATHER DATA IMPUTATION ==========")
    
    weather_data = weather_data.sort_values(
        ["station_id", "timestamp"]
    ).copy()
    
    for column in ["temperature", "visibility"]:
        before_count = weather_data[column].isnull().sum()
        
        weather_data = fill_missing_column(
            weather_data, column, ["station_id"]
        )
        
        after_count = weather_data[column].isnull().sum()
        
        print(f"\n{column}")
        print("Missing before:", before_count)
        print("Missing after:", after_count)
    
    return weather_data

def validate_cleaned_data(traffic_data, weather_data):
    print("\n========== FINAL CLEANING VALIDATION ==========")
    
    print("\nTraffic dataset shape:", traffic_data.shape)
    print("Weather dataset shape:", weather_data.shape)
    
    print(
        "\nTraffic duplicate road-time records:",
        traffic_data.duplicated(
            subset=["road_id", "date", "time"]
        ).sum()
    )
    
    print(
        "Weather duplicate station-time records:",
        weather_data.duplicated(
            subset=["station_id", "date", "time"]
        ).sum()
    )
    
    print("\nTraffic missing values:")
    print(traffic_data.isnull().sum())
    
    print("\nWeather missing values:")
    print(weather_data.isnull().sum())
    
    print("\nNegative traffic volume:", (traffic_data["traffic_volume"] < 0).sum())
    
    print(
        "Invalid speed:",
        (
            (traffic_data["avg_speed"] < 0)
            | (traffic_data["avg_speed"] > 200)
        ).sum()
    )
    
    print(
        "Invalid occupancy:",
        (
            (traffic_data["occupancy"] < 0)
            | (traffic_data["occupancy"] > 100)
        ).sum()
    )
    
    print("\nCongestion distribution:")
    print(traffic_data["congestion_level"].value_counts())

def save_cleaned_data(traffic_data, weather_data, calendar_data):
    print("\n========== SAVING CLEANED DATA ==========")
    
    output_path = RUN_DIR / "interim" / "descriptive"
    output_path.mkdir(parents=True, exist_ok=True)
    
    traffic_data.to_csv(
        output_path / "cleaned_traffic_data.csv", index=False
    )
    
    weather_data.to_csv(
        output_path / "cleaned_weather_data.csv", index=False
    )
    
    calendar_data.to_csv(
        output_path / "cleaned_calendar_data.csv", index=False
    )
    
    print("Cleaned datasets saved successfully!")

def save_quality_report(
    traffic_data,
    weather_data,
    calendar_data,
    rejected_data,
    outlier_summary,
    invalid_json_count
):
    print("\n========== DATA QUALITY REPORT ==========")
    
    report_file = RUN_DIR / "reports" / "data_quality.md"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    
    lines = [
        "# FlowCast Data Quality Report",
        "",
        "## Dataset Information",
        "",
        f"- Traffic records: {len(traffic_data)}",
        f"- Weather records: {len(weather_data)}",
        f"- Calendar records: {len(calendar_data)}",
        f"- Traffic roads: {traffic_data['road_id'].nunique()}",
        f"- Rejected traffic records: {len(rejected_data)}",
        "",
        "## Missing Values",
        "",
        "### Traffic Data",
        "",
        traffic_data.isnull().sum().to_string(),
        "",
        "### Weather Data",
        "",
        weather_data.isnull().sum().to_string(),
        "",
        "## IQR Outlier Analysis",
        "",
        "| Column | Lower Limit | Upper Limit | Outliers |",
        "|---|---:|---:|---:|"
    ]
    
    for column, result in outlier_summary.items():
        lines.append(
            f"| {column} | {result['lower_limit']:.2f} | "
            f"{result['upper_limit']:.2f} | {result['outlier_count']} |"
        )
    
    lines.extend([
        "",
        "Valid high traffic observations were retained.",
        "",
        "## JSON Validation",
        "",
        f"- Invalid vehicle type JSON records: {invalid_json_count}",
        "",
        "## Weather Category Harmonisation",
        "",
        weather_data["weather_condition"].value_counts(
            dropna=False
        ).to_string(),
        "",
        "## Congestion Distribution",
        "",
        traffic_data["congestion_level"].value_counts().to_string(),
        "",
        "## Cleaning Summary",
        "",
        "- Duplicate traffic records removed.",
        "- Invalid numeric values converted to missing values.",
        "- Missing traffic and weather values imputed.",
        "- Congestion labels derived using the PRD V/C thresholds.",
        "- Weather labels harmonised.",
        "- Vehicle type JSON records validated.",
        "- Raw datasets preserved unchanged."
    ])
    
    report_file.write_text("\n".join(lines), encoding="utf-8")
    
    print("Data quality report saved:", report_file)

def ensure_fresh_run_directory():
    ingestion_rejections = (
        RUN_DIR / "ingest" / "rejected_traffic_records.csv"
    )
    
    if not RUN_DIR.exists():
        return
    
    for path in RUN_DIR.iterdir():
        if path == ingestion_rejections.parent:
            contents = list(path.iterdir())
            
            if (
                ingestion_rejections.is_file()
                and len(contents) == 1
                and contents[0] == ingestion_rejections
            ):
                continue
        
        raise FileExistsError(
            f"Run outputs already exist under {RUN_DIR}; "
            f"unexpected entry: {path}. Choose a new RUN_ID before rerunning."
        )

if __name__ == "__main__":
    ensure_fresh_run_directory()
    
    traffic_data, weather_data, calendar_data = load_data()
    
    print("\nOriginal dataset shapes:")
    print("Traffic:", traffic_data.shape)
    print("Weather:", weather_data.shape)
    print("Calendar:", calendar_data.shape)
    
    traffic_data, weather_data, calendar_data = prepare_dates(
        traffic_data, weather_data, calendar_data
    )
    
    traffic_data, weather_data = check_numeric_columns(
        traffic_data, weather_data
    )
    
    rejected_data = save_rejected_records(traffic_data)
    traffic_data = remove_duplicates(traffic_data)
    traffic_data = fix_invalid_values(traffic_data)
    
    outlier_summary = check_iqr_outliers(traffic_data)
    
    traffic_data, invalid_json_count = parse_vehicle_type_data(
        traffic_data
    )
    
    model_traffic_data = traffic_data.copy()
    
    traffic_data = fill_missing_traffic_data(traffic_data)
    traffic_data = fill_missing_congestion(traffic_data)
    
    weather_data = remove_weather_duplicates(weather_data)
    weather_data = harmonize_weather(weather_data)
    
    model_weather_data = weather_data.copy()
    
    weather_data = fill_missing_weather(weather_data)
    
    model_traffic_data = model_traffic_data.sort_values(
        ["road_id", "timestamp"]
    ).copy()
    
    for column in ["traffic_volume", "avg_speed", "occupancy"]:
        model_traffic_data = fill_missing_column_past_only(
            model_traffic_data, column, ["road_id"]
        )
    
    model_traffic_data = fill_missing_congestion(model_traffic_data)
    
    model_weather_data = model_weather_data.sort_values(
        ["station_id", "timestamp"]
    ).copy()
    
    for column in ["temperature", "visibility"]:
        model_weather_data = fill_missing_column_past_only(
            model_weather_data, column, ["station_id"]
        )
    
    model_interim_path = RUN_DIR / "interim"
    model_interim_path.mkdir(parents=True, exist_ok=True)
    
    model_traffic_data.to_csv(
        model_interim_path / "model_traffic_data.csv",
        index=False
    )
    
    model_weather_data.to_csv(
        model_interim_path / "model_weather_data.csv",
        index=False
    )
    
    calendar_data.to_csv(
        model_interim_path / "model_calendar_data.csv",
        index=False
    )
    
    print("Past-only model inputs saved to:", model_interim_path)
    
    validate_cleaned_data(traffic_data, weather_data)
    
    save_cleaned_data(
        traffic_data, weather_data, calendar_data
    )
    
    save_quality_report(
        traffic_data,
        weather_data,
        calendar_data,
        rejected_data,
        outlier_summary,
        invalid_json_count
    )
