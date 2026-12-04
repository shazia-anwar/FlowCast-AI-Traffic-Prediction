import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def test_cleaned_traffic_data():
    file_path = PROJECT_ROOT / "data/interim/cleaned_traffic_data.csv"
    
    assert file_path.exists()
    
    data = pd.read_csv(file_path)
    
    assert len(data) > 0
    assert "road_id" in data.columns
    assert "traffic_volume" in data.columns

def test_cleaned_weather_data():
    file_path = PROJECT_ROOT / "data/interim/cleaned_weather_data.csv"
    
    assert file_path.exists()
    
    data = pd.read_csv(file_path)
    
    assert len(data) > 0
    assert "station_id" in data.columns
    assert "weather_condition" in data.columns

def test_cleaned_calendar_data():
    file_path = PROJECT_ROOT / "data/interim/cleaned_calendar_data.csv"
    
    assert file_path.exists()
    
    data = pd.read_csv(file_path)
    
    assert len(data) > 0
    assert "date" in data.columns
    assert "public_holiday" in data.columns

def test_processed_dataset():
    file_path = PROJECT_ROOT / "data/processed/flowcast_processed_data.csv"
    
    assert file_path.exists()
    
    data = pd.read_csv(file_path)
    
    assert len(data) > 0
    assert "road_id" in data.columns
    assert "timestamp" in data.columns
    assert "traffic_volume" in data.columns