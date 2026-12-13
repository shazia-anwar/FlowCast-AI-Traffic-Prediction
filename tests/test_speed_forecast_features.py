import sys
import numpy as np
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import create_features

def make_traffic_data(speed_values):
    timestamps = pd.date_range("2025-01-01", periods=len(speed_values), freq="30min")
    return pd.DataFrame({
        "road_id": "R1",
        "timestamp": timestamps,
        "date": timestamps.normalize(),
        "time": timestamps.strftime("%H:%M"),
        "traffic_volume": np.arange(len(speed_values), dtype=float) + 100,
        "road_capacity": 1000,
        "avg_speed": speed_values,
        "temperature": 20.0,
        "rainfall": 0.0,
        "visibility": 10000.0,
        "weather_condition": "clear",
        "public_holiday": 0,
        "event_flag": 0,
    })

def test_speed_lags_and_rolling_statistics_use_only_prior_windows():
    speeds = np.arange(60, dtype=float) + 20
    original = create_features(make_traffic_data(speeds.copy()))
    
    changed_speeds = speeds.copy()
    changed_speeds[10] = 999.0
    changed = create_features(make_traffic_data(changed_speeds))
    
    assert original.loc[1, "speed_lag_1"] == speeds[0]
    assert original.loc[2, "speed_lag_2"] == speeds[0]
    assert original.loc[48, "speed_lag_48"] == speeds[0]
    assert original.loc[4, "speed_rolling_mean_4"] == np.mean(speeds[:4])
    assert original.loc[8, "speed_rolling_std_8"] == np.std(speeds[:8], ddof=1)
    
    pd.testing.assert_series_equal(
        original.loc[:9, "speed_rolling_mean_4"],
        changed.loc[:9, "speed_rolling_mean_4"],
    )
    
    pd.testing.assert_series_equal(
        original.loc[:9, "speed_rolling_std_8"],
        changed.loc[:9, "speed_rolling_std_8"],
    )
