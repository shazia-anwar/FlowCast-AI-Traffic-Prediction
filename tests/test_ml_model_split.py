import sys
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_models import split_data

def build_two_road_timeline():
    timestamps = pd.date_range(
        "2025-01-01",
        periods=20,
        freq="30min",
    )
    
    rows = []
    
    for road_id in ["R1", "R2"]:
        for index in range(len(timestamps) - 1):
            row = {
                "road_id": road_id,
                "timestamp": timestamps[index],
                "next_timestamp": timestamps[index + 1],
            }
            
            rows.append(row)
    
    data = pd.DataFrame(rows)
    
    features = pd.DataFrame(
        {"feature_value": range(len(data))},
        index=data.index,
    )
    
    return data, features, sorted(data["timestamp"].unique())


def row_index(data, road_id, origin_time):
    matches = data.index[
        (data["road_id"] == road_id)
        & (data["timestamp"] == origin_time)
    ]
    
    assert len(matches) == 1
    
    return matches[0]


def test_targets_on_train_and_validation_boundaries_stay_in_earlier_split():
    data, features, timestamps = build_two_road_timeline()
    
    _, _, _, train_mask, validation_mask, _ = split_data(data, features)
    
    train_boundary = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_boundary = timestamps[int(len(timestamps) * 0.85) - 1]
    
    train_time = train_boundary - pd.Timedelta(minutes=30)
    validation_time = validation_boundary - pd.Timedelta(minutes=30)
    
    train_target_row = row_index(data, "R1", train_time)
    validation_target_row = row_index(data, "R1", validation_time)
    
    assert data.loc[train_target_row, "next_timestamp"] == train_boundary
    assert train_mask.loc[train_target_row]
    
    assert data.loc[validation_target_row, "next_timestamp"] == validation_boundary
    assert validation_mask.loc[validation_target_row]


def test_rows_crossing_train_and_validation_boundaries_are_purged():
    data, features, timestamps = build_two_road_timeline()
    
    _, _, _, train_mask, validation_mask, test_mask = split_data(data, features)
    
    train_boundary = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_boundary = timestamps[int(len(timestamps) * 0.85) - 1]
    
    train_row = row_index(data, "R1", train_boundary)
    validation_row = row_index(data, "R1", validation_boundary)
    
    assigned = train_mask | validation_mask | test_mask
    
    assert data.loc[train_row, "next_timestamp"] > train_boundary
    assert not assigned.loc[train_row]
    
    assert data.loc[validation_row, "next_timestamp"] > validation_boundary
    assert not assigned.loc[validation_row]


def test_samples_strictly_inside_each_split_are_retained():
    data, features, timestamps = build_two_road_timeline()
    
    _, _, _, train_mask, validation_mask, test_mask = split_data(data, features)
    
    train_boundary = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_boundary = timestamps[int(len(timestamps) * 0.85) - 1]
    
    train_time = train_boundary - pd.Timedelta(minutes=60)
    validation_time = train_boundary + pd.Timedelta(minutes=30)
    test_time = validation_boundary + pd.Timedelta(minutes=30)
    
    train_row = row_index(data, "R1", train_time)
    validation_row = row_index(data, "R1", validation_time)
    test_row = row_index(data, "R1", test_time)
    
    assert train_mask.loc[train_row]
    assert validation_mask.loc[validation_row]
    assert test_mask.loc[test_row]


def test_masks_are_disjoint_and_purged_rows_are_unassigned():
    data, features, timestamps = build_two_road_timeline()
    
    _, _, _, train_mask, validation_mask, test_mask = split_data(data, features)
    
    assigned = train_mask | validation_mask | test_mask
    purged = ~assigned
    
    assert not (train_mask & validation_mask).any()
    assert not (train_mask & test_mask).any()
    assert not (validation_mask & test_mask).any()
    
    assert purged.any()
    assert not assigned.loc[purged].any()


def test_multiple_roads_and_feature_indexes_remain_aligned():
    data, features, timestamps = build_two_road_timeline()
    
    X_train, X_val, X_test, train_mask, validation_mask, test_mask = (
        split_data(data, features)
    )
    
    assert data.loc[train_mask, "road_id"].nunique() == 2
    assert data.loc[validation_mask, "road_id"].nunique() == 2
    assert data.loc[test_mask, "road_id"].nunique() == 2
    
    pd.testing.assert_frame_equal(
        X_train,
        features.loc[train_mask],
    )
    
    pd.testing.assert_frame_equal(
        X_val,
        features.loc[validation_mask],
    )
    
    pd.testing.assert_frame_equal(
        X_test,
        features.loc[test_mask],
    )
    
    assert X_train.index.equals(data.index[train_mask])
    assert X_val.index.equals(data.index[validation_mask])
    assert X_test.index.equals(data.index[test_mask])
