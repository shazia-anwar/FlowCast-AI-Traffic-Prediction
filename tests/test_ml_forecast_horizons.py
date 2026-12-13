import sys
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_models import prepare_data, split_horizon_data

def make_model_data(periods=40, gap_after=None):
    rows = []
    
    for road_id in ["R1", "R2"]:
        index = 0
        
        for timestamp in pd.date_range(
            "2025-01-01",
            periods=periods,
            freq="30min",
        ):
            if gap_after is not None and index == gap_after:
                index += 1
                continue
            
            row = {
                "road_id": road_id,
                "timestamp": timestamp,
                "traffic_volume": 100 + index,
                "congestion_level": "Free-flow",
                "accident_count": 0,
                "avg_speed": 40 + index,
                "travel_time": 3.0 + index / 10,
            }
            
            rows.append(row)
            index += 1
    
    return pd.DataFrame(rows)


def test_targets_keep_existing_one_step_labels_and_create_four_horizons():
    source = make_model_data(periods=12)
    
    data, features = prepare_data(source)
    
    first = data.index[0]
    
    assert data.loc[first, "target_volume"] == source.loc[1, "traffic_volume"]
    assert data.loc[first, "target_volume_h1"] == data.loc[first, "target_volume"]
    assert data.loc[first, "target_congestion"] == source.loc[1, "congestion_level"]
    assert data.loc[first, "target_accident"] == 0
    
    for horizon in range(1, 5):
        expected_time = data.loc[first, "timestamp"] + pd.Timedelta(
            minutes=30 * horizon
        )
        
        assert data.loc[first, f"target_timestamp_h{horizon}"] == expected_time
        assert data.loc[first, f"target_volume_h{horizon}"] == 100 + horizon
        assert data.loc[first, f"target_avg_speed_h{horizon}"] == 40 + horizon
        assert data.loc[first, f"target_travel_time_h{horizon}"] == 3.0 + horizon / 10
    
    for column in features.columns:
        assert not column.startswith("target_")
    
    assert data.index.equals(features.index)


def test_nonconsecutive_observations_do_not_receive_false_horizon_labels():
    source = make_model_data(periods=12, gap_after=2)
    
    data, features = prepare_data(source)
    
    first_row = data.index[data["road_id"] == "R1"][0]
    
    assert pd.isna(data.loc[first_row, "target_timestamp_h2"])
    assert pd.isna(data.loc[first_row, "target_avg_speed_h2"])
    assert pd.isna(data.loc[first_row, "target_travel_time_h2"])


def test_horizon_split_purges_crossings_and_keeps_exact_boundary_targets():
    data, features = prepare_data(make_model_data(periods=40))
    
    horizon = 4
    target_column = f"target_volume_h{horizon}"
    timestamp_column = f"target_timestamp_h{horizon}"
    
    X_train, X_val, X_test, train_mask, validation_mask, test_mask = (
        split_horizon_data(
            data,
            features,
            target_column,
            timestamp_column,
        )
    )
    
    timeline = sorted(data["timestamp"].unique())
    
    train_boundary = timeline[int(len(timeline) * 0.70) - 1]
    validation_boundary = timeline[int(len(timeline) * 0.85) - 1]
    
    target_offset = pd.Timedelta(minutes=30 * horizon)
    
    train_boundary_row = data.index[
        (data["road_id"] == "R1")
        & (data["timestamp"] == train_boundary - target_offset)
    ][0]
    
    validation_boundary_row = data.index[
        (data["road_id"] == "R1")
        & (data["timestamp"] == validation_boundary - target_offset)
    ][0]
    
    train_crossing_row = data.index[
        (data["road_id"] == "R1")
        & (data["timestamp"] == train_boundary - pd.Timedelta(minutes=30))
    ][0]
    
    validation_crossing_row = data.index[
        (data["road_id"] == "R1")
        & (data["timestamp"] == validation_boundary - pd.Timedelta(minutes=30))
    ][0]
    
    test_inside_row = data.index[
        (data["road_id"] == "R1")
        & (data["timestamp"] == validation_boundary + pd.Timedelta(minutes=30))
    ][0]
    
    assert data.loc[train_boundary_row, timestamp_column] == train_boundary
    assert train_mask.loc[train_boundary_row]
    
    assert data.loc[validation_boundary_row, timestamp_column] == validation_boundary
    assert validation_mask.loc[validation_boundary_row]
    
    all_masks = train_mask | validation_mask | test_mask
    
    assert not all_masks.loc[train_crossing_row]
    assert not all_masks.loc[validation_crossing_row]
    assert test_mask.loc[test_inside_row]
    
    assert not (train_mask & validation_mask).any()
    assert not (train_mask & test_mask).any()
    assert not (validation_mask & test_mask).any()
    
    assert data.loc[train_mask, timestamp_column].le(train_boundary).all()
    
    validation_targets = data.loc[validation_mask, timestamp_column]
    
    assert validation_targets.gt(train_boundary).all()
    assert validation_targets.le(validation_boundary).all()
    
    assert data.loc[test_mask, timestamp_column].gt(validation_boundary).all()
    
    assert X_train.index.equals(data.index[train_mask])
    assert X_val.index.equals(data.index[validation_mask])
    assert X_test.index.equals(data.index[test_mask])


def test_horizon_split_rejects_misaligned_feature_indexes():
    data, features = prepare_data(make_model_data(periods=12))
    
    features.index = features.index + 1
    
    try:
        split_horizon_data(
            data,
            features,
            "target_avg_speed_h2",
            "target_timestamp_h2",
        )
    
    except ValueError as error:
        assert "indexes" in str(error)
    
    else:
        raise AssertionError("Misaligned feature indexes should be rejected.")
