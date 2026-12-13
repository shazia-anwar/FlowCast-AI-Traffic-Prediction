import sys
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from classification_workflow import split_classification_samples

def test_boundary_samples_are_purged_and_targets_stay_in_their_split():
    full_timeline = pd.date_range("2025-01-01", periods=20, freq="30min")
    
    rows = []
    
    for road_id in ["R1", "R2"]:
        for index in range(len(full_timeline) - 1):
            rows.append({
                "road_id": road_id,
                "timestamp": full_timeline[index],
                "next_timestamp": full_timeline[index + 1],
            })
    
    data = pd.DataFrame(rows)
    
    features = pd.DataFrame({"feature": range(len(data))}, index=data.index)
    
    partitions, masks, summary = split_classification_samples(data, features)
    
    train_end = summary["train_boundary"]
    validation_end = summary["validation_boundary"]
    
    assert summary["row_counts"] == {"train": 24, "validation": 4, "test": 6}
    assert summary["purged_boundary_rows"] == 4
    assert data.loc[masks["train"], "next_timestamp"].le(train_end).all()
    assert data.loc[masks["validation"], "timestamp"].gt(train_end).all()
    assert data.loc[masks["validation"], "next_timestamp"].gt(train_end).all()
    assert data.loc[masks["validation"], "next_timestamp"].le(validation_end).all()
    assert data.loc[masks["test"], "timestamp"].gt(validation_end).all()
    assert data.loc[masks["test"], "next_timestamp"].gt(validation_end).all()
    assert sum(len(partitions[name][1]) for name in partitions) == 34

def test_invalid_split_fractions_are_rejected():
    data = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=4, freq="30min"),
        "next_timestamp": pd.date_range("2025-01-01 00:30", periods=4, freq="30min"),
    })
    
    features = pd.DataFrame({"feature": range(4)})
    
    try:
        split_classification_samples(data, features, train_fraction=0.8, validation_fraction=0.3)
    
    except ValueError as error:
        assert "fractions" in str(error)
    
    else:
        raise AssertionError("Invalid split fractions should raise ValueError.")
