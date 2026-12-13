import sys
import numpy as np
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from classification_experiments import (
    CONGESTION_CLASSES,
    CONGESTION_POLICIES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    adjust_congestion_scores,
    build_fold_plan,
    build_raw_feature_matrix,
    make_preprocessor,
)

def _synthetic_rows():
    timeline = pd.date_range("2025-01-01", periods=36, freq="30min")
    
    rows = []
    
    for road in ["R1", "R2"]:
        for index in range(len(timeline) - 1):
            rows.append({
                "road_id": road,
                "timestamp": timeline[index],
                "next_timestamp": timeline[index + 1],
                "target_accident": int(index % 7 == 0),
            })
    
    return pd.DataFrame(rows)

def test_expanding_folds_are_purged_and_stop_at_locked_boundary():
    data = _synthetic_rows()
    
    saved_train_boundary = pd.Timestamp("2025-01-01 12:00")
    locked_boundary = pd.Timestamp("2025-01-01 17:00")
    
    folds = build_fold_plan(data, saved_train_boundary, locked_boundary)
    
    assert [fold["name"] for fold in folds] == ["fold_1", "fold_2", "fold_3"]
    
    for fold in folds:
        train = data.loc[fold["train_mask"]]
        validation = data.loc[fold["validation_mask"]]
        assert train["next_timestamp"].le(fold["train_end"]).all()
        assert validation["timestamp"].gt(fold["train_end"]).all()
        assert validation["next_timestamp"].gt(fold["train_end"]).all()
        assert validation["next_timestamp"].le(fold["validation_end"]).all()
        assert fold["validation_end"] <= locked_boundary
    
    assert folds[-1]["validation_end"] == locked_boundary

def test_experiment_feature_matrix_excludes_event_proximity():
    data = pd.DataFrame({
        **{column: [1.0] for column in NUMERIC_FEATURES},
        **{column: ["known"] for column in CATEGORICAL_FEATURES},
        "event_proximity": [1],
    })
    
    features, numeric, categorical = build_raw_feature_matrix(data)
    
    assert "event_proximity" not in features.columns
    assert "event_proximity" not in numeric + categorical
    assert "traffic_volume" in numeric
    assert set(["road_id", "weather_condition", "temperature_band"]).issubset(categorical)

def test_preprocessor_learns_imputation_and_categories_from_training_rows_only():
    train = pd.DataFrame({
        "traffic_volume": [10.0, np.nan, 30.0],
        "road_id": ["R1", "R1", "R1"],
    })
    
    validation = pd.DataFrame({
        "traffic_volume": [1000.0],
        "road_id": ["R2"],
    })
    
    transformer = make_preprocessor(["traffic_volume"], ["road_id"])
    transformer.fit(train)
    
    numeric_imputer = transformer.named_transformers_["numeric"].named_steps["imputer"]
    encoder = transformer.named_transformers_["categorical"].named_steps["onehot"]
    
    assert numeric_imputer.statistics_[0] == 20.0
    assert "R2" not in list(encoder.categories_[0])
    assert transformer.transform(validation).shape[0] == 1

def test_fixed_congestion_policies_preserve_all_four_classes():
    classes = np.array(CONGESTION_CLASSES)
    scores = np.array([[0.1, 0.2, 0.4, 0.3]])
    
    adjusted_predictions = [
        adjust_congestion_scores(scores, classes, policy)
        for policy in CONGESTION_POLICIES.values()
    ]
    
    assert CONGESTION_POLICIES["heavy_1.05_severe_1.10"] == {
        "Heavy": 1.05, "Severe": 1.10
    }
    
    assert CONGESTION_POLICIES["heavy_1.10_severe_1.20"] == {
        "Heavy": 1.10, "Severe": 1.20
    }
    
    assert all(set(predictions).issubset(set(CONGESTION_CLASSES)) for predictions in adjusted_predictions)
