import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from project_config import get_model_dir, get_run_dir, get_run_id

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve
)

from xgboost import XGBRegressor, XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent

RUN_ID = get_run_id("pipeline")
RUN_DIR = get_run_dir(RUN_ID)
DATA_PATH = RUN_DIR / "processed" / "flowcast_processed_data.csv"
MODEL_DIR = get_model_dir(RUN_ID, "output")

def preprocessing_pipeline(model, scale=False):
    steps = [
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        ))
    ]
    
    if scale:
        steps.append(("scaler", StandardScaler()))
    
    steps.append(("model", model))
    
    return Pipeline(steps)

def load_data():
    print("Loading processed dataset...")
    
    data = pd.read_csv(DATA_PATH)
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    
    data = data.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)
    
    print("Dataset loaded:", data.shape)
    
    return data

def prepare_data(data):
    print("\n========== PREPARING MODEL DATA ==========")
    
    data = data.copy()
    grouped = data.groupby("road_id", sort=False)
    
    data["next_timestamp"] = grouped["timestamp"].shift(-1)
    data["target_volume"] = grouped["traffic_volume"].shift(-1)
    data["target_congestion"] = grouped["congestion_level"].shift(-1)
    
    next_accident_count = grouped["accident_count"].shift(-1)
    
    data["target_accident"] = np.where(
        next_accident_count.notna(),
        (next_accident_count > 0).astype(float),
        np.nan
    )
    
    for horizon in range(1, 5):
        target_timestamp = grouped["timestamp"].shift(-horizon)
        
        expected_timestamp = (
            data["timestamp"]
            + pd.Timedelta(minutes=30 * horizon)
        )
        
        valid_horizon = target_timestamp.eq(expected_timestamp)
        
        data[f"target_timestamp_h{horizon}"] = (
            target_timestamp.where(valid_horizon)
        )
        
        data[f"target_volume_h{horizon}"] = (
            grouped["traffic_volume"]
            .shift(-horizon)
            .where(valid_horizon)
        )
        
        data[f"target_avg_speed_h{horizon}"] = (
            grouped["avg_speed"]
            .shift(-horizon)
            .where(valid_horizon)
        )
        
        data[f"target_travel_time_h{horizon}"] = (
            grouped["travel_time"]
            .shift(-horizon)
            .where(valid_horizon)
        )
    
    data["target_volume_h1"] = data["target_volume"]
    
    valid_next_window = (
        data["next_timestamp"]
        == data["timestamp"] + pd.Timedelta(minutes=30)
    )
    
    rows_without_next_window = int(
        (~valid_next_window.fillna(False)).sum()
    )
    
    data = data[valid_next_window].copy()
    
    numeric_features = [
        "latitude", "longitude", "traffic_volume",
        "vehicle_count", "avg_speed", "occupancy",
        "travel_time", "accident_count", "signal_timing",
        "road_capacity", "hour", "day_of_week",
        "is_weekend", "hour_sin", "hour_cos",
        "day_sin", "day_cos", "is_peak_period",
        "volume_capacity_ratio", "capacity_headroom",
        "volume_lag_1", "volume_lag_2", "volume_lag_48",
        "volume_rolling_mean_4", "volume_rolling_std_4",
        "volume_rolling_mean_8", "volume_rolling_std_8",
        "speed_lag_1", "speed_lag_2", "speed_lag_48",
        "speed_rolling_mean_4", "speed_rolling_std_4",
        "speed_rolling_mean_8", "speed_rolling_std_8",
        "temperature", "rainfall", "visibility",
        "public_holiday", "event_flag", "roadwork_flag",
        "rain_flag", "low_visibility_flag",
        "holiday_peak_interaction", "event_proximity"
    ]
    
    categorical_features = [
        "road_id",
        "weather_condition",
        "temperature_band"
    ]
    
    numeric_features = [
        column for column in numeric_features
        if column in data.columns
    ]
    
    categorical_features = [
        column for column in categorical_features
        if column in data.columns
    ]
    
    features = data[
        numeric_features + categorical_features
    ].copy()
    
    features = pd.get_dummies(
        features,
        columns=categorical_features,
        dtype=int
    )
    
    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )
    
    valid_labels = (
        data["target_volume"].notna()
        & data["target_congestion"].notna()
        & data["target_accident"].notna()
    )
    
    excluded = int((~valid_labels).sum())
    
    print(
        "Rows excluded because next-window targets are unavailable:",
        excluded
    )
    
    print(
        "Rows with missing model features:",
        int(features.isna().any(axis=1).sum())
    )
    
    data = data.loc[valid_labels].copy()
    features = features.loc[valid_labels].copy()
    
    data.attrs["rows_without_next_window"] = rows_without_next_window
    data.attrs["rows_missing_targets"] = excluded
    
    print("Records available:", len(data))
    print("Total features:", len(features.columns))
    
    return data, features

def split_data(data, features):
    print("\n========== TIME-BASED DATA SPLIT ==========")
    
    timestamps = sorted(data["timestamp"].unique())
    
    train_end = int(len(timestamps) * 0.70)
    validation_end = int(len(timestamps) * 0.85)
    
    train_time = timestamps[train_end - 1]
    validation_time = timestamps[validation_end - 1]
    
    origin_time = data["timestamp"]
    target_time = data["next_timestamp"]
    
    train_mask = (
        (origin_time <= train_time)
        & (target_time <= train_time)
    )
    
    validation_mask = (
        (origin_time > train_time)
        & (origin_time <= validation_time)
        & (target_time > train_time)
        & (target_time <= validation_time)
    )
    
    test_mask = (
        (origin_time > validation_time)
        & (target_time > validation_time)
    )
    
    X_train = features.loc[train_mask]
    X_val = features.loc[validation_mask]
    X_test = features.loc[test_mask]
    
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))
    
    return (
        X_train,
        X_val,
        X_test,
        train_mask,
        validation_mask,
        test_mask
    )

def split_horizon_data(data, features, target_column, target_timestamp_column):
    if not data.index.equals(features.index):
        raise ValueError(
            "Feature and target rows must have matching indexes."
        )
    
    if target_column not in data or target_timestamp_column not in data:
        raise ValueError(
            "Forecast target and timestamp columns are required."
        )
    
    timestamps = sorted(
        pd.to_datetime(data["timestamp"]).unique()
    )
    
    train_time = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_time = timestamps[int(len(timestamps) * 0.85) - 1]
    
    origin_time = pd.to_datetime(data["timestamp"])
    target_time = pd.to_datetime(data[target_timestamp_column])
    
    valid_target = (
        data[target_column].notna()
        & target_time.notna()
    )
    
    train_mask = (
        valid_target
        & (origin_time <= train_time)
        & (target_time <= train_time)
    )
    
    validation_mask = (
        valid_target
        & (origin_time > train_time)
        & (origin_time <= validation_time)
        & (target_time > train_time)
        & (target_time <= validation_time)
    )
    
    test_mask = (
        valid_target
        & (origin_time > validation_time)
        & (target_time > validation_time)
    )
    
    X_train = features.loc[train_mask]
    X_val = features.loc[validation_mask]
    X_test = features.loc[test_mask]
    
    return (
        X_train,
        X_val,
        X_test,
        train_mask,
        validation_mask,
        test_mask
    )

def get_sequence_eligible_keys(data, sequence_length=12):
    eligible = []
    
    sorted_data = data.sort_values(
        ["road_id", "timestamp"]
    )
    
    for road_id, group in sorted_data.groupby(
        "road_id",
        sort=False
    ):
        timestamps = group["timestamp"].reset_index(drop=True)
        
        valid_steps = timestamps.diff().eq(
            pd.Timedelta(minutes=30)
        )
        
        continuous = valid_steps.rolling(
            sequence_length - 1,
            min_periods=sequence_length - 1
        ).sum().eq(sequence_length - 1)
        
        for end in np.flatnonzero(continuous.to_numpy()):
            row = group.iloc[end]
        
            if pd.notna(row.get("target_volume")):
                eligible.append(
                    (road_id, row["timestamp"])
                )
    
    return pd.DataFrame(
        eligible,
        columns=["road_id", "timestamp"]
    )

def train_volume_models(X_train, X_val, X_test, y_train, y_val, y_test):
    print("\n========== VOLUME PREDICTION ==========")
    
    models = {
        "Linear Regression": preprocessing_pipeline(
            LinearRegression(),
            scale=True
        ),
        
        "Decision Tree": preprocessing_pipeline(
            DecisionTreeRegressor(
                max_depth=15,
                min_samples_leaf=10,
                random_state=42
            )
        ),
        
        "Random Forest": preprocessing_pipeline(
            RandomForestRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=42
            )
        ),
        
        "XGBoost": preprocessing_pipeline(
            XGBRegressor(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=42
            )
        )
    }
    
    results = []
    best_name = None
    best_rmse = float("inf")
    
    for name, model in models.items():
        print("\nTraining:", name)
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)
        
        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )
        
        mae = mean_absolute_error(y_val, predictions)
        
        mape = (
            mean_absolute_percentage_error(y_val, predictions)
            * 100
        )
        
        r2 = r2_score(y_val, predictions)
        
        print("Validation RMSE:", round(rmse, 2))
        print("Validation MAE:", round(mae, 2))
        print("Validation MAPE:", round(mape, 2))
        print("Validation R2:", round(r2, 4))
        
        results.append({
            "Task": "Volume",
            "Model": name,
            "Validation_RMSE": rmse,
            "Validation_MAE": mae,
            "Validation_MAPE": mape,
            "Validation_R2": r2
        })
        
        model_path = MODEL_DIR / (
            f"volume_{name.lower().replace(' ', '_')}.pkl"
        )
        
        joblib.dump(
            model,
            model_path,
            compress=3
        )
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
    
    print("\nBest volume model:", best_name)
    
    best_model = models[best_name]
    predictions = best_model.predict(X_test)
    
    print("\nFinal volume test results")
    
    print(
        "RMSE:",
        round(np.sqrt(mean_squared_error(y_test, predictions)), 2)
    )
    
    print(
        "MAE:",
        round(mean_absolute_error(y_test, predictions), 2)
    )
    
    print(
        "MAPE:",
        round(
            mean_absolute_percentage_error(y_test, predictions) * 100,
            2
        )
    )
    
    print("R2:", round(r2_score(y_test, predictions), 4))
    
    joblib.dump(
        best_model,
        MODEL_DIR / "volume_best_model.pkl",
        compress=3
    )
    
    return results

def train_horizon_regression_models(
    task_name,
    task_slug,
    horizon,
    unit,
    X_train,
    X_val,
    y_train,
    y_val
):
    models = {
        "Linear Regression": preprocessing_pipeline(
            LinearRegression(),
            scale=True
        ),
        
        "Decision Tree": preprocessing_pipeline(
            DecisionTreeRegressor(
                max_depth=15,
                min_samples_leaf=10,
                random_state=42
            )
        ),
        
        "Random Forest": preprocessing_pipeline(
            RandomForestRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=42
            )
        ),
        
        "XGBoost": preprocessing_pipeline(
            XGBRegressor(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=42
            )
        )
    }
    
    results = []
    best_name = None
    best_rmse = float("inf")
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_val)
        
        rmse = float(
            np.sqrt(mean_squared_error(y_val, predictions))
        )
        
        results.append({
            "Task": task_name,
            "Model": name,
            "Horizon": horizon,
            "Horizon_Minutes": horizon * 30,
            "Unit": unit,
            "Validation_RMSE": rmse,
            "Validation_MAE": float(
                mean_absolute_error(y_val, predictions)
            ),
            "Validation_MAPE": float(
                mean_absolute_percentage_error(
                    y_val,
                    predictions
                ) * 100
            ),
            "Validation_R2": float(
                r2_score(y_val, predictions)
            ),
            "Selected_For_Test": False
        })
        
        if rmse < best_rmse:
            best_name = name
            best_rmse = rmse
    
    if best_name is None:
        raise ValueError(
            f"No {task_name} model could be selected."
        )
    
    for result in results:
        if result["Model"] == best_name:
            result["Selected_For_Test"] = True
    
    model_path = (
        MODEL_DIR / f"{task_slug}_h{horizon}_best_model.pkl"
    )
    
    joblib.dump(
        models[best_name],
        model_path,
        compress=3
    )
    
    print(
        f"Selected {task_name} horizon {horizon} model:",
        best_name,
        "validation RMSE:",
        round(best_rmse, 2)
    )
    
    return results

def get_model_scores(model, X):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        
        if probabilities.shape[1] == 2:
            return probabilities[:, 1]
        
        return probabilities
    
    return model.decision_function(X)

def find_best_threshold(actual, scores):
    precision, recall, thresholds = precision_recall_curve(
        actual,
        scores
    )
    
    if len(thresholds) == 0:
        return 0.5
    
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )
    
    best_index = np.argmax(f1_values)
    
    return float(thresholds[best_index])

def train_classification_models(
    task_name,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test
):
    print(f"\n========== {task_name.upper()} CLASSIFICATION ==========")
    
    if y_train.nunique() < 2 or y_val.nunique() < 2:
        print("Classification skipped: only one class found.")
        return []
    
    models = {
        "Decision Tree": preprocessing_pipeline(
            DecisionTreeClassifier(
                max_depth=15,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=42
            )
        ),
        
        "Random Forest": preprocessing_pipeline(
            RandomForestClassifier(
                n_estimators=150,
                max_depth=18,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42
            )
        ),
        
        "SVM": preprocessing_pipeline(
            LinearSVC(
                class_weight="balanced",
                max_iter=3000,
                random_state=42
            ),
            scale=True
        )
    }
    
    if task_name == "Accident":
        positive_count = int((y_train == 1).sum())
        negative_count = int((y_train == 0).sum())
        
        scale_weight = negative_count / max(positive_count, 1)
        
        print("Accident cases in training:", positive_count)
        print("Normal cases in training:", negative_count)
        print("XGBoost scale_pos_weight:", round(scale_weight, 2))
        
        models["XGBoost"] = preprocessing_pipeline(
            XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_weight,
                eval_metric="auc",
                n_jobs=-1,
                random_state=42
            )
        )
    
    results = []
    best_name = None
    best_score = -1
    best_threshold = 0.5
    
    for name, model in models.items():
        print("\nTraining:", name)
        
        model.fit(X_train, y_train)
        
        scores = get_model_scores(model, X_val)
        
        if task_name == "Accident":
            threshold = find_best_threshold(y_val, scores)
            predictions = (scores >= threshold).astype(int)
            
            try:
                auc = roc_auc_score(y_val, scores)
            except ValueError:
                auc = np.nan
            
            selection_score = auc
        
        else:
            predictions = model.predict(X_val)
            threshold = np.nan
            
            try:
                auc = roc_auc_score(
                    y_val,
                    scores,
                    multi_class="ovr",
                    average="macro"
                )
            except ValueError:
                auc = np.nan
            
            selection_score = f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )
        
        average_type = (
            "binary" if task_name == "Accident" else "macro"
        )
        
        accuracy = accuracy_score(y_val, predictions)
        
        precision = precision_score(
            y_val,
            predictions,
            average=average_type,
            zero_division=0
        )
        
        recall = recall_score(
            y_val,
            predictions,
            average=average_type,
            zero_division=0
        )
        
        f1 = f1_score(
            y_val,
            predictions,
            average=average_type,
            zero_division=0
        )
        
        print("Validation Accuracy:", round(accuracy, 4))
        print("Validation Precision:", round(precision, 4))
        print("Validation Recall:", round(recall, 4))
        print("Validation F1:", round(f1, 4))
        
        print(
            "Validation ROC-AUC:",
            round(auc, 4) if not np.isnan(auc) else "Not available"
        )
        
        if task_name == "Accident":
            print("Selected threshold:", round(threshold, 6))
        
        results.append({
            "Task": task_name,
            "Model": name,
            "Validation_Accuracy": accuracy,
            "Validation_Precision": precision,
            "Validation_Recall": recall,
            "Validation_F1": f1,
            "Validation_ROC_AUC": auc,
            "Validation_Threshold": threshold
        })
        
        model_path = MODEL_DIR / (
            f"{task_name.lower()}_{name.lower().replace(' ', '_')}.pkl"
        )
        
        joblib.dump(
            model,
            model_path,
            compress=3
        )
        
        if selection_score > best_score:
            best_score = selection_score
            best_name = name
            best_threshold = threshold
    
    if best_name is None:
        return results
    
    print("\nBest model:", best_name)
    
    best_model = models[best_name]
    
    test_scores = get_model_scores(best_model, X_test)
    
    if task_name == "Accident":
        test_predictions = (
            test_scores >= best_threshold
        ).astype(int)
        
        joblib.dump(
            best_threshold,
            MODEL_DIR / "accident_best_threshold.pkl"
        )
        
        print("Selected threshold:", round(best_threshold, 6))
    
    else:
        test_predictions = best_model.predict(X_test)
    
    average_type = (
        "binary" if task_name == "Accident" else "macro"
    )
    
    test_accuracy = accuracy_score(y_test, test_predictions)
    
    test_precision = precision_score(
        y_test,
        test_predictions,
        average=average_type,
        zero_division=0
    )
    
    test_recall = recall_score(
        y_test,
        test_predictions,
        average=average_type,
        zero_division=0
    )
    
    test_f1 = f1_score(
        y_test,
        test_predictions,
        average=average_type,
        zero_division=0
    )
    
    try:
        test_auc = roc_auc_score(y_test, test_scores)
    except ValueError:
        test_auc = np.nan
    
    print("\nFinal test results")
    print("Accuracy:", round(test_accuracy, 4))
    print("Precision:", round(test_precision, 4))
    print("Recall:", round(test_recall, 4))
    print("F1:", round(test_f1, 4))
    
    print(
        "ROC-AUC:",
        round(test_auc, 4) if not np.isnan(test_auc) else "Not available"
    )
    
    joblib.dump(
        best_model,
        MODEL_DIR / f"{task_name.lower()}_best_model.pkl",
        compress=3
    )
    
    return results

def main():
    data = load_data()
    source_rows = len(data)
    
    data, features = prepare_data(data)
    
    rows_without_next_window = int(
        data.attrs.get("rows_without_next_window", 0)
    )
    
    rows_missing_targets = int(
        data.attrs.get("rows_missing_targets", 0)
    )
    
    rows_with_missing_features = int(
        features.isna().any(axis=1).sum()
    )
    
    (
        X_train,
        X_val,
        X_test,
        train_mask,
        validation_mask,
        test_mask
    ) = split_data(data, features)
    
    timestamps = sorted(data["timestamp"].unique())
    
    train_time = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_time = timestamps[int(len(timestamps) * 0.85) - 1]
    
    sequence_keys = get_sequence_eligible_keys(data)
    
    test_keys = sequence_keys[
        sequence_keys["timestamp"] > validation_time
    ].drop_duplicates()
    
    test_keys = test_keys.copy()
    
    test_keys["target_timestamp"] = (
        test_keys["timestamp"]
        + pd.Timedelta(minutes=30)
    )
    
    data_keys = pd.MultiIndex.from_frame(
        data[["road_id", "timestamp"]]
    )
    
    eligible_keys = pd.MultiIndex.from_frame(
        test_keys[["road_id", "timestamp"]]
    )
    
    volume_test_mask = (
        data_keys.isin(eligible_keys)
        & test_mask.to_numpy()
    )
    
    volume_test_index = data.index[volume_test_mask]
    
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    protected_outputs = [
        MODEL_DIR / "model_features.pkl",
        MODEL_DIR / "volume_best_model.pkl",
        RUN_DIR / "model_scoreboard.csv",
        RUN_DIR / "volume_test_keys.csv"
    ]
    
    if (
        any(MODEL_DIR.iterdir())
        or any(path.exists() for path in protected_outputs)
    ):
        raise FileExistsError(
            f"Priority 1 outputs already exist for {RUN_ID}; "
            "choose a new RUN_ID before rerunning."
        )
    
    test_keys.to_csv(
        RUN_DIR / "volume_test_keys.csv",
        index=False
    )
    
    eligibility_summary = pd.DataFrame([{
        "candidate_rows_before_target_filter": source_rows,
        "eligible_target_rows": len(data),
        "rows_excluded_for_missing_next_window": rows_without_next_window,
        "rows_excluded_for_missing_next_window_targets": rows_missing_targets,
        "rows_retained_with_missing_features_for_train_only_imputation": rows_with_missing_features,
        "rows_excluded_from_sequence_evaluation_for_insufficient_history_or_gaps": len(data) - len(sequence_keys),
        "common_test_rows": len(test_keys),
        "common_test_timestamps": int(test_keys["timestamp"].nunique()),
        "train_end": train_time,
        "validation_end": validation_time,
        "test_end": timestamps[-1]
    }])
    
    eligibility_summary.to_csv(
        RUN_DIR / "eligibility_summary.csv",
        index=False
    )
    
    joblib.dump(
        list(features.columns),
        MODEL_DIR / "model_features.pkl",
        compress=3
    )
    
    all_results = []
    
    volume_results = train_volume_models(
        X_train,
        X_val,
        X_test.loc[volume_test_index],
        data.loc[train_mask, "target_volume"],
        data.loc[validation_mask, "target_volume"],
        data.loc[volume_test_index, "target_volume"]
    )
    
    all_results.extend(volume_results)
    
    forecast_jobs = [
        (
            "Traffic Volume",
            "volume",
            "target_volume_h",
            "vehicles",
            [2, 3, 4]
        ),
        (
            "Average Speed",
            "avg_speed",
            "target_avg_speed_h",
            "km/h",
            [1, 2, 3, 4]
        ),
        (
            "Travel Time",
            "travel_time",
            "target_travel_time_h",
            "minutes",
            [1, 2, 3, 4]
        )
    ]
    
    for task_name, task_slug, target_prefix, unit, horizons in forecast_jobs:
        for horizon in horizons:
            target_column = f"{target_prefix}{horizon}"
            target_timestamp_column = f"target_timestamp_h{horizon}"
            
            (
                horizon_X_train,
                horizon_X_val,
                _,
                horizon_train_mask,
                horizon_validation_mask,
                _
            ) = split_horizon_data(
                data,
                features,
                target_column,
                target_timestamp_column
            )
            
            forecast_results = train_horizon_regression_models(
                task_name,
                task_slug,
                horizon,
                unit,
                horizon_X_train,
                horizon_X_val,
                data.loc[horizon_train_mask, target_column],
                data.loc[horizon_validation_mask, target_column]
            )
            
            all_results.extend(forecast_results)
    
    congestion_results = train_classification_models(
        "Congestion",
        X_train,
        X_val,
        X_test,
        data.loc[train_mask, "target_congestion"],
        data.loc[validation_mask, "target_congestion"],
        data.loc[test_mask, "target_congestion"]
    )
    
    all_results.extend(congestion_results)
    
    accident_results = train_classification_models(
        "Accident",
        X_train,
        X_val,
        X_test,
        data.loc[train_mask, "target_accident"].astype(int),
        data.loc[validation_mask, "target_accident"].astype(int),
        data.loc[test_mask, "target_accident"].astype(int)
    )
    
    all_results.extend(accident_results)
    
    results_df = pd.DataFrame(all_results)
    
    results_path = RUN_DIR / "model_scoreboard.csv"
    
    results_df.to_csv(
        results_path,
        index=False
    )
    
    print("\n========== MODEL TRAINING COMPLETED ==========")
    print("Model files saved in:", MODEL_DIR)
    print("Model scoreboard saved:", results_path)

if __name__ == "__main__":
    main()
