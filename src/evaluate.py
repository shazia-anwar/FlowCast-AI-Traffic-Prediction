import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from project_config import get_model_root, require_paths_absent

from ml_models import ( MODEL_DIR, RUN_DIR, load_data, prepare_data, split_data, split_horizon_data,)

ORIGINAL_MODEL_DIR = get_model_root("existing")

def protect_evaluation_outputs():
    figure_dir = RUN_DIR / "figures"
    
    outputs = [
        RUN_DIR / "classification_test_keys.csv",
        RUN_DIR / "classical_volume_test_predictions.csv",
        RUN_DIR / "evaluation_results.csv",
        RUN_DIR / "baseline_artifact_replay.csv",
        RUN_DIR / "evaluation_eligibility.csv",
        RUN_DIR / "forecast_evaluation_results.csv",
        RUN_DIR / "multi_horizon_regression_predictions.csv",
        figure_dir / "congestion_confusion_matrix.png",
        figure_dir / "accident_risk_confusion_matrix.png",
    ]
    
    require_paths_absent(outputs)

def replay_original_artifacts(data, features, test_mask, volume_test_data):
    original_features = joblib.load(
        ORIGINAL_MODEL_DIR / "model_features.pkl"
    )
    
    X = features.reindex(columns=original_features, fill_value=0)
    
    if X.loc[test_mask].isna().any().any():
        raise ValueError(
            "Original artifacts cannot be replayed: "
            "eligible test features contain missing values."
        )
    
    rows = []
    
    volume_model = joblib.load(
        ORIGINAL_MODEL_DIR / "volume_best_model.pkl"
    )
    
    X_volume = X.loc[volume_test_data.index]
    y_volume = volume_test_data["target_volume"]
    volume_predictions = volume_model.predict(X_volume)
    
    rows.append({
        "Task": "Traffic Volume",
        "Model": "Preserved original artifact",
        "RMSE": float(np.sqrt(mean_squared_error(
            y_volume, volume_predictions
        ))),
        "MAE": float(mean_absolute_error(
            y_volume, volume_predictions
        )),
        "MAPE": float(mean_absolute_percentage_error(
            y_volume, volume_predictions
        ) * 100),
        "R2": float(r2_score(y_volume, volume_predictions)),
        "Test_Rows": len(y_volume),
        "Test_Timestamps": volume_test_data["timestamp"].nunique(),
    })
    
    models = [
        ("Congestion", "target_congestion", "congestion_best_model.pkl"),
        ("Accident Risk", "target_accident", "accident_best_model.pkl"),
    ]
    
    for task, target, filename in models:
        model = joblib.load(ORIGINAL_MODEL_DIR / filename)
        
        actual = data.loc[test_mask, target]
        task_X = X.loc[test_mask]
        
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(task_X)
            
            if scores.shape[1] == 2:
                scores = scores[:, 1]
        else:
            scores = model.decision_function(task_X)
        
        if task == "Accident Risk":
            threshold = float(joblib.load(
                ORIGINAL_MODEL_DIR / "accident_best_threshold.pkl"
            ))
            predicted = (scores >= threshold).astype(int)
            average = "binary"
            auc = roc_auc_score(actual.astype(int), scores)
        else:
            predicted = model.predict(task_X)
            average = "macro"
            
            auc = roc_auc_score(
                actual.astype(str),
                scores,
                multi_class="ovr",
                average="macro",
                labels=model.classes_,
            )
            
            threshold = np.nan
        
        rows.append({
            "Task": task,
            "Model": "Preserved original artifact",
            "Accuracy": float(accuracy_score(actual, predicted)),
            "Precision": float(precision_score(
                actual, predicted, average=average, zero_division=0
            )),
            "Recall": float(recall_score(
                actual, predicted, average=average, zero_division=0
            )),
            "F1 Score": float(f1_score(
                actual, predicted, average=average, zero_division=0
            )),
            "ROC-AUC": float(auc),
            "Threshold": threshold,
            "Test_Rows": len(actual),
            "Test_Timestamps": data.loc[
                test_mask, "timestamp"
            ].nunique(),
        })
    
    return pd.DataFrame(rows)

def evaluate_forecast_horizons(data, features, volume_test_data, volume_predictions):
    result_rows = []
    prediction_frames = []
    
    actual = volume_test_data["target_volume"].to_numpy()
    predictions = np.asarray(volume_predictions)
    
    result_rows.append({
        "Task": "Traffic Volume",
        "Horizon": 1,
        "Horizon_Minutes": 30,
        "Unit": "vehicles",
        "RMSE": float(np.sqrt(mean_squared_error(actual, predictions))),
        "MAE": float(mean_absolute_error(actual, predictions)),
        "MAPE": float(mean_absolute_percentage_error(
            actual, predictions
        ) * 100),
        "R2": float(r2_score(actual, predictions)),
        "Test_Rows": len(volume_test_data),
        "Test_Timestamps": volume_test_data["timestamp"].nunique(),
    })
    
    prediction_frames.append(pd.DataFrame({
        "road_id": volume_test_data["road_id"].to_numpy(),
        "timestamp": volume_test_data["timestamp"].to_numpy(),
        "target_timestamp": volume_test_data["next_timestamp"].to_numpy(),
        "Task": "Traffic Volume",
        "Horizon": 1,
        "Horizon_Minutes": 30,
        "Unit": "vehicles",
        "Actual": actual,
        "Predicted": predictions,
    }))
    
    forecast_jobs = [
        ("Traffic Volume", "volume", "target_volume_h", "vehicles", [2, 3, 4]),
        ("Average Speed", "avg_speed", "target_avg_speed_h", "km/h", [1, 2, 3, 4]),
        ("Travel Time", "travel_time", "target_travel_time_h", "minutes", [1, 2, 3, 4]),
    ]
    
    for task_name, task_slug, target_prefix, unit, horizons in forecast_jobs:
        for horizon in horizons:
            target_column = f"{target_prefix}{horizon}"
            timestamp_column = f"target_timestamp_h{horizon}"
            
            _, _, X_test, _, _, test_mask = split_horizon_data(
                data,
                features,
                target_column,
                timestamp_column,
            )
            
            test_data = data.loc[test_mask]
            actual = test_data[target_column].to_numpy()
            
            model_path = MODEL_DIR / f"{task_slug}_h{horizon}_best_model.pkl"
            model = joblib.load(model_path)
            predictions = model.predict(X_test)
            
            result_rows.append({
                "Task": task_name,
                "Horizon": horizon,
                "Horizon_Minutes": horizon * 30,
                "Unit": unit,
                "RMSE": float(np.sqrt(mean_squared_error(
                    actual, predictions
                ))),
                "MAE": float(mean_absolute_error(actual, predictions)),
                "MAPE": float(mean_absolute_percentage_error(
                    actual, predictions
                ) * 100),
                "R2": float(r2_score(actual, predictions)),
                "Test_Rows": len(actual),
                "Test_Timestamps": test_data["timestamp"].nunique(),
            })
            
            prediction_frames.append(pd.DataFrame({
                "road_id": test_data["road_id"].to_numpy(),
                "timestamp": test_data["timestamp"].to_numpy(),
                "target_timestamp": test_data[timestamp_column].to_numpy(),
                "Task": task_name,
                "Horizon": horizon,
                "Horizon_Minutes": horizon * 30,
                "Unit": unit,
                "Actual": actual,
                "Predicted": predictions,
            }))
    
    return (
        pd.DataFrame(result_rows),
        pd.concat(prediction_frames, ignore_index=True),
    )

def main():
    protect_evaluation_outputs()
    
    raw_data = load_data()
    source_rows = len(raw_data)
    
    data, features = prepare_data(raw_data)
    
    rows_without_next_window = int(
        data.attrs.get("rows_without_next_window", 0)
    )
    rows_missing_targets = int(
        data.attrs.get("rows_missing_targets", 0)
    )
    rows_with_missing_features = int(
        features.isna().any(axis=1).sum()
    )
    
    X_train, X_val, X_test, train_mask, validation_mask, test_mask = (
        split_data(data, features)
    )
    
    timestamps = sorted(data["timestamp"].unique())
    train_end = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_end = timestamps[int(len(timestamps) * 0.85) - 1]
    
    volume_keys = pd.read_csv(RUN_DIR / "volume_test_keys.csv")
    volume_keys["timestamp"] = pd.to_datetime(
        volume_keys["timestamp"]
    )
    
    volume_index = pd.MultiIndex.from_frame(
        data[["road_id", "timestamp"]]
    )
    requested_volume_index = pd.MultiIndex.from_frame(
        volume_keys[["road_id", "timestamp"]]
    )
    
    volume_mask = (
        volume_index.isin(requested_volume_index)
        & test_mask.to_numpy()
    )
    
    X_volume_test = X_test.loc[data.index[volume_mask]]
    volume_test_data = data.loc[data.index[volume_mask]]
    
    classification_keys_path = RUN_DIR / "classification_test_keys.csv"
    
    if not classification_keys_path.exists():
        data.loc[
            test_mask, ["road_id", "timestamp", "next_timestamp"]
        ].to_csv(classification_keys_path, index=False)
    
    results = []
    
    volume_model = joblib.load(
        MODEL_DIR / "volume_best_model.pkl"
    )
    volume_predictions = volume_model.predict(X_volume_test)
    volume_actual = volume_test_data["target_volume"].to_numpy()
    
    results.append({
        "Task": "Traffic Volume",
        "RMSE": float(np.sqrt(mean_squared_error(
            volume_actual, volume_predictions
        ))),
        "MAE": float(mean_absolute_error(
            volume_actual, volume_predictions
        )),
        "MAPE": float(mean_absolute_percentage_error(
            volume_actual, volume_predictions
        ) * 100),
        "R2": float(r2_score(volume_actual, volume_predictions)),
        "Test_Rows": len(volume_test_data),
        "Test_Timestamps": volume_test_data["timestamp"].nunique(),
    })
    
    pd.DataFrame({
        "road_id": volume_test_data["road_id"].to_numpy(),
        "timestamp": volume_test_data["timestamp"].to_numpy(),
        "target_timestamp": volume_test_data["next_timestamp"].to_numpy(),
        "actual_volume": volume_actual,
        "predicted_volume": volume_predictions,
    }).to_csv(
        RUN_DIR / "classical_volume_test_predictions.csv",
        index=False,
    )
    
    forecast_results, forecast_predictions = evaluate_forecast_horizons(
        data,
        features,
        volume_test_data,
        volume_predictions,
    )
    
    forecast_results.to_csv(
        RUN_DIR / "forecast_evaluation_results.csv",
        index=False,
    )
    forecast_predictions.to_csv(
        RUN_DIR / "multi_horizon_regression_predictions.csv",
        index=False,
    )
    
    lstm_result_path = RUN_DIR / "lstm_evaluation_results.csv"
    lstm_predictions_path = RUN_DIR / "lstm_volume_test_predictions.csv"
    
    if lstm_result_path.exists() and lstm_predictions_path.exists():
        classical_keys = pd.DataFrame({
            "road_id": volume_test_data["road_id"].astype(str).to_numpy(),
            "timestamp": pd.to_datetime(
                volume_test_data["timestamp"]
            ).to_numpy(),
        }).sort_values(
            ["road_id", "timestamp"]
        ).reset_index(drop=True)
        
        lstm_predictions = pd.read_csv(
            lstm_predictions_path,
            parse_dates=["timestamp"],
        )
        
        lstm_keys = lstm_predictions[["road_id", "timestamp"]].copy()
        lstm_keys["road_id"] = lstm_keys["road_id"].astype(str)
        lstm_keys = lstm_keys.sort_values(
            ["road_id", "timestamp"]
        ).reset_index(drop=True)
        
        if not classical_keys.equals(lstm_keys):
            raise ValueError(
                "Classical and LSTM volume metrics do not use identical test keys."
            )
        
        results.extend(
            pd.read_csv(lstm_result_path).to_dict("records")
        )
    
    model_configs = [
        ("Congestion", "target_congestion", "congestion_best_model.pkl", None),
        ("Accident Risk", "target_accident", "accident_best_model.pkl", "accident_best_threshold.pkl"),
    ]
    
    for task_name, target, model_file, threshold_file in model_configs:
        model = joblib.load(MODEL_DIR / model_file)
        
        actual = data.loc[test_mask, target]
        X_task = X_test
        
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_task)
            
            if scores.shape[1] == 2:
                scores = scores[:, 1]
        else:
            scores = model.decision_function(X_task)
        
        if threshold_file:
            threshold = float(joblib.load(
                MODEL_DIR / threshold_file
            ))
            predicted = (scores >= threshold).astype(int)
            auc = roc_auc_score(actual.astype(int), scores)
            average = "binary"
        else:
            predicted = model.predict(X_task)
            
            auc = roc_auc_score(
                actual.astype(str),
                scores,
                multi_class="ovr",
                average="macro",
                labels=model.classes_,
            )
            
            average = "macro"
            threshold = np.nan
        
        results.append({
            "Task": task_name,
            "Accuracy": float(accuracy_score(actual, predicted)),
            "Precision": float(precision_score(
                actual, predicted, average=average, zero_division=0
            )),
            "Recall": float(recall_score(
                actual, predicted, average=average, zero_division=0
            )),
            "F1 Score": float(f1_score(
                actual, predicted, average=average, zero_division=0
            )),
            "ROC-AUC": float(auc),
            "Threshold": threshold,
            "Test_Rows": len(actual),
            "Test_Timestamps": data.loc[
                test_mask, "timestamp"
            ].nunique(),
        })
        
        labels = sorted(pd.Series(actual).astype(str).unique())
        
        matrix = confusion_matrix(
            actual.astype(str),
            pd.Series(predicted).astype(str),
            labels=labels,
        )
        
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=labels,
        )
        display.plot(cmap="Blues", xticks_rotation=45)
        
        plt.title(task_name + " Confusion Matrix")
        plt.tight_layout()
        
        figure_dir = RUN_DIR / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        
        figure_path = figure_dir / (
            task_name.lower().replace(" ", "_")
            + "_confusion_matrix.png"
        )
        
        if not figure_path.exists():
            plt.savefig(figure_path)
        
        plt.close()
    
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    
    evaluation_path = RUN_DIR / "evaluation_results.csv"
    
    if not evaluation_path.exists():
        pd.DataFrame(results).to_csv(
            evaluation_path,
            index=False,
        )
    
    replay_path = RUN_DIR / "baseline_artifact_replay.csv"
    
    if not replay_path.exists():
        replay = replay_original_artifacts(
            data,
            features,
            test_mask,
            volume_test_data,
        )
        replay.to_csv(replay_path, index=False)
    else:
        replay = pd.read_csv(replay_path)
    
    summary = pd.DataFrame([{
        "source_candidate_rows": source_rows,
        "rows_excluded_without_a_valid_next_half_hour_window": rows_without_next_window,
        "rows_excluded_with_missing_next_window_targets": rows_missing_targets,
        "rows_retained_with_missing_features_for_train_only_imputation": rows_with_missing_features,
        "test_start": volume_test_data["timestamp"].min(),
        "test_end": timestamps[-1],
        "classical_lstm_common_test_rows": len(volume_test_data),
        "classical_lstm_common_test_timestamps": volume_test_data["timestamp"].nunique(),
        "volume_test_key_mismatches": int(
            len(volume_keys) - len(volume_test_data)
        ),
        "train_end": train_end,
        "validation_end": validation_end,
    }])
    
    eligibility_path = RUN_DIR / "evaluation_eligibility.csv"
    
    if not eligibility_path.exists():
        summary.to_csv(eligibility_path, index=False)
    
    combined = pd.concat(
        [pd.DataFrame(results), replay],
        ignore_index=True,
        sort=False,
    )
    
    print(combined.to_string(index=False))
    print("Versioned results:", RUN_DIR)

if __name__ == "__main__":
    main()
