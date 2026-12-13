import importlib
import json
import os
import sys
import tempfile
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from project_config import (
    get_model_dir,
    get_run_dir,
    get_run_id,
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent

RUN_ID = get_run_id("priority2")
RUN_DIR = get_run_dir(RUN_ID)
MODEL_DIR = get_model_dir(RUN_ID, "existing")

DATA_PATH = (
    get_run_dir(get_run_id("dashboard"))
    / "processed"
    / "flowcast_processed_data.csv"
)

def split_classification_samples(
    data,
    features,
    train_fraction=0.70,
    validation_fraction=0.15,
):
    if not (
        0 < train_fraction
        < train_fraction + validation_fraction
        < 1
    ):
        raise ValueError(
            "Train and validation fractions must leave a test period."
        )
    
    required_columns = {"timestamp", "next_timestamp"}
    
    if not required_columns.issubset(data.columns):
        raise ValueError(
            "Data must include origin and next-window timestamps."
        )
    
    if not data.index.equals(features.index):
        raise ValueError(
            "Feature and target rows must have matching indexes."
        )
    
    timestamps = sorted(
        pd.to_datetime(data["timestamp"]).unique()
    )
    
    if len(timestamps) < 3:
        raise ValueError(
            "At least three distinct timestamps are required."
        )
    
    train_position = int(len(timestamps) * train_fraction) - 1
    
    validation_position = int(
        len(timestamps) * (train_fraction + validation_fraction)
    ) - 1
    
    train_cut = timestamps[train_position]
    validation_cut = timestamps[validation_position]
    
    origin = pd.to_datetime(data["timestamp"])
    target_time = pd.to_datetime(data["next_timestamp"])
    
    train_mask = (
        (origin <= train_cut)
        & (target_time <= train_cut)
    )
    
    validation_mask = (
        (origin > train_cut)
        & (origin <= validation_cut)
        & (target_time > train_cut)
        & (target_time <= validation_cut)
    )
    
    test_mask = (
        (origin > validation_cut)
        & (target_time > validation_cut)
    )
    
    assigned = train_mask | validation_mask | test_mask
    
    if not assigned.any():
        raise ValueError(
            "No classification samples remain after boundary purging."
        )
    
    if not (target_time.loc[train_mask] <= train_cut).all():
        raise AssertionError(
            "A training target crosses the training boundary."
        )
    
    valid_validation_targets = (
        (target_time.loc[validation_mask] > train_cut)
        & (target_time.loc[validation_mask] <= validation_cut)
    )
    
    if not valid_validation_targets.all():
        raise AssertionError(
            "A validation target falls outside the validation split."
        )
    
    if not (target_time.loc[test_mask] > validation_cut).all():
        raise AssertionError(
            "A test target crosses into the validation period."
        )
    
    masks = {
        "train": train_mask,
        "validation": validation_mask,
        "test": test_mask,
    }
    
    summary = {
        "train_boundary": pd.Timestamp(train_cut),
        "validation_boundary": pd.Timestamp(validation_cut),
        "first_test_origin": origin.loc[test_mask].min(),
        "last_test_target": target_time.loc[test_mask].max(),
        "purged_boundary_rows": int((~assigned).sum()),
        "row_counts": {},
    }
    
    for name, mask in masks.items():
        summary["row_counts"][name] = int(mask.sum())
    
    partitions = {}
    
    for name, mask in masks.items():
        partitions[name] = (
            features.loc[mask],
            data.loc[mask].copy(),
        )
    
    return partitions, masks, summary


def class_report_frame(actual, predicted, labels, target_name):
    report = classification_report(
        actual,
        predicted,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    
    rows = []
    
    for label in labels:
        metrics = report[str(label)]
        
        row = {
            "Target": target_name,
            "Class": label,
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1-score"],
            "Support": int(metrics["support"]),
        }
        
        rows.append(row)
    
    for name in ["macro avg", "weighted avg"]:
        metrics = report[name]
        
        row = {
            "Target": target_name,
            "Class": name,
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1-score"],
            "Support": int(metrics["support"]),
        }
        
        rows.append(row)
    
    return pd.DataFrame(rows)


def evaluate_selected_classifiers(legacy, partitions, masks, data):
    X_test, test_data = partitions["test"]
    
    tasks = [
        (
            "Congestion",
            "target_congestion",
            "congestion_best_model.pkl",
        ),
        (
            "Accident Risk",
            "target_accident",
            "accident_best_model.pkl",
        ),
    ]
    
    test_rows = []
    report_frames = []
    prediction_frames = []
    confusion_frames = []
    
    for task, target, filename in tasks:
        model = joblib.load(MODEL_DIR / filename)
        
        actual = test_data[target]
        scores = legacy.get_model_scores(model, X_test)
        
        if task == "Congestion":
            labels = [
                "Free-flow",
                "Moderate",
                "Heavy",
                "Severe",
            ]
            
            predicted = model.predict(X_test)
            auc_labels = sorted(list(model.classes_))
            
            auc = roc_auc_score(
                actual.astype(str),
                scores,
                labels=auc_labels,
                multi_class="ovr",
                average="macro",
            )
            
            threshold = np.nan
        
        else:
            labels = [0, 1]
            
            threshold = float(
                joblib.load(
                    MODEL_DIR / "accident_best_threshold.pkl"
                )
            )
            
            predicted = (scores >= threshold).astype(int)
            
            auc = roc_auc_score(
                actual.astype(int),
                scores,
            )
        
        if task == "Congestion":
            average = "macro"
        else:
            average = "binary"
        
        metrics = {
            "Task": task,
            "Accuracy": float(
                accuracy_score(actual, predicted)
            ),
            "Precision": float(
                precision_score(
                    actual,
                    predicted,
                    average=average,
                    zero_division=0,
                )
            ),
            "Recall": float(
                recall_score(
                    actual,
                    predicted,
                    average=average,
                    zero_division=0,
                )
            ),
            "F1 Score": float(
                f1_score(
                    actual,
                    predicted,
                    average=average,
                    zero_division=0,
                )
            ),
            "ROC-AUC": float(auc),
            "Threshold": threshold,
            "Test_Rows": len(actual),
            "Test_Timestamps": test_data["timestamp"].nunique(),
        }
        
        test_rows.append(metrics)
        
        report = class_report_frame(
            actual,
            predicted,
            labels,
            task,
        )
        
        report_frames.append(report)
        
        matrix = confusion_matrix(
            actual,
            predicted,
            labels=labels,
        )
        
        matrix_frame = pd.DataFrame(
            matrix,
            index=pd.Index(labels, name="Actual"),
            columns=pd.Index(labels, name="Predicted"),
        ).reset_index()
        
        confusion_frames.append(matrix_frame)
        
        prediction_frame = test_data[
            ["road_id", "timestamp", "next_timestamp"]
        ].copy()
        
        prediction_frame = prediction_frame.rename(
            columns={
                "next_timestamp": "target_timestamp"
            }
        )
        
        prediction_frame["Task"] = task
        prediction_frame["Actual"] = actual.to_numpy()
        prediction_frame["Predicted"] = predicted
        
        if np.ndim(scores) == 1:
            prediction_frame["Score"] = scores
        else:
            prediction_frame["Score"] = np.nan
        
        prediction_frames.append(prediction_frame)
    
    return (
        pd.DataFrame(test_rows),
        pd.concat(report_frames, ignore_index=True),
        pd.concat(prediction_frames, ignore_index=True),
        confusion_frames,
    )


def build_split_summary(raw_data, data, masks, split_summary):
    summary = {
        "input_processed_dataset": str(DATA_PATH),
        "source_rows_before_target_filter": len(raw_data),
        "eligible_rows_before_boundary_purge": len(data),
        "purged_boundary_rows": split_summary["purged_boundary_rows"],
        "train_boundary": str(split_summary["train_boundary"]),
        "validation_boundary": str(split_summary["validation_boundary"]),
        "split_assignment": (
            "sample origin and next-window target must lie in the same "
            "chronological split"
        ),
    }
    
    for name, mask in masks.items():
        origins = pd.to_datetime(
            data.loc[mask, "timestamp"]
        )
        
        targets = pd.to_datetime(
            data.loc[mask, "next_timestamp"]
        )
        
        summary[f"{name}_rows"] = int(mask.sum())
        summary[f"{name}_origin_start"] = str(origins.min())
        summary[f"{name}_origin_end"] = str(origins.max())
        summary[f"{name}_target_start"] = str(targets.min())
        summary[f"{name}_target_end"] = str(targets.max())
        
        positives = data.loc[
            mask,
            "target_accident",
        ].sum()
        
        summary[f"{name}_accident_positives"] = int(positives)
    
    return summary


def assert_report_matches(path, expected):
    existing = pd.read_csv(path)
    
    try:
        pd.testing.assert_frame_equal(
            existing,
            expected,
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )
    
    except AssertionError as error:
        raise FileExistsError(
            f"Existing report differs from expected output: {path}"
        ) from error


def write_csv_if_missing(frame, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    
    if path.exists():
        assert_report_matches(path, frame)
        return
    
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    
    os.close(file_descriptor)
    
    temporary_path = Path(temporary_name)
    
    try:
        frame.to_csv(
            temporary_path,
            index=False,
        )
        
        with temporary_path.open("r+b") as temporary_file:
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        
        try:
            os.link(temporary_path, path)
        
        except FileExistsError:
            assert_report_matches(path, frame)
    
    finally:
        temporary_path.unlink(missing_ok=True)


def complete_existing_priority2_run():
    required_artifacts = [
        MODEL_DIR / "model_features.pkl",
        MODEL_DIR / "congestion_best_model.pkl",
        MODEL_DIR / "congestion_decision_tree.pkl",
        MODEL_DIR / "congestion_random_forest.pkl",
        MODEL_DIR / "congestion_svm.pkl",
        MODEL_DIR / "accident_best_model.pkl",
        MODEL_DIR / "accident_best_threshold.pkl",
        MODEL_DIR / "accident_decision_tree.pkl",
        MODEL_DIR / "accident_random_forest.pkl",
        MODEL_DIR / "accident_svm.pkl",
        MODEL_DIR / "accident_xgboost.pkl",
    ]
    
    required_records = [
        RUN_DIR / "model_scoreboard.csv",
        RUN_DIR / "model_selection.json",
    ]
    
    missing = []
    
    for path in required_artifacts + required_records:
        if not path.exists():
            missing.append(path)
    
    if missing:
        raise FileNotFoundError(
            "Cannot complete the saved Priority 2 run. Missing files: "
            + ", ".join(str(path) for path in missing)
        )
    
    selection_path = RUN_DIR / "model_selection.json"
    
    selection = json.loads(
        selection_path.read_text(encoding="utf-8")
    )
    
    selected_models = selection.get("selected_models", {})
    
    if selection.get("selection_data") != "validation only":
        raise ValueError(
            "Saved model selection is not marked validation-only."
        )
    
    if set(selected_models) != {"Congestion", "Accident"}:
        raise ValueError(
            "Saved validation model selection record is incomplete."
        )
    
    valid_candidates = {
        "Congestion": {
            "Decision Tree",
            "Random Forest",
            "SVM",
        },
        "Accident": {
            "Decision Tree",
            "Random Forest",
            "SVM",
            "XGBoost",
        },
    }
    
    candidate_paths = {}
    
    for task, model_name in selected_models.items():
        if model_name not in valid_candidates[task]:
            raise ValueError(
                f"Unexpected saved {task} candidate: {model_name}"
            )
        
        filename = (
            task.lower()
            + "_"
            + model_name.lower().replace(" ", "_")
            + ".pkl"
        )
        
        candidate_paths[task] = MODEL_DIR / filename
    
    for path in candidate_paths.values():
        if not path.exists():
            raise FileNotFoundError(
                "A model selected on validation is missing."
            )
    
    source_path = str(BASE_DIR / "src")
    
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    
    legacy = importlib.import_module("ml_models")
    
    legacy.RUN_ID = RUN_ID
    legacy.RUN_DIR = RUN_DIR
    legacy.MODEL_DIR = MODEL_DIR
    legacy.DATA_PATH = DATA_PATH
    
    raw_data = legacy.load_data()
    
    data, features = legacy.prepare_data(raw_data)
    
    partitions, masks, split_summary = split_classification_samples(
        data,
        features,
    )
    
    (
        metrics,
        class_report,
        predictions,
        confusion_frames,
    ) = evaluate_selected_classifiers(
        legacy,
        partitions,
        masks,
        data,
    )
    
    summary = pd.DataFrame([
        build_split_summary(
            raw_data,
            data,
            masks,
            split_summary,
        )
    ])
    
    report_frames = {
        RUN_DIR / "evaluation_results.csv": metrics,
        RUN_DIR / "per_class_metrics.csv": class_report,
        RUN_DIR / "classification_test_predictions.csv": predictions,
        RUN_DIR / "classification_split_summary.csv": summary,
    }
    
    confusion_paths = [
        RUN_DIR / "confusion_matrix_congestion.csv",
        RUN_DIR / "confusion_matrix_accident_risk.csv",
    ]
    
    for path, matrix in zip(confusion_paths, confusion_frames):
        report_frames[path] = matrix
    
    for path, frame in report_frames.items():
        write_csv_if_missing(frame, path)
    
    print("Validation-only selected models:", selected_models)
    
    print(
        "Horizon-safe split summary:\n",
        summary.to_string(index=False),
    )
    
    print(
        "Held-out test metrics:\n",
        metrics.to_string(index=False),
    )
    
    print("Priority 2 outputs:", RUN_DIR, MODEL_DIR)


def run_priority2_classification():
    output_directories = [
        RUN_DIR,
        MODEL_DIR,
    ]
    
    for output_dir in output_directories:
        if output_dir.exists() and any(output_dir.iterdir()):
            return complete_existing_priority2_run()
    
    source_path = str(BASE_DIR / "src")
    
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    
    legacy = importlib.import_module("ml_models")
    
    legacy.RUN_ID = RUN_ID
    legacy.RUN_DIR = RUN_DIR
    legacy.MODEL_DIR = MODEL_DIR
    legacy.DATA_PATH = DATA_PATH
    
    raw_data = legacy.load_data()
    
    data, features = legacy.prepare_data(raw_data)
    
    partitions, masks, split_summary = split_classification_samples(
        data,
        features,
    )
    
    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    
    joblib.dump(
        list(features.columns),
        MODEL_DIR / "model_features.pkl",
        compress=3,
    )
    
    validation_scores = []
    
    tasks = [
        ("Congestion", "target_congestion"),
        ("Accident", "target_accident"),
    ]
    
    for task, target in tasks:
        labels = data[target]
        
        if task == "Accident":
            labels = labels.astype(int)
        
        results = legacy.train_classification_models(
            task,
            partitions["train"][0],
            partitions["validation"][0],
            partitions["test"][0],
            labels.loc[masks["train"]],
            labels.loc[masks["validation"]],
            labels.loc[masks["test"]],
        )
        
        validation_scores.extend(results)
    
    scoreboard = pd.DataFrame(validation_scores)
    
    scoreboard.to_csv(
        RUN_DIR / "model_scoreboard.csv",
        index=False,
    )
    
    congestion_results = scoreboard.loc[
        scoreboard["Task"].eq("Congestion")
    ]
    
    selected_congestion = congestion_results.sort_values(
        "Validation_F1",
        ascending=False,
    ).iloc[0]["Model"]
    
    accident_results = scoreboard.loc[
        scoreboard["Task"].eq("Accident")
    ]
    
    selected_accident = accident_results.sort_values(
        "Validation_ROC_AUC",
        ascending=False,
    ).iloc[0]["Model"]
    
    selected = {
        "Congestion": selected_congestion,
        "Accident": selected_accident,
    }
    
    selection_record = {
        "selection_data": "validation only",
        "congestion_selection_metric": "macro F1",
        "accident_selection_metric": "ROC-AUC",
        "selected_models": selected,
    }
    
    selection_path = RUN_DIR / "model_selection.json"
    
    selection_path.write_text(
        json.dumps(selection_record, indent=2),
        encoding="utf-8",
    )
    
    (
        test_metrics,
        class_report,
        test_predictions,
        confusion_frames,
    ) = evaluate_selected_classifiers(
        legacy,
        partitions,
        masks,
        data,
    )
    
    summary = pd.DataFrame([
        build_split_summary(
            raw_data,
            data,
            masks,
            split_summary,
        )
    ])
    
    report_frames = {
        RUN_DIR / "evaluation_results.csv": test_metrics,
        RUN_DIR / "per_class_metrics.csv": class_report,
        RUN_DIR / "classification_test_predictions.csv": test_predictions,
        RUN_DIR / "classification_split_summary.csv": summary,
    }
    
    confusion_tasks = [
        "congestion",
        "accident_risk",
    ]
    
    for task, matrix in zip(confusion_tasks, confusion_frames):
        path = RUN_DIR / f"confusion_matrix_{task}.csv"
        report_frames[path] = matrix
    
    for path, frame in report_frames.items():
        write_csv_if_missing(frame, path)
    
    print("Validation-only model selection:", selected)
    
    print(
        "Horizon-safe split summary:",
        json.dumps(summary.to_dict(orient="records"), indent=2),
    )
    
    print(
        "Held-out test metrics:\n",
        test_metrics.to_string(index=False),
    )
    
    print("Priority 2 outputs:", RUN_DIR, MODEL_DIR)


if __name__ == "__main__":
    run_priority2_classification()
