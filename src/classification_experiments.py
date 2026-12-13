import json
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent

RUN_ID = "priority2_controlled_experiments_v1"
RUN_DIR = BASE_DIR / "reports" / "runs" / RUN_ID

DATA_PATH = (
    BASE_DIR / "reports" / "runs" / "priority1_causal_v1"
    / "processed" / "flowcast_processed_data.csv"
)

LOCKED_SPLIT_SUMMARY = (
    BASE_DIR / "reports" / "runs" / "priority2_horizon_safe_v1"
    / "classification_split_summary.csv"
)

CONGESTION_CLASSES = ["Free-flow", "Moderate", "Heavy", "Severe"]

NUMERIC_FEATURES = [
    "latitude", "longitude", "traffic_volume", "vehicle_count",
    "avg_speed", "occupancy", "travel_time", "accident_count",
    "signal_timing", "road_capacity", "hour", "day_of_week",
    "is_weekend", "hour_sin", "hour_cos", "day_sin", "day_cos",
    "is_peak_period", "volume_capacity_ratio", "capacity_headroom",
    "volume_lag_1", "volume_lag_2", "volume_lag_48",
    "volume_rolling_mean_4", "volume_rolling_std_4",
    "volume_rolling_mean_8", "volume_rolling_std_8", "temperature",
    "rainfall", "visibility", "public_holiday", "event_flag",
    "roadwork_flag", "rain_flag", "low_visibility_flag",
    "holiday_peak_interaction",
]

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_condition",
    "temperature_band",
]

WEIGHT_FACTORS = [1.0, 1.25, 1.50]

CONGESTION_POLICIES = {
    "argmax": {
        "Heavy": 1.0,
        "Severe": 1.0,
    },
    
    "heavy_1.05_severe_1.10": {
        "Heavy": 1.05,
        "Severe": 1.10,
    },
    
    "heavy_1.10_severe_1.20": {
        "Heavy": 1.10,
        "Severe": 1.20,
    },
}

SVM_C_VALUES = [0.5, 1.0, 2.0]
XGBOOST_SCALE_FACTORS = [0.75, 1.0, 1.25]

def prepare_classification_rows(raw_data):
    data = raw_data.sort_values(
        ["road_id", "timestamp"]
    ).copy()
    
    grouped = data.groupby("road_id", sort=False)
    
    data["next_timestamp"] = grouped["timestamp"].shift(-1)
    data["target_volume"] = grouped["traffic_volume"].shift(-1)
    data["target_congestion"] = grouped["congestion_level"].shift(-1)
    
    next_accident_count = grouped["accident_count"].shift(-1)
    
    data["target_accident"] = np.where(
        next_accident_count.notna(),
        (next_accident_count > 0).astype(float),
        np.nan,
    )
    
    expected_timestamp = data["timestamp"] + pd.Timedelta(minutes=30)
    
    valid_next_window = data["next_timestamp"].eq(expected_timestamp)
    data = data.loc[valid_next_window].copy()
    
    valid_labels = (
        data["target_volume"].notna()
        & data["target_congestion"].notna()
        & data["target_accident"].notna()
    )
    
    return data.loc[valid_labels].copy()


def build_raw_feature_matrix(data):
    numeric_columns = []
    categorical_columns = []
    
    for column in NUMERIC_FEATURES:
        if column in data.columns:
            numeric_columns.append(column)
    
    for column in CATEGORICAL_FEATURES:
        if column in data.columns:
            categorical_columns.append(column)
    
    selected_columns = numeric_columns + categorical_columns
    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    
    missing_columns = []
    
    for column in required_columns:
        if column not in selected_columns:
            missing_columns.append(column)
    
    if missing_columns:
        raise ValueError(
            f"Required model features are missing: {missing_columns}"
        )
    
    if "event_proximity" in selected_columns:
        raise AssertionError(
            "event_proximity must remain excluded in experiments."
        )
    
    features = data[selected_columns].copy()
    
    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )
    
    return features, numeric_columns, categorical_columns


def build_fold_plan(data, saved_train_boundary, locked_test_boundary):
    timestamps = sorted(
        pd.to_datetime(data["timestamp"]).unique()
    )
    
    if len(timestamps) < 10:
        raise ValueError(
            "Not enough timestamps to form three folds."
        )
    
    train_boundary = pd.Timestamp(saved_train_boundary)
    locked_boundary = pd.Timestamp(locked_test_boundary)
    
    if train_boundary >= locked_boundary:
        raise ValueError(
            "Training boundary must come before the locked test boundary."
        )
    
    fold1_train_end = timestamps[int(len(timestamps) * 0.40) - 1]
    fold1_validation_end = timestamps[int(len(timestamps) * 0.55) - 1]
    
    if not (
        fold1_train_end < fold1_validation_end < train_boundary
    ):
        raise ValueError(
            "Earlier fold boundaries must come before the saved training boundary."
        )
    
    boundaries = [
        (
            "fold_1",
            pd.Timestamp(fold1_train_end),
            pd.Timestamp(fold1_validation_end),
        ),
        (
            "fold_2",
            pd.Timestamp(fold1_validation_end),
            train_boundary,
        ),
        (
            "fold_3",
            train_boundary,
            locked_boundary,
        ),
    ]
    
    origin = pd.to_datetime(data["timestamp"])
    target_time = pd.to_datetime(data["next_timestamp"])
    
    folds = []
    
    for name, train_end, validation_end in boundaries:
        if validation_end > locked_boundary:
            raise AssertionError(
                "Validation fold exceeds the locked test boundary."
            )
        
        train_mask = (
            (origin <= train_end)
            & (target_time <= train_end)
        )
        
        validation_mask = (
            (origin > train_end)
            & (origin <= validation_end)
            & (target_time > train_end)
            & (target_time <= validation_end)
        )
        
        if not train_mask.any() or not validation_mask.any():
            raise ValueError(
                f"{name} has an empty train or validation split."
            )
        
        if not (target_time.loc[train_mask] <= train_end).all():
            raise AssertionError(
                f"{name} training targets cross the fold boundary."
            )
        
        valid_validation_targets = (
            (target_time.loc[validation_mask] > train_end)
            & (target_time.loc[validation_mask] <= validation_end)
        )
        
        if not valid_validation_targets.all():
            raise AssertionError(
                f"{name} validation targets cross a fold boundary."
            )
        
        fold = {
            "name": name,
            "train_end": train_end,
            "validation_end": validation_end,
            "train_mask": train_mask,
            "validation_mask": validation_mask,
        }
        
        folds.append(fold)
    
    return folds


def make_preprocessor(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
    ])
    
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="__MISSING__",
                keep_empty_features=True,
            ),
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])
    
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        
        remainder="drop",
        sparse_threshold=0.0,
    )
    
    return preprocessor


def make_pipeline(estimator, numeric_columns, categorical_columns, scale=False):
    preprocessor = make_preprocessor(
        numeric_columns,
        categorical_columns,
    )
    
    steps = [
        ("preprocess", preprocessor),
    ]
    
    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )
    
    steps.append(
        ("model", estimator)
    )
    
    return Pipeline(steps)


def class_sample_weights(labels, factor):
    weights = np.ones(len(labels), dtype=float)
    
    if factor != 1.0:
        heavy_classes = pd.Series(labels).isin(
            ["Heavy", "Severe"]
        )
        
        weights[heavy_classes.to_numpy()] = factor
    
    return weights


def adjust_congestion_scores(probabilities, classes, policy):
    adjusted = probabilities.copy()
    
    for class_name, factor in policy.items():
        class_index = list(classes).index(class_name)
        adjusted[:, class_index] *= factor
    
    predictions = np.asarray(classes)[
        np.argmax(adjusted, axis=1)
    ]
    
    return predictions


def classification_outputs(
    task,
    fold_name,
    experiment,
    actual,
    predicted,
    labels,
):
    report = classification_report(
        actual,
        predicted,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    
    per_class = []
    
    for label in labels:
        class_metrics = report[str(label)]
        
        row = {
            "Task": task,
            "Fold": fold_name,
            "Experiment": experiment,
            "Class": label,
            "Precision": class_metrics["precision"],
            "Recall": class_metrics["recall"],
            "F1": class_metrics["f1-score"],
            "Support": int(class_metrics["support"]),
        }
        
        per_class.append(row)
    
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=labels,
    )
    
    confusion = []
    
    for row_index in range(len(labels)):
        for column_index in range(len(labels)):
            row = {
                "Task": task,
                "Fold": fold_name,
                "Experiment": experiment,
                "Actual": labels[row_index],
                "Predicted": labels[column_index],
                "Count": int(matrix[row_index, column_index]),
            }
            
            confusion.append(row)
    
    return per_class, confusion


def congestion_metrics(
    fold,
    experiment,
    policy_name,
    model,
    X_val,
    y_val,
):
    estimator = model.named_steps["model"]
    
    probabilities = model.predict_proba(X_val)
    
    predictions = adjust_congestion_scores(
        probabilities,
        estimator.classes_,
        CONGESTION_POLICIES[policy_name],
    )
    
    per_class, confusion = classification_outputs(
        "Congestion",
        fold["name"],
        experiment,
        y_val,
        predictions,
        CONGESTION_CLASSES,
    )
    
    for row in per_class:
        row["Decision_Policy"] = policy_name
    
    for row in confusion:
        row["Decision_Policy"] = policy_name
    
    metrics = {
        "Task": "Congestion",
        "Fold": fold["name"],
        "Experiment": experiment,
        "Decision_Policy": policy_name,
        "Accuracy": float(accuracy_score(y_val, predictions)),
        "Precision": float(
            precision_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "Recall": float(
            recall_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "Macro_F1": float(
            f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "Validation_Rows": len(y_val),
    }
    
    return metrics, per_class, confusion


def accident_metrics(fold, experiment, model, X_val, y_val):
    estimator = model.named_steps["model"]
    
    if hasattr(estimator, "predict_proba"):
        classes = list(estimator.classes_)
        positive_index = classes.index(1)
        
        scores = model.predict_proba(X_val)[:, positive_index]
        score_method = "positive-class probability"
    
    else:
        scores = model.decision_function(X_val)
        score_method = "positive-class decision score"
    
    predictions = model.predict(X_val)
    
    per_class, confusion = classification_outputs(
        "Accident Risk",
        fold["name"],
        experiment,
        y_val,
        predictions,
        [0, 1],
    )
    
    metrics = {
        "Task": "Accident Risk",
        "Fold": fold["name"],
        "Experiment": experiment,
        "ROC_AUC": float(roc_auc_score(y_val, scores)),
        "PR_AUC_Average_Precision": float(
            average_precision_score(y_val, scores)
        ),
        "Accuracy": float(accuracy_score(y_val, predictions)),
        "Precision": float(
            precision_score(y_val, predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_val, predictions, zero_division=0)
        ),
        "F1": float(
            f1_score(y_val, predictions, zero_division=0)
        ),
        "Validation_Rows": len(y_val),
        "Validation_Positives": int(np.asarray(y_val).sum()),
        "Decision_Rule": "estimator.predict() default; no threshold tuning",
        "Score_Method": score_method,
    }
    
    return metrics, per_class, confusion


def fit_model(model, X_train, y_train, sample_weight=None):
    if sample_weight is None:
        model.fit(X_train, y_train)
    else:
        model.fit(
            X_train,
            y_train,
            model__sample_weight=sample_weight,
        )
    
    return model


def make_random_forest(numeric_columns, categorical_columns):
    estimator = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    
    return make_pipeline(
        estimator,
        numeric_columns,
        categorical_columns,
    )


def make_svm(numeric_columns, categorical_columns, c_value):
    estimator = LinearSVC(
        C=c_value,
        class_weight="balanced",
        max_iter=3000,
        random_state=42,
    )
    
    return make_pipeline(
        estimator,
        numeric_columns,
        categorical_columns,
        scale=True,
    )


def make_xgboost(
    numeric_columns,
    categorical_columns,
    y_train,
    scale_factor,
):
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    
    if positives == 0:
        raise ValueError(
            "An accident training fold has no positive examples."
        )
    
    scale_pos_weight = (
        negatives / positives
    ) * scale_factor
    
    estimator = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        n_jobs=-1,
        random_state=42,
    )
    
    model = make_pipeline(
        estimator,
        numeric_columns,
        categorical_columns,
    )
    
    return model, scale_pos_weight


def load_locked_development_data():
    if not LOCKED_SPLIT_SUMMARY.exists():
        raise FileNotFoundError(
            f"Saved split summary not found: {LOCKED_SPLIT_SUMMARY}"
        )
    
    summary = pd.read_csv(LOCKED_SPLIT_SUMMARY).iloc[0]
    
    saved_train_boundary = pd.Timestamp(
        summary["train_boundary"]
    )
    
    locked_test_boundary = pd.Timestamp(
        summary["validation_boundary"]
    )
    
    kept_chunks = []
    
    for chunk in pd.read_csv(
        DATA_PATH,
        chunksize=50000,
        low_memory=False,
    ):
        chunk["timestamp"] = pd.to_datetime(
            chunk["timestamp"]
        )
        
        kept_rows = chunk.loc[
            chunk["timestamp"] <= locked_test_boundary
        ]
        
        if not kept_rows.empty:
            kept_chunks.append(kept_rows)
    
    if not kept_chunks:
        raise ValueError(
            "No rows exist at or before the saved development cutoff."
        )
    
    development_raw = pd.concat(
        kept_chunks,
        ignore_index=True,
    )
    
    development_data = prepare_classification_rows(
        development_raw
    )
    
    target_times = pd.to_datetime(
        development_data["next_timestamp"]
    )
    
    if not (target_times <= locked_test_boundary).all():
        raise AssertionError(
            "Development preparation included a target past the locked cutoff."
        )
    
    features, numeric, categorical = build_raw_feature_matrix(
        development_data
    )
    
    return (
        development_raw,
        development_data,
        features,
        numeric,
        categorical,
        saved_train_boundary,
        locked_test_boundary,
    )


def run_controlled_experiments():
    if RUN_DIR.exists() and any(RUN_DIR.iterdir()):
        raise FileExistsError(
            f"Experiment outputs already exist at {RUN_DIR}; refusing to overwrite."
        )
    
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed input dataset not found: {DATA_PATH}"
        )
    
    (
        development_raw,
        data,
        X,
        numeric,
        categorical,
        saved_train_boundary,
        locked_test_boundary,
    ) = load_locked_development_data()
    
    folds = build_fold_plan(
        data,
        saved_train_boundary,
        locked_test_boundary,
    )
    
    fold_rows = []
    congestion_rows = []
    accident_rows = []
    per_class_rows = []
    confusion_rows = []
    
    for fold in folds:
        train_mask = fold["train_mask"]
        validation_mask = fold["validation_mask"]
        
        X_train = X.loc[train_mask]
        X_val = X.loc[validation_mask]
        
        y_congestion_train = data.loc[
            train_mask, "target_congestion"
        ]
        
        y_congestion_val = data.loc[
            validation_mask, "target_congestion"
        ]
        
        y_accident_train = data.loc[
            train_mask, "target_accident"
        ].astype(int)
        
        y_accident_val = data.loc[
            validation_mask, "target_accident"
        ].astype(int)
        
        fold_summary = {
            "Fold": fold["name"],
            "Train_Origin_Start": str(
                data.loc[train_mask, "timestamp"].min()
            ),
            "Train_Origin_End": str(
                data.loc[train_mask, "timestamp"].max()
            ),
            "Train_Target_End": str(
                data.loc[train_mask, "next_timestamp"].max()
            ),
            "Validation_Origin_Start": str(
                data.loc[validation_mask, "timestamp"].min()
            ),
            "Validation_Origin_End": str(
                data.loc[validation_mask, "timestamp"].max()
            ),
            "Validation_Target_Start": str(
                data.loc[validation_mask, "next_timestamp"].min()
            ),
            "Validation_Target_End": str(
                data.loc[validation_mask, "next_timestamp"].max()
            ),
            "Train_Rows": int(train_mask.sum()),
            "Validation_Rows": int(validation_mask.sum()),
            "Train_Accident_Positives": int(
                y_accident_train.sum()
            ),
            "Validation_Accident_Positives": int(
                y_accident_val.sum()
            ),
            "Locked_Test_Boundary": str(locked_test_boundary),
        }
        
        fold_rows.append(fold_summary)
        
        for factor in WEIGHT_FACTORS:
            model = make_random_forest(
                numeric,
                categorical,
            )
            
            weights = class_sample_weights(
                y_congestion_train,
                factor,
            )
            
            fit_model(
                model,
                X_train,
                y_congestion_train,
                weights,
            )
            
            experiment = f"RF_HS_weight_{factor:.2f}"
            
            policies = ["argmax"]
            
            if factor == 1.0:
                policies = list(CONGESTION_POLICIES)
            
            for policy_name in policies:
                metrics, class_rows, matrix_rows = congestion_metrics(
                    fold,
                    experiment,
                    policy_name,
                    model,
                    X_val,
                    y_congestion_val,
                )
                
                congestion_rows.append(metrics)
                per_class_rows.extend(class_rows)
                confusion_rows.extend(matrix_rows)
        
        for c_value in SVM_C_VALUES:
            model = make_svm(
                numeric,
                categorical,
                c_value,
            )
            
            fit_model(
                model,
                X_train,
                y_accident_train,
            )
            
            experiment = f"LinearSVC_C_{c_value:g}"
            
            metrics, class_rows, matrix_rows = accident_metrics(
                fold,
                experiment,
                model,
                X_val,
                y_accident_val,
            )
            
            accident_rows.append(metrics)
            per_class_rows.extend(class_rows)
            confusion_rows.extend(matrix_rows)
        
        for scale_factor in XGBOOST_SCALE_FACTORS:
            model, effective_scale_weight = make_xgboost(
                numeric,
                categorical,
                y_accident_train,
                scale_factor,
            )
            
            fit_model(
                model,
                X_train,
                y_accident_train,
            )
            
            experiment = f"XGBoost_scale_factor_{scale_factor:.2f}"
            
            metrics, class_rows, matrix_rows = accident_metrics(
                fold,
                experiment,
                model,
                X_val,
                y_accident_val,
            )
            
            metrics["Scale_Pos_Weight"] = effective_scale_weight
            
            accident_rows.append(metrics)
            per_class_rows.extend(class_rows)
            confusion_rows.extend(matrix_rows)
    
    congestion = pd.DataFrame(congestion_rows)
    accident = pd.DataFrame(accident_rows)
    class_report = pd.DataFrame(per_class_rows)
    confusion = pd.DataFrame(confusion_rows)
    
    congestion_stability = congestion.groupby(
        ["Experiment", "Decision_Policy"],
        as_index=False,
    ).agg(
        Mean_Macro_F1=("Macro_F1", "mean"),
        Std_Macro_F1=("Macro_F1", "std"),
        Min_Macro_F1=("Macro_F1", "min"),
        Max_Macro_F1=("Macro_F1", "max"),
        Folds=("Fold", "nunique"),
    )
    
    accident_stability = accident.groupby(
        ["Experiment"],
        as_index=False,
    ).agg(
        Mean_ROC_AUC=("ROC_AUC", "mean"),
        Std_ROC_AUC=("ROC_AUC", "std"),
        Mean_PR_AUC=("PR_AUC_Average_Precision", "mean"),
        Std_PR_AUC=("PR_AUC_Average_Precision", "std"),
        Min_ROC_AUC=("ROC_AUC", "min"),
        Max_ROC_AUC=("ROC_AUC", "max"),
        Folds=("Fold", "nunique"),
    )
    
    selected_congestion = congestion_stability.sort_values(
        ["Mean_Macro_F1", "Std_Macro_F1"],
        ascending=[False, True],
    ).iloc[0].to_dict()
    
    selected_accident = accident_stability.sort_values(
        ["Mean_ROC_AUC", "Mean_PR_AUC", "Std_ROC_AUC"],
        ascending=[False, False, True],
    ).iloc[0].to_dict()
    
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    
    fold_summary = pd.DataFrame(fold_rows)
    
    fold_summary.to_csv(
        RUN_DIR / "fold_summary.csv",
        index=False,
    )
    
    congestion.to_csv(
        RUN_DIR / "congestion_fold_metrics.csv",
        index=False,
    )
    
    accident.to_csv(
        RUN_DIR / "accident_fold_metrics.csv",
        index=False,
    )
    
    class_report.to_csv(
        RUN_DIR / "per_class_validation_metrics.csv",
        index=False,
    )
    
    confusion.to_csv(
        RUN_DIR / "validation_confusion_matrices.csv",
        index=False,
    )
    
    congestion_stability.to_csv(
        RUN_DIR / "congestion_fold_stability.csv",
        index=False,
    )
    
    accident_stability.to_csv(
        RUN_DIR / "accident_fold_stability.csv",
        index=False,
    )
    
    config = {
        "locked_test_boundary": str(locked_test_boundary),
        "saved_train_boundary": str(saved_train_boundary),
        "test_rows_scored": 0,
        "event_proximity_included": False,
        "feature_preprocessing": (
            "numeric median imputer, categorical constant imputer and one-hot "
            "encoder, and SVM scaler are fitted within each fold pipeline"
        ),
        "congestion_extra_sample_weight_factors": WEIGHT_FACTORS,
        "congestion_score_policies": CONGESTION_POLICIES,
        "svm_c_values": SVM_C_VALUES,
        "xgboost_scale_pos_weight_multipliers": XGBOOST_SCALE_FACTORS,
        "selected_congestion_validation_configuration": selected_congestion,
        "selected_accident_validation_configuration": selected_accident,
        "final_test_used_for_selection_or_tuning": False,
    }
    
    config_text = json.dumps(
        config,
        indent=2,
        default=str,
    )
    
    (RUN_DIR / "experiment_config.json").write_text(
        config_text,
        encoding="utf-8",
    )
    
    print(
        "Validation-only experiment configuration:\n",
        config_text,
    )
    
    print("Experiment reports:", RUN_DIR)


if __name__ == "__main__":
    run_controlled_experiments()
