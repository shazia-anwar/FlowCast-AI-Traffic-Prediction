import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "flowcast_processed_data.csv"
MODEL_DIR = Path(r"C:\FlowCast_Models")
REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

def load_data():
    print("Loading processed data...")
    
    data = pd.read_csv(DATA_PATH)
    
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    
    data = data.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)
    
    grouped = data.groupby("road_id", sort=False)
    
    data["next_timestamp"] = grouped["timestamp"].shift(-1)
    
    data["target_volume"] = grouped["traffic_volume"].shift(-1)
    
    data["target_congestion"] = grouped["congestion_level"].shift(-1)
    
    data["target_accident"] = (
        grouped["accident_count"].shift(-1) > 0
    ).astype(float)
    
    valid_next_window = (
        data["next_timestamp"]
        == data["timestamp"] + pd.Timedelta(minutes=30)
    )
    
    data = data[valid_next_window].copy()
    
    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )
    
    print("Data loaded:", data.shape)
    
    return data

def prepare_data(data):
    print("\nPreparing test data...")
    
    features = joblib.load(
        MODEL_DIR / "model_features.pkl"
    )
    
    target_columns = [
        "target_volume",
        "target_congestion",
        "target_accident"
    ]
    
    feature_data = data.drop(
        columns=target_columns + ["timestamp", "next_timestamp"],
        errors="ignore"
    )
    
    feature_data = pd.get_dummies(
        feature_data,
        dtype=int
    )
    
    X = feature_data.reindex(
        columns=features,
        fill_value=0
    )
    
    valid_rows = (
        X.notna().all(axis=1)
        & data[target_columns].notna().all(axis=1)
    )
    
    X = X.loc[valid_rows]
    data = data.loc[valid_rows]
    
    timestamps = sorted(data["timestamp"].unique())
    
    train_end = int(len(timestamps) * 0.70)
    validation_end = int(len(timestamps) * 0.85)
    
    train_time = timestamps[train_end - 1]
    validation_time = timestamps[validation_end - 1]
    
    test_mask = data["timestamp"] > validation_time
    
    X_test = X.loc[test_mask]
    test_data = data.loc[test_mask]
    
    print("Training rows:", (data["timestamp"] <= train_time).sum())
    print(
        "Validation rows:",
        (
            (data["timestamp"] > train_time)
            & (data["timestamp"] <= validation_time)
        ).sum()
    )
    print("Testing rows:", len(test_data))
    
    return X_test, test_data

def evaluate_volume(X_test, test_data, results):
    print("\n========== VOLUME EVALUATION ==========")
    
    model = joblib.load(
        MODEL_DIR / "volume_best_model.pkl"
    )
    
    actual = test_data["target_volume"]
    predicted = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    r2 = r2_score(actual, predicted)
    
    results.append({
        "Task": "Traffic Volume",
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
        "R2": r2
    })
    
    print("RMSE:", round(rmse, 2))
    print("MAE:", round(mae, 2))
    print("MAPE:", round(mape, 2), "%")
    print("R2 Score:", round(r2, 4))

def get_model_scores(model, X_test):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)
        
        if probabilities.shape[1] == 2:
            return probabilities[:, 1]
        
        return probabilities
    
    return model.decision_function(X_test)

def evaluate_classification( X_test, test_data, results, target, model_name, task_name ):
    print("\n==========", task_name.upper(), "EVALUATION ==========")
    
    model = joblib.load(
        MODEL_DIR / model_name
    )
    
    if task_name == "Congestion":
        print("Model classes:", model.classes_)
        print("Test data labels:")
        print(test_data[target].value_counts(dropna=False))
    
    if task_name == "Congestion":
        actual = test_data[target].astype(str)
    else:
        actual = test_data[target].astype(int)
    
    scores = get_model_scores(model, X_test)
    
    if task_name == "Accident Risk":
        threshold_path = MODEL_DIR / "accident_best_threshold.pkl"
        
        threshold = joblib.load(threshold_path)
        
        predicted = (scores >= threshold).astype(int)
        
        print("Saved prediction threshold:", round(threshold, 6))
        
        auc = roc_auc_score(actual, scores)
        
        average = "binary"
    
    else:
        predicted = model.predict(X_test)
        
        auc = roc_auc_score(
            actual,
            scores,
            multi_class="ovr",
            average="macro",
            labels=model.classes_
        )
        
        average = "macro"
    
    accuracy = accuracy_score(actual, predicted)
    
    precision = precision_score(
        actual,
        predicted,
        average=average,
        zero_division=0
    )
    
    recall = recall_score(
        actual,
        predicted,
        average=average,
        zero_division=0
    )
    
    f1 = f1_score(
        actual,
        predicted,
        average=average,
        zero_division=0
    )
    
    results.append({
        "Task": task_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })
    
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))
    
    matrix = confusion_matrix(actual, predicted)
    
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix
    )
    
    display.plot(cmap="Blues", xticks_rotation=45)
    
    plt.title(task_name + " Confusion Matrix")
    plt.tight_layout()
    
    file_name = task_name.lower().replace(" ", "_")
    
    plt.savefig(
        FIGURE_DIR / (file_name + "_confusion_matrix.png")
    )
    
    plt.close()

def check_accident_data(data):
    print("\n========== ACCIDENT DATA CHECK ==========")
    
    print("\nAccident count distribution:")
    print(data["accident_count"].value_counts().sort_index())
    
    print("\nNext window accident distribution:")
    print(data["target_accident"].value_counts())
    
    print("\nAccident percentage:")
    
    print(
        round(data["target_accident"].mean() * 100, 2),
        "%"
    )

def main():
    data = load_data()
    
    check_accident_data(data)
    
    X_test, test_data = prepare_data(data)
    
    results = []
    
    evaluate_volume(
        X_test,
        test_data,
        results
    )
    
    evaluate_classification(
        X_test,
        test_data,
        results,
        "target_congestion",
        "congestion_best_model.pkl",
        "Congestion"
    )
    
    evaluate_classification(
        X_test,
        test_data,
        results,
        "target_accident",
        "accident_best_model.pkl",
        "Accident Risk"
    )
    
    results_df = pd.DataFrame(results)
    
    results_df.to_csv(
        REPORT_DIR / "evaluation_results.csv",
        index=False
    )
    
    print("\n========== FINAL EVALUATION RESULTS ==========")
    
    print(results_df.to_string(index=False))
    
    print("\nEvaluation results saved successfully!")
    print("Report: reports/evaluation_results.csv")
    print("Confusion matrices saved in: reports/figures/")

if __name__ == "__main__":
    main()
