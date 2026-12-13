import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "flowcast_processed_data.csv"
MODEL_DIR = Path(r"C:\FlowCast_Models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 12

def load_data():
    print("Loading processed data...")
    
    data = pd.read_csv(DATA_PATH)
    
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    
    data = data.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)
    
    return data

def prepare_data(data):
    print("\nPreparing LSTM data...")
    
    data["next_timestamp"] = data.groupby("road_id")["timestamp"].shift(-1)
    
    data["target_volume"] = data.groupby("road_id")["traffic_volume"].shift(-1)
    
    data = data[
        (data["next_timestamp"] - data["timestamp"]) == pd.Timedelta(minutes=30)
    ].copy()
    
    data = data.dropna(subset=["target_volume"]).reset_index(drop=True)
    
    numeric_features = [
        "latitude",
        "longitude",
        "traffic_volume",
        "vehicle_count",
        "avg_speed",
        "occupancy",
        "travel_time",
        "accident_count",
        "signal_timing",
        "road_capacity",
        "hour",
        "day_of_week",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "is_peak_hour",
        "volume_capacity_ratio",
        "capacity_headroom",
        "volume_lag_1",
        "volume_lag_2",
        "volume_lag_48",
        "volume_rolling_mean_4",
        "volume_rolling_mean_8",
        "volume_rolling_std_4",
        "volume_rolling_std_8",
        "temperature",
        "rainfall",
        "visibility",
        "rain_flag",
        "low_visibility_flag",
        "holiday_peak",
        "event_proximity"
    ]
    
    numeric_features = [
        col for col in numeric_features if col in data.columns
    ]
    
    categorical_features = [
        col for col in ["road_id", "weather_condition", "temperature_band"]
        if col in data.columns
    ]
    
    features = data[numeric_features].copy()
    
    if categorical_features:
        categories = pd.get_dummies(
            data[categorical_features].astype(str),
            columns=categorical_features,
            dtype=int
        )
        
        features = pd.concat([features, categories], axis=1)
    
    features = features.replace([np.inf, -np.inf], np.nan)
    
    valid_rows = features.notna().all(axis=1) & data["target_volume"].notna()
    
    data = data.loc[valid_rows].reset_index(drop=True)
    features = features.loc[valid_rows].reset_index(drop=True)
    
    print("Records available:", len(data))
    print("Total features:", features.shape[1])
    
    return data, features

def create_sequences(data, features, scaler, train_end, val_end):
    print("\nCreating traffic sequences...")
    
    scaled_features = scaler.transform(features)
    
    X_train = []
    y_train = []
    
    X_val = []
    y_val = []
    
    X_test = []
    y_test = []
    
    for road_id, group in data.groupby("road_id"):
        indexes = group.index.tolist()
        
        for i in range(SEQUENCE_LENGTH - 1, len(indexes)):
            current_index = indexes[i]
            
            start_index = i - SEQUENCE_LENGTH + 1
            
            sequence_indexes = indexes[start_index:i + 1]
            
            sequence = scaled_features[sequence_indexes]
            
            target = data.loc[current_index, "target_volume"]
            
            current_time = data.loc[current_index, "timestamp"]
            
            if current_time <= train_end:
                X_train.append(sequence)
                y_train.append(target)
            
            elif current_time <= val_end:
                X_val.append(sequence)
                y_val.append(target)
            
            else:
                X_test.append(sequence)
                y_test.append(target)
    
    return (
        np.array(X_train, dtype=np.float32),
        np.array(y_train, dtype=np.float32),
        np.array(X_val, dtype=np.float32),
        np.array(y_val, dtype=np.float32),
        np.array(X_test, dtype=np.float32),
        np.array(y_test, dtype=np.float32)
    )

def build_model(input_shape):
    model = Sequential()
    
    model.add(
        LSTM(64, input_shape=input_shape, return_sequences=True)
    )
    
    model.add(Dropout(0.2))
    
    model.add(LSTM(32))
    
    model.add(Dropout(0.2))
    
    model.add(Dense(16, activation="relu"))
    
    model.add(Dense(1))
    
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )
    
    return model

def main():
    data = load_data()
    
    data, features = prepare_data(data)
    
    timestamps = np.sort(data["timestamp"].unique())
    
    train_end = timestamps[int(len(timestamps) * 0.70) - 1]
    
    val_end = timestamps[int(len(timestamps) * 0.85) - 1]
    
    print("\n========== TIME-BASED SPLIT ==========")
    
    print("Training ends:", train_end)
    print("Validation ends:", val_end)
    print("Testing ends:", timestamps[-1])
    
    train_mask = data["timestamp"] <= train_end
    
    scaler = StandardScaler()
    
    scaler.fit(features.loc[train_mask])
    
    joblib.dump(
        scaler,
        MODEL_DIR / "lstm_scaler.pkl"
    )
    
    ( X_train, y_train, X_val, y_val, X_test, y_test) = create_sequences(
        data,
        features,
        scaler,
        train_end,
        val_end
    )
    
    print("\nSequence shapes:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)
    
    print("\n========== LSTM TRAINING ==========")
    
    model = build_model(
        (X_train.shape[1], X_train.shape[2])
    )
    
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        patience=3,
        factor=0.5
    )
    
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=256,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    predictions = model.predict(X_test).flatten()
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    mae = mean_absolute_error(y_test, predictions)
    
    mape = np.mean(
        np.abs((y_test - predictions) / np.maximum(np.abs(y_test), 1e-8))
    ) * 100
    
    r2 = r2_score(y_test, predictions)
    
    print("\n========== LSTM TEST RESULTS ==========")
    
    print("RMSE:", round(rmse, 2))
    print("MAE:", round(mae, 2))
    print("MAPE:", round(mape, 2))
    print("R2 Score:", round(r2, 4))
    
    model.save(
        MODEL_DIR / "volume_lstm_model.keras"
    )
    
    print("\nLSTM model saved successfully.")
    print("Model folder:", MODEL_DIR)

if __name__ == "__main__":
    main()
