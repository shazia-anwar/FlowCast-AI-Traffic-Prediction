import numpy as np
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import set_random_seed

from ml_models import (
    MODEL_DIR,
    RUN_DIR,
    get_sequence_eligible_keys,
    load_data as load_model_data,
    prepare_data,
    split_data
)

SEQUENCE_LENGTH = 12

def build_model(input_shape):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    
    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )
    
    return model

def create_sequences(data, scaled_features, train_end, validation_end, test_keys):
    eligible = get_sequence_eligible_keys(data, SEQUENCE_LENGTH)
    
    eligible_keys = set(
        zip(eligible["road_id"], eligible["timestamp"])
    )
    
    test_keys_set = set(
        zip(test_keys["road_id"], test_keys["timestamp"])
    )
    
    sequences = {
        "train": ([], [], []),
        "validation": ([], [], []),
        "test": ([], [], [])
    }
    
    sorted_data = data.sort_values(
        ["road_id", "timestamp"]
    )
    
    for road_id, group in sorted_data.groupby("road_id", sort=False):
        row_indexes = group.index.to_list()
        timestamps = group["timestamp"].to_list()
        
        for end in range(SEQUENCE_LENGTH - 1, len(group)):
            current_time = timestamps[end]
            key = (road_id, current_time)
            
            if key not in eligible_keys:
                continue
            
            start = end - SEQUENCE_LENGTH + 1
            indexes = row_indexes[start:end + 1]
            
            sequence = scaled_features[indexes]
            row = data.loc[row_indexes[end]]
            
            if current_time <= train_end:
                split = "train"
            
            elif current_time <= validation_end:
                split = "validation"
            
            elif key in test_keys_set:
                split = "test"
            
            else:
                continue
            
            X, y, keys = sequences[split]
            
            X.append(sequence)
            y.append(float(row["target_volume"]))
            
            keys.append((
                road_id,
                current_time,
                row["next_timestamp"]
            ))
    
    result = {}
    
    for name, values in sequences.items():
        result[name] = (
            np.asarray(values[0], dtype=np.float32),
            np.asarray(values[1], dtype=np.float32),
            pd.DataFrame(
                values[2],
                columns=[
                    "road_id",
                    "timestamp",
                    "target_timestamp"
                ]
            )
        )
    
    return result

def main():
    model_path = MODEL_DIR / "volume_lstm_model.keras"
    evaluation_path = RUN_DIR / "lstm_evaluation_results.csv"
    
    if model_path.exists() or evaluation_path.exists():
        raise FileExistsError(
            "LSTM outputs already exist for this run. "
            "Choose a new RUN_ID before rerunning."
        )
    
    set_random_seed(42)
    
    try:
        from tensorflow.config.experimental import enable_op_determinism
        enable_op_determinism()
    except (ImportError, RuntimeError):
        pass
    
    source_data = load_model_data()
    data, features = prepare_data(source_data)
    
    timestamps = sorted(data["timestamp"].unique())
    
    train_end = timestamps[int(len(timestamps) * 0.70) - 1]
    validation_end = timestamps[int(len(timestamps) * 0.85) - 1]
    
    data = data.reset_index(drop=True)
    features = features.reset_index(drop=True)
    
    train_mask = data["timestamp"] <= train_end
    
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )
    
    imputer.fit(features.loc[train_mask])
    
    imputed_features = imputer.transform(features)
    
    scaler = StandardScaler()
    scaler.fit(imputed_features[train_mask.to_numpy()])
    
    scaled_features = scaler.transform(
        imputed_features
    ).astype(np.float32)
    
    joblib.dump(
        imputer,
        MODEL_DIR / "lstm_imputer.pkl",
        compress=3
    )
    
    joblib.dump(
        scaler,
        MODEL_DIR / "lstm_scaler.pkl",
        compress=3
    )
    
    test_keys = pd.read_csv(
        RUN_DIR / "volume_test_keys.csv"
    )
    
    test_keys["timestamp"] = pd.to_datetime(
        test_keys["timestamp"]
    )
    
    test_keys["target_timestamp"] = (
        test_keys["timestamp"]
        + pd.Timedelta(minutes=30)
    )
    
    sequences = create_sequences(
        data,
        scaled_features,
        train_end,
        validation_end,
        test_keys
    )
    
    X_train, y_train, _ = sequences["train"]
    X_val, y_val, _ = sequences["validation"]
    X_test, y_test, test_metadata = sequences["test"]
    
    if len(X_test) != len(test_keys):
        raise ValueError(
            "LSTM test sequence keys do not match "
            "the classical eligible test keys."
        )
    
    if (
        len(X_train) == 0
        or len(X_val) == 0
        or len(X_test) == 0
    ):
        raise ValueError(
            "A chronological LSTM split has no eligible sequences."
        )
    
    print("Sequence counts:", {
        "train": len(X_train),
        "validation": len(X_val),
        "test": len(X_test)
    })
    
    print("Train end:", train_end)
    print("Validation end:", validation_end)
    print(
        "Test timestamps:",
        test_metadata["timestamp"].nunique()
    )
    
    model = build_model((
        X_train.shape[1],
        X_train.shape[2]
    ))
    
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            patience=3,
            factor=0.5
        )
    ]
    
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=256,
        callbacks=callbacks,
        verbose=1,
        shuffle=False
    )
    
    predictions = model.predict(
        X_test,
        verbose=0
    ).ravel()
    
    metrics = {
        "Task": "LSTM Traffic Volume",
        "RMSE": float(
            np.sqrt(mean_squared_error(y_test, predictions))
        ),
        "MAE": float(
            mean_absolute_error(y_test, predictions)
        ),
        "MAPE": float(
            mean_absolute_percentage_error(
                y_test, predictions
            ) * 100
        ),
        "R2": float(
            r2_score(y_test, predictions)
        ),
        "Test_Rows": len(y_test),
        "Test_Timestamps": test_metadata["timestamp"].nunique()
    }
    
    model.save(model_path)
    
    pd.DataFrame([metrics]).to_csv(
        evaluation_path,
        index=False
    )
    
    test_metadata["actual_volume"] = y_test
    test_metadata["predicted_volume"] = predictions
    
    test_metadata.to_csv(
        RUN_DIR / "lstm_volume_test_predictions.csv",
        index=False
    )
    
    print(pd.DataFrame([metrics]).to_string(index=False))
    print("LSTM artifacts:", MODEL_DIR)

if __name__ == "__main__":
    main()
