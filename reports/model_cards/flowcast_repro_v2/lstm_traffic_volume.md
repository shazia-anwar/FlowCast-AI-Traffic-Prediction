# Model Card: LSTM neural network

## Run and purpose
- Run: flowcast_repro_v2
- Task: Traffic volume
- Selection: Trained volume deep-learning model.

## Saved artifact
C:\FlowCast_Models\flowcast_repro_v2\volume_lstm_model.keras; C:\FlowCast_Models\flowcast_repro_v2\lstm_imputer.pkl; C:\FlowCast_Models\flowcast_repro_v2\lstm_scaler.pkl

## Inputs and preprocessing
The 70-column feature list is saved in C:\FlowCast_Models\flowcast_repro_v2\model_features.pkl and is authoritative for names and order. Saved companion imputer and scaler; preprocessing fitted on training data. Missing inputs are handled by the saved training-fitted preprocessing; they are not filled with zero at inference.

## Configuration
LSTM(64, return_sequences=True), Dropout(0.2), LSTM(32), Dropout(0.2), Dense(16,relu), Dense(1); Adam/MSE; batch 256; up to 30 epochs; early stopping patience 5; LR reduction patience 3/factor .5. Actual epochs unavailable.

## Validation results
Validation metrics unavailable in saved scoreboard.
These validation metrics support comparison/selection; they are not test metrics.

## Final test results
Test: RMSE 59.9459; MAE 40.4844; MAPE 9.6321%; R² 0.9574; 19,336 common rows/1,088 timestamps; beats classical RMSE on these rows.
Unreported candidate test metrics are unavailable in saved v2 reports and are not inferred.

## Evaluation design and limits
- Chronological partitions; main-pipeline purging keeps each origin and its next-window target in the same partition.
- Volume classical and LSTM use 19,336 common test rows/1,088 timestamps. Selected classifiers use 25,820 rows/1,088 timestamps.
- Test data were not used for selection or threshold tuning.
- Historical Northline Corridor results do not establish live-feed or other-corridor performance.
- Calibration and model-specific importance are not established by these evaluation files.
- Evidence: reports/runs/flowcast_repro_v2/evaluation_results.csv, lstm_evaluation_results.csv, model_scoreboard.csv, eligibility_summary.csv, evaluation_eligibility.csv.

## PRD status
Volume MAPE and LSTM-versus-classical RMSE criteria are met. Congestion Macro-F1 and accident ROC-AUC targets remain unmet. Speed, travel-time, and multi-horizon results are unavailable for this run.
