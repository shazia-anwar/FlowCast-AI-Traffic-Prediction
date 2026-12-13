# Model Card: XGBoost Regressor

## Run and purpose
- Run: flowcast_repro_v2
- Task: Traffic volume
- Selection: Selected best classical model.

## Saved artifact
C:\FlowCast_Models\flowcast_repro_v2\volume_xgboost.pkl; C:\FlowCast_Models\flowcast_repro_v2\volume_best_model.pkl

## Inputs and preprocessing
The 70-column feature list is saved in C:\FlowCast_Models\flowcast_repro_v2\model_features.pkl and is authoritative for names and order. Training-fitted median imputation. Missing inputs are handled by the saved training-fitted preprocessing; they are not filled with zero at inference.

## Configuration
n_estimators=300; max_depth=7; learning_rate=0.05; subsample=0.8; colsample_bytree=0.8; objective=reg:squarederror; n_jobs=-1; random_state=42

## Validation results
Validation: RMSE 58.3988; MAE 40.1797; MAPE 9.7432%; R² 0.9559.
These validation metrics support comparison/selection; they are not test metrics.

## Final test results
Test: RMSE 60.9396; MAE 41.4996; MAPE 9.9135%; R² 0.9559; 19,336 rows/1,088 timestamps.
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
