# Model Card: Linear Support Vector Machine

## Run and purpose
- Run: flowcast_repro_v2
- Task: Congestion classification
- Selection: Candidate; Random Forest selected.

## Saved artifact
C:\FlowCast_Models\flowcast_repro_v2\congestion_svm.pkl

## Inputs and preprocessing
The 70-column feature list is saved in C:\FlowCast_Models\flowcast_repro_v2\model_features.pkl and is authoritative for names and order. Training-fitted median imputation and StandardScaler; balanced classes. Missing inputs are handled by the saved training-fitted preprocessing; they are not filled with zero at inference.

## Configuration
C=1; class_weight=balanced; max_iter=3000; random_state=42

## Validation results
Validation: accuracy 0.8402; precision 0.7120; recall 0.7132; Macro-F1 0.7110; ROC-AUC unavailable.
These validation metrics support comparison/selection; they are not test metrics.

## Final test results
Final-test metrics unavailable in saved reports.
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
