# Model Card: Linear Support Vector Machine

## Run and purpose
- Run: flowcast_repro_v2
- Task: Accident risk
- Selection: Selected model; threshold selected using validation.

## Saved artifact
C:\FlowCast_Models\flowcast_repro_v2\accident_svm.pkl; C:\FlowCast_Models\flowcast_repro_v2\accident_best_model.pkl; C:\FlowCast_Models\flowcast_repro_v2\accident_best_threshold.pkl

## Inputs and preprocessing
The 70-column feature list is saved in C:\FlowCast_Models\flowcast_repro_v2\model_features.pkl and is authoritative for names and order. Training-fitted median imputation and StandardScaler; balanced classes. Missing inputs are handled by the saved training-fitted preprocessing; they are not filled with zero at inference.

## Configuration
C=1; class_weight=balanced; max_iter=3000; random_state=42; threshold=0.4525546090

## Validation results
Validation: accuracy 0.9479; precision 0.0248; recall 0.1250; F1 0.0414; ROC-AUC 0.5710; threshold 0.4526.
These validation metrics support comparison/selection; they are not test metrics.

## Final test results
Test: accuracy 0.9390; precision 0.0325; recall 0.1847; F1 0.0552; ROC-AUC 0.6415; threshold 0.4525546090; 25,820 rows/1,088 timestamps.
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
