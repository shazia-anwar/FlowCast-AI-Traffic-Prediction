# Model Card: Random Forest Classifier

## Run and purpose
- Run: flowcast_repro_v2
- Task: Congestion classification
- Selection: Selected model.

## Saved artifact
C:\FlowCast_Models\flowcast_repro_v2\congestion_random_forest.pkl; C:\FlowCast_Models\flowcast_repro_v2\congestion_best_model.pkl

## Inputs and preprocessing
The 70-column feature list is saved in C:\FlowCast_Models\flowcast_repro_v2\model_features.pkl and is authoritative for names and order. Training-fitted median imputation; balanced_subsample class weights. Missing inputs are handled by the saved training-fitted preprocessing; they are not filled with zero at inference.

## Configuration
n_estimators=150; max_depth=18; min_samples_leaf=3; class_weight=balanced_subsample; n_jobs=-1; random_state=42

## Validation results
Validation: accuracy 0.8611; precision 0.7365; recall 0.7665; Macro-F1 0.7504; ROC-AUC 0.9698.
These validation metrics support comparison/selection; they are not test metrics.

## Final test results
Test: accuracy 0.8633; precision 0.7465; recall 0.7741; Macro-F1 0.7594; ROC-AUC 0.9703; 25,820 rows/1,088 timestamps.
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
