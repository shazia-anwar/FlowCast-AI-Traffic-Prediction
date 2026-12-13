# FlowCast Final Technical Report

## Basis and run

This report uses the saved flowcast_repro_v2 outputs. It does not claim later source changes were evaluated. The original docs/FlowCast_PRD.docx and docs/FlowCast_Data_Dictionary.docx remain authoritative.

The six-stage pipeline completed once with exit code 0 using Python 3.11.5 at C:\FlowCast_Environments\flowcast_py311\Scripts\python.exe. Reports are in reports/runs/flowcast_repro_v2/ and model artifacts in C:\FlowCast_Models\flowcast_repro_v2\.

## Architecture and dataset

Pipeline order: ingestion, cleaning, feature engineering, classical model training, LSTM training, evaluation. The dashboard uses a separate Python 3.12.6 environment and remains configured for Priority 1 outputs. Five dashboard-required Priority 1 artifacts loaded in a read-only check without prediction. A separate one-row Priority 1 XGBoost prediction succeeded under Python 3.11.5 with a serialization-version warning. Full visual dashboard acceptance is not verified.

Inputs are traffic sensor, weather, and calendar datasets for 25 road segments from January 1 through May 31, 2025. The processed dataset has 176,701 rows. Saved processing counts are 2,471 rejected traffic records and 1,767 duplicate traffic rows removed; these are distinct counts and are not summed. Evaluation eligibility: 176,701 candidates; 172,291 valid next-window targets; 4,410 excluded because no valid next half-hour window existed; zero missing next-window targets; 1,175 rows retained with missing features for training-fitted imputation. LSTM sequence evaluation excluded 41,959 sequences due to insufficient history or gaps.

## Methodology and split evidence

Evaluation is chronological. Reported boundaries: train end 2025-04-16 15:30; validation end 2025-05-09 07:00; test origins 2025-05-09 07:30 through 2025-05-31 23:00. The main pipeline purges samples unless origin and next_timestamp remain within the same partition. Saved Pipelines fit imputers and scalers on training data. Candidate selection and threshold selection use validation, not test. Classical volume and LSTM use 19,336 common eligible test rows across 1,088 timestamps; test-key mismatches are zero. Priority 2 controlled experiment validation results are separate and are not substituted here.

## Actual v2 evaluation results

### Traffic volume

| Model | RMSE | MAE | MAPE | R² | Rows | Timestamps |
|---|---:|---:|---:|---:|---:|---:|
| Selected classical XGBoost | 60.9396 | 41.4996 | 9.9135% | 0.9559 | 19,336 | 1,088 |
| LSTM | 59.9459 | 40.4844 | 9.6321% | 0.9574 | 19,336 | 1,088 |

The PRD volume MAPE target ≤12% is met. LSTM RMSE is lower than the selected classical model on common keys.

### Congestion

| Accuracy | Precision | Recall | Macro-F1 | ROC-AUC | Rows | Timestamps |
|---:|---:|---:|---:|---:|---:|---:|
| 0.8633 | 0.7465 | 0.7741 | 0.7594 | 0.9703 | 25,820 | 1,088 |

Four classes were retained. PRD Macro-F1 ≥0.80 is unmet. Per-class test metrics and selected-model confusion matrix are unavailable in the saved evaluation CSV.

### Accident risk

| Accuracy | Precision | Recall | F1 | ROC-AUC | Threshold | Rows | Timestamps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9390 | 0.0325 | 0.1847 | 0.0552 | 0.6415 | 0.4525546090 | 25,820 | 1,088 |

PRD ROC-AUC ≥0.75 is unmet. Positive-class precision and F1 are low. Main-pipeline PR-AUC and test confusion matrix are unavailable in saved evaluation reports.

### Priority 1 replay

baseline_artifact_replay.csv gives a separate replay on v2 eligible keys: volume RMSE 62.3666, MAE 42.2205, MAPE 9.9911%, R² 0.9538; congestion Macro-F1 0.7592 and ROC-AUC 0.9703; accident F1 0.0519 and ROC-AUC 0.6385. This is not the v2 model scoreboard.

## PRD status

| Area | Status | Evidence |
|---|---|---|
| Documented data ingestion | Complete for this run | All three inputs processed in successful pipeline. |
| Cleaning, missing values, outlier handling | Partial | Processing is evidenced; complete per-field cap/remove policy is not. |
| Volume features and evaluation | Complete for v2 task | Saved artifacts and common-key test metrics. |
| Speed lag/rolling statistics | Not verified in v2 | Source changes occurred after v2; not evaluated. |
| Classical volume models and LSTM | Complete for evaluated task | Test reports exist; LSTM RMSE lower on common keys. |
| Four-class congestion | Partial | Macro-F1 0.7594 below 0.80. |
| Accident risk | Partial | ROC-AUC 0.6415 below 0.75; low positive-class precision/F1. |
| Average-speed forecasting | Not verified | No v2 speed model/evaluation output. |
| Travel-time regression/forecasting | Not verified | No v2 evaluation; required derivation/performance not established. |
| Horizons 1–4 | Not verified | No v2 artifacts/metrics; subsequent source changes not run. |
| Confidence/probabilities | Partial | Scores/threshold exist; calibration not established. |
| Model persistence | Complete for saved v2 artifacts | Files and reports exist; compatibility checks were limited. |
| Nine dashboard views | Partial | Views/tests exist; full visual/performance acceptance unverified. |
| Upload and report user flows | Partial | Full end-to-end acceptance not evidenced by this run. |
| One-command reproducibility | Complete for one run; repeatability partial | One successful run; clean repeat/cross-machine not established. |
| Runtime and memory targets | Not verified | ≤30 seconds and ≤16 GB were not measured. |
| Model cards and technical report | Complete for this documentation scope | This report and 12 v2 cards; historical runs not covered. |
| From-scratch linear regression/gradient descent | Missing | Not evidenced in reviewed implementation. |

Not verified means the inspected v2 evidence does not establish the requirement, not that related code cannot exist.

## Limitations and pending work

Congestion Macro-F1 and accident ROC-AUC remain below PRD thresholds. Speed, travel-time, and horizons 1–4 lack evaluated results. Post-v2 speed feature work needs a separate approved run. Calibration, main accident PR-AUC/confusion reporting, dashboard visual acceptance, upload/report flow acceptance, runtime/resource measurements, and clean cross-machine repeatability remain incomplete or unverified. The XGBoost smoke test warning means one-row success does not establish broad serialization compatibility.

## Evidence files

reports/runs/flowcast_repro_v2/evaluation_results.csv; lstm_evaluation_results.csv; model_scoreboard.csv; eligibility_summary.csv; evaluation_eligibility.csv; baseline_artifact_replay.csv. Model evidence includes C:\FlowCast_Models\flowcast_repro_v2\model_features.pkl, volume_best_model.pkl, congestion_best_model.pkl, accident_best_model.pkl, and volume_lstm_model.keras. CSV files retain full metric precision; values above are rounded.
