# Final Report — Steel Energy Consumption

## Executive summary

This project predicts `Usage_kWh` from timestamp-derived operating context, reactive power and power-factor measurements, and load type. The best baseline by 5-fold cross-validation is **Random Forest Regressor**. The production artifact is `model.joblib`; it accepts raw form inputs and includes the fitted feature-engineering and preprocessing pipeline.

## Evaluation

The held-out test set is 20% of the data (`random_state=42`). PCA and baseline variants use the same split.

| Model version | RMSE (kWh) | R-squared | Feature count | Inference time (ms/row) |
|---|---:|---:|---:|---:|
| Best baseline | 0.769 | 0.9995 | 21 | 0.21851 |
| PCA (3 components) | 10.631 | 0.9006 | 3 | 0.13701 |
| PCA (95% variance) | 4.370 | 0.9832 | 11 | 0.16679 |

### Baseline model selection

Selected using the lowest mean RMSE across five folds on the training set. Full four-model results and test MAE are in `training_metrics.json` and `reports/dimensionality_reduction_report.md`.

## Recommendation

Use the best cross-validated baseline as the production model unless the measured PCA accuracy and device resource budget justify a compressed alternative. Treat predictions as exploratory estimates, not control-system setpoints; validate with plant-specific operating data before operational use.

## Limitations and next work

- The public dataset covers 2018 and may not represent current equipment, process schedules, or sensor calibration.
- The random split does not measure future-time generalization; add a chronological holdout before operational deployment.
- The model does not provide prediction intervals or causal explanations.
- Confirm sensor units, permissible ranges, and category mappings with plant instrumentation owners.

## Deployment

- Live URL: **[Add deployed URL]**
- LinkedIn post: **[Add post URL]**
- Model artifact/version: `model.joblib` — **[Record release identifier]**
- Deployment date and owner: **[Fill in]**

## Live test-prediction record

Use `reports/live_test_prediction_log.md` to record the deployed URL, health check, timestamp, submitted inputs, returned `Usage_kWh`, HTTP status, and response time. Do not report a live result until the deployed health and prediction routes have been tested.
