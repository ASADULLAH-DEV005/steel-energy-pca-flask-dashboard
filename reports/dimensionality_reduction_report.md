# Dimensionality Reduction Report

## Method

The source timestamp is converted to hour, month, day of week, weekday/weekend, and seconds since midnight. `Power_Factor_Ratio` is leading power factor divided by lagging power factor; zero denominators are treated as missing and imputed from the training fold. `CO2(tCO2)` is excluded because it is derived from energy consumption and would leak the target. `Day_of_week`, `WeekStatus`, and `Load_Type` use one-hot encoding, not ordinal codes: category labels have no meaningful numeric distance. Unknown categories at inference are safely ignored by the fitted encoder.

The 80/20 split uses `random_state=42`. Imputation, one-hot encoding, scaling, and PCA are fit inside training-fold pipelines only. Five-fold CV is run on the training partition. The PCA scaler and full-component PCA are fit on the training partition, then reused unchanged for the held-out test partition.

## Baseline selection

Best model by five-fold mean RMSE: **Random Forest Regressor** (CV RMSE 0.959 kWh). Test MAE 0.261 kWh, RMSE 0.769 kWh, and R-squared 0.9995.

| Baseline | Test MAE (kWh) | Test RMSE (kWh) | Test R-squared | 5-fold mean RMSE (kWh) |
|---|---:|---:|---:|---:|
| Linear Regression | 5.622 | 8.013 | 0.9435 | 7.895 |
| Ridge Regression | 5.617 | 8.013 | 0.9435 | 7.895 |
| Decision Tree Regressor | 0.506 | 1.219 | 0.9987 | 1.455 |
| Random Forest Regressor | 0.261 | 0.769 | 0.9995 | 0.959 |

## PCA comparison

| Version | Test RMSE (kWh) | Test R-squared | Transformed feature count | Inference ms/row |
|---|---:|---:|---:|---:|
| Best baseline | 0.769 | 0.9995 | 21 | 0.21851 |
| PCA (3 components) | 10.631 | 0.9006 | 3 | 0.13701 |
| PCA (95% variance) | 4.370 | 0.9832 | 11 | 0.16679 |

Three-component PCA changes RMSE by +9.861 kWh relative to the selected baseline; 95%-variance PCA changes RMSE by +3.601 kWh. Compare both RMSE and R-squared before choosing a compressed representation; the PCA variants reuse the selected estimator and are evaluated on the same held-out split.

## Safe reductions and deployment suitability

The raw `date`, source `Day_of_week`, source `WeekStatus`, target `Usage_kWh` from the feature matrix, and target-derived `CO2(tCO2)` are not model inputs. `NSM` is reconstructed from the timestamp. Calendar fields and power-factor ratio are derived instead of stored as redundant inputs.

For a memory-constrained device, PCA can reduce the model's input dimensionality to 11 components for at least 95% of training variance (from 21 encoded features). Whether that tradeoff is worthwhile depends on the measured test error above and the cost of the fitted estimator itself; PCA does not automatically make a large tree ensemble small. The exported `model.joblib` is the best baseline selected by cross-validation, not an unvalidated PCA variant. It includes feature engineering, imputation, category encoding, scaling, and the estimator.

## Answers

1. **Did accuracy drop significantly?** The 3-component PCA dropped accuracy substantially: RMSE rose from 0.769 kWh to 10.631 kWh and R-squared fell from 0.9995 to 0.9006. The 95%-variance PCA is more moderate but still significant, with RMSE 4.370 kWh and R-squared 0.9832. Therefore, PCA is not accuracy-neutral for this dataset.

2. **How many features can safely be removed?** Eleven components retain at least 95% of training variance, so 10 of the 21 transformed/encoded features can be removed for the 95%-variance representation. The 3-component representation is smaller but has a large accuracy penalty and is not recommended for production.

3. **Is PCA recommended for a memory-constrained device, and why?** Only conditionally. The 95%-variance representation reduces input dimensionality from 21 to 11 components, but it is less accurate and the Random Forest estimator remains much larger and slower than a simple linear model. PCA should be adopted only if the deployment memory budget requires it and the resulting 4.370 kWh RMSE is acceptable; for this dataset, the uncompressed cross-validated baseline is preferable when accuracy and model size permit.

## Interpretation notes

PCA optimizes representation variance, not target predictiveness. The loading heatmap averages the signed one-hot loadings within each original categorical feature so each engineered source feature has one row; individual category-level loadings remain available from the fitted encoder/PCA pipeline.
