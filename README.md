# Steel Industry Energy Dashboard

A Flask dashboard for exploring the UCI Steel Industry Energy Consumption dataset and estimating `Usage_kWh` from an operating snapshot. The repository includes reproducible model training, train-only PCA diagnostics, saved charts, the fitted pipeline, and a responsive HTML interface.

## Project contents

```text
app.py                         Flask routes and prediction form
features.py                    Shared timestamp and power-factor feature engineering
train_model.py                 Baselines, cross-validation, PCA, charts, and reports
model.joblib                   Fitted best-baseline pipeline used by Flask
pca_models.joblib              Fitted 3-component and 95%-variance PCA pipelines
training_metrics.json          Test, cross-validation, and PCA metrics
model_metadata.json            Prediction-form defaults and model summary
notebooks/pca.ipynb            Reproducible PCA and comparison notebook
templates/                     Welcome, dashboard, prediction, and error pages
static/                        Responsive styles, interaction script, and PNG charts
reports/                       Dimensionality-reduction report and final-report draft
data/                           UCI CSV used to build the checked-in artifacts
requirements.txt                Python dependencies
Procfile, render.yaml           Gunicorn and Render deployment configuration
```

## Dataset and feature preparation

The project uses the [UCI Steel Industry Energy Consumption dataset](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption), repository dataset 851. The checked-in CSV is `data/steel_industry_energy_consumption.csv`. Its source archive is available at `https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip`.

The prediction target is `Usage_kWh`. `CO2(tCO2)` is excluded because it is derived from energy consumption and would leak the target. The raw timestamp is converted to hour, month, day of week, weekday/weekend, and seconds since midnight (`NSM`); the raw date is not passed to the estimator. Source `Day_of_week` and `WeekStatus` values are reconstructed from the timestamp for consistency. Power Factor Ratio is `Leading_Current_Power_Factor / Lagging_Current_Power_Factor`; a zero denominator becomes missing and is imputed using training-fold medians.

The numeric features are median-imputed and standardized. `Day_of_week`, `WeekStatus`, and `Load_Type` are one-hot encoded rather than ordinal-encoded: their labels do not imply numeric distance. The encoder ignores previously unseen categories at inference. These transformations are inside scikit-learn pipelines, so cross-validation and held-out evaluation fit learned preprocessing on training data only.

## Run locally

Python 3.12.10 is the tested runtime (also pinned in `.python-version`). From the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000`. To train from another CSV with the same schema:

```powershell
python train_model.py --dataset "C:\path\to\steel_industry_energy_consumption.csv"
```

Training writes `model.joblib`, `pca_models.joblib`, `training_metrics.json`, `model_metadata.json`, six PNG charts under `static/charts/`, and the Markdown reports. Run the focused checks with:

```powershell
python -m unittest discover -s tests
```

The notebook can be opened from the repository root with `jupyter notebook notebooks/pca.ipynb`; its training cell reruns the same workflow and refreshes the generated artifacts.

## Evaluation and interpretation

The data is split 80/20 using `random_state=42`. Linear Regression, Ridge Regression, Decision Tree Regressor, and Random Forest Regressor are evaluated with test MAE, RMSE, and R-squared plus five-fold mean RMSE on the training partition. The best baseline is selected by five-fold mean RMSE. That estimator is then retrained with 3 PCA components and the smallest number of components reaching 95% training explained variance. See `training_metrics.json` and `reports/dimensionality_reduction_report.md` for measured results.

PCA is not automatically a better production choice: variance preservation does not guarantee target predictiveness, and a tree ensemble can still dominate memory use. `model.joblib` is the best cross-validated baseline pipeline; the compressed alternatives are separately available in `pca_models.joblib`. The loading chart aggregates one-hot level loadings by the mean signed loading for each source categorical feature and labels this choice in the chart/report.

`reports/final_report.md` contains the measured three-version comparison, limitations, and the production recommendation. It includes placeholders for live deployment and a LinkedIn post.

## Deploy

### Render

1. Push the repository, including `model.joblib`, `model_metadata.json`, `training_metrics.json`, and `static/charts/`, to a Git provider.
2. Create a Render Web Service from the repository. Render can use the included `render.yaml`; the build command installs `requirements.txt` and the start command runs Gunicorn.
3. Confirm the `/healthz` health check succeeds, then open `/`, `/dashboard`, and `/predict`.
4. Record the deployed address below and validate predictions against plant-approved test cases before operational use.

The committed model and charts are generated before deployment. If the dataset or training code changes, run `python train_model.py` and redeploy the refreshed artifacts.

- **Live deployment URL:** [Add the deployed URL]
- **LinkedIn post:** [Add the post URL]

After deployment, record a GET `/healthz` check and at least one POST `/predict` result in `reports/live_test_prediction_log.md`.

### Other hosts

The `Procfile` declares `web: gunicorn app:app` for platforms that support Procfiles. For PythonAnywhere, create a Python 3.10+ web app, install `requirements.txt` into its virtual environment, point the WSGI entry point at `app:app`, and set the project directory as the working directory. Do not start model training in the web request path.

## Important limitations

This is an educational, retrospective model trained on public 2018 data. The random split does not measure future-time generalization. Predictions are estimates, not measured readings or control-system setpoints; validate feature units, input ranges, temporal performance, and plant-specific fit before operational use.
