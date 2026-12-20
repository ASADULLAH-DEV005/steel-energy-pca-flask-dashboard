"""Flask application for the steel-industry energy dashboard."""

import json
import math
import threading
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request, send_from_directory

from features import RAW_INPUT_COLUMNS

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
MODEL = None
MODEL_ERROR = None
MODEL_LOCK = threading.Lock()


def get_model():
    global MODEL, MODEL_ERROR
    with MODEL_LOCK:
        if MODEL is None and MODEL_ERROR is None:
            try:
                if not MODEL_PATH.is_file():
                    raise FileNotFoundError(f"Missing model artifact: {MODEL_PATH.name}")
                MODEL = joblib.load(MODEL_PATH)
            except Exception as exc:
                MODEL_ERROR = f"Prediction unavailable: {exc}"
    return MODEL
with (ROOT / "model_metadata.json").open(encoding="utf-8") as metadata_file:
    MODEL_METADATA = json.load(metadata_file)
with (ROOT / "training_metrics.json").open(encoding="utf-8") as metrics_file:
    TRAINING_METRICS = json.load(metrics_file)

NUMERIC_FORM_FIELDS = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
]


def create_app():
    app = Flask(__name__)
    app.config["TEMPLATES_AUTO_RELOAD"] = False

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            metrics=TRAINING_METRICS,
            metadata=MODEL_METADATA,
        )

    @app.get("/dashboard")
    def dashboard():
        charts = [
            {
                "src": "charts/energy_by_hour.png",
                "alt": "Line chart showing mean steel-industry energy use by hour of day.",
                "title": "Energy use by hour",
                "caption": "Mean Usage_kWh across the 2018 observations for each hour.",
            },
            {
                "src": "charts/energy_by_load_type.png",
                "alt": "Bar chart comparing mean energy use for light, medium, and maximum loads.",
                "title": "Energy by load type",
                "caption": "Average consumption for each recorded operating load category.",
            },
            {
                "src": "charts/correlation_heatmap.png",
                "alt": "Correlation heatmap for numeric input features and energy usage.",
                "title": "Feature relationships",
                "caption": "Pearson correlations across numeric model features; CO₂ is excluded.",
            },
        ]
        pca_charts = [
            {
                "src": "charts/pca_scree.png",
                "alt": "Bar chart of the explained variance ratio for each principal component.",
                "title": "Variance by component",
            },
            {
                "src": "charts/pca_cumulative_variance.png",
                "alt": "Line chart of cumulative explained variance with a 95 percent threshold.",
                "title": "Cumulative variance",
            },
            {
                "src": "charts/pca_feature_loadings.png",
                "alt": "Heatmap of original-feature loadings for the first three principal components.",
                "title": "Feature loadings",
            },
        ]
        return render_template(
            "dashboard.html",
            charts=charts,
            pca_charts=pca_charts,
            metrics=TRAINING_METRICS,
            metadata=MODEL_METADATA,
        )

    @app.get("/reports/<path:filename>")
    def report(filename):
        return send_from_directory(ROOT / "reports", filename)

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        form_values = dict(MODEL_METADATA["form_defaults"])
        error = None
        prediction = None

        if request.method == "POST":
            form_values["date"] = request.form.get("date", "").strip()
            form_values["Load_Type"] = request.form.get("Load_Type", "").strip()
            for field in NUMERIC_FORM_FIELDS:
                form_values[field] = request.form.get(field, "").strip()

            try:
                if not form_values["date"]:
                    raise ValueError("Choose an observation date and time.")
                if not form_values["Load_Type"]:
                    raise ValueError("Choose a load type.")
                try:
                    timestamp = datetime.fromisoformat(form_values["date"])
                except ValueError:
                    raise ValueError("Enter a valid observation date and time.") from None
                if timestamp.tzinfo is not None:
                    raise ValueError("Use a local observation time without a timezone.")

                values = {}
                for field in NUMERIC_FORM_FIELDS:
                    try:
                        value = float(form_values[field])
                    except (TypeError, ValueError):
                        raise ValueError(f"Enter a numeric value for {field.replace('_', ' ')}.") from None
                    if not math.isfinite(value):
                        raise ValueError("Sensor readings must be finite numbers.")
                    if value < 0:
                        raise ValueError("Sensor readings cannot be negative.")
                    values[field] = value
                for field in (
                    "Lagging_Current_Power_Factor",
                    "Leading_Current_Power_Factor",
                ):
                    if values[field] > 100:
                        raise ValueError("Power factor readings must be between 0 and 100.")
                if form_values["Load_Type"] not in MODEL_METADATA["load_types"]:
                    raise ValueError("Choose one of the listed load types.")

            except (TypeError, ValueError) as exc:
                error = str(exc) or "Enter a valid observation time and sensor readings."
            else:
                model = get_model()
                if model is None:
                    error = MODEL_ERROR or "Prediction unavailable."
                    return render_template(
                        "predict.html",
                        metadata=MODEL_METADATA,
                        form_values=form_values,
                        prediction=None,
                        error=error,
                    )
                raw_features = pd.DataFrame(
                    [
                        {
                            "date": timestamp,
                            "Lagging_Current_Reactive.Power_kVarh": values[
                                "Lagging_Current_Reactive.Power_kVarh"
                            ],
                            "Leading_Current_Reactive_Power_kVarh": values[
                                "Leading_Current_Reactive_Power_kVarh"
                            ],
                            "Lagging_Current_Power_Factor": values[
                                "Lagging_Current_Power_Factor"
                            ],
                            "Leading_Current_Power_Factor": values[
                                "Leading_Current_Power_Factor"
                            ],
                            "Load_Type": form_values["Load_Type"],
                        }
                    ],
                    columns=RAW_INPUT_COLUMNS,
                )
                prediction = float(MODEL.predict(raw_features)[0])

        return render_template(
            "predict.html",
            metadata=MODEL_METADATA,
            form_values=form_values,
            prediction=prediction,
            error=error,
        )

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("404.html"), 404

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
