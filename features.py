"""Feature engineering shared by training and inference."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_INPUT_COLUMNS = [
    "date",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "Load_Type",
]

NUMERIC_FEATURES = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "hour",
    "month",
    "is_weekend",
    "Power_Factor_Ratio",
]

CATEGORICAL_FEATURES = ["Day_of_week", "WeekStatus", "Load_Type"]
ENGINEERED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class SteelFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive timestamp features and the leading-to-lagging power-factor ratio."""

    def fit(self, X, y=None):
        missing = set(RAW_INPUT_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required input columns: {', '.join(sorted(missing))}")
        return self

    def transform(self, X):
        missing = set(RAW_INPUT_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required input columns: {', '.join(sorted(missing))}")

        frame = X.loc[:, RAW_INPUT_COLUMNS].copy()
        timestamp = pd.to_datetime(frame["date"], errors="coerce", dayfirst=True, format="mixed")
        if timestamp.isna().any():
            raise ValueError("Provide a valid observation date and time.")

        frame["hour"] = timestamp.dt.hour
        frame["month"] = timestamp.dt.month
        frame["Day_of_week"] = timestamp.dt.day_name()
        frame["is_weekend"] = (timestamp.dt.dayofweek >= 5).astype(int)
        frame["WeekStatus"] = np.where(frame["is_weekend"].eq(1), "Weekend", "Weekday")
        frame["NSM"] = (
            timestamp.dt.hour * 3600
            + timestamp.dt.minute * 60
            + timestamp.dt.second
        )

        leading = frame["Leading_Current_Power_Factor"].astype(float).to_numpy()
        lagging = frame["Lagging_Current_Power_Factor"].astype(float).to_numpy()
        frame["Power_Factor_Ratio"] = np.divide(
            leading,
            lagging,
            out=np.full(leading.shape, np.nan, dtype=float),
            where=lagging != 0,
        )
        return frame.loc[:, ENGINEERED_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ENGINEERED_FEATURES, dtype=object)
