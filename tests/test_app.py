import unittest

import pandas as pd

from app import app
from features import SteelFeatureEngineer


class SteelFeatureEngineerTests(unittest.TestCase):
    def test_derives_calendar_fields_and_ratio_from_raw_inputs(self):
        values = pd.DataFrame(
            [
                {
                    "date": "2018-06-30T12:15",
                    "Lagging_Current_Reactive.Power_kVarh": 3.0,
                    "Leading_Current_Reactive_Power_kVarh": 1.0,
                    "Lagging_Current_Power_Factor": 50.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": "Light_Load",
                }
            ]
        )
        result = SteelFeatureEngineer().fit(values).transform(values).iloc[0]

        self.assertEqual(result["hour"], 12)
        self.assertEqual(result["month"], 6)
        self.assertEqual(result["Day_of_week"], "Saturday")
        self.assertEqual(result["WeekStatus"], "Weekend")
        self.assertEqual(result["is_weekend"], 1)
        self.assertEqual(result["NSM"], 44100)
        self.assertEqual(result["Power_Factor_Ratio"], 2.0)

    def test_zero_lagging_power_factor_is_missing_for_pipeline_imputation(self):
        values = pd.DataFrame(
            [
                {
                    "date": "2018-01-01T00:00",
                    "Lagging_Current_Reactive.Power_kVarh": 0.0,
                    "Leading_Current_Reactive_Power_kVarh": 0.0,
                    "Lagging_Current_Power_Factor": 0.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": "Light_Load",
                }
            ]
        )
        result = SteelFeatureEngineer().fit(values).transform(values)
        self.assertTrue(pd.isna(result.loc[0, "Power_Factor_Ratio"]))


class FlaskRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_dashboard_and_model_reports_are_available(self):
        dashboard = self.client.get("/dashboard")
        report = self.client.get("/reports/dimensionality_reduction_report.md")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn(b"energy_by_hour.png", dashboard.data)
        self.assertEqual(report.status_code, 200)
        self.assertIn(b"Dimensionality Reduction Report", report.data)

    def test_prediction_returns_estimate_on_same_page(self):
        response = self.client.post(
            "/predict",
            data={
                "date": "2018-06-30T12:15",
                "Load_Type": "Light_Load",
                "Lagging_Current_Reactive.Power_kVarh": "3.0",
                "Leading_Current_Reactive_Power_kVarh": "1.0",
                "Lagging_Current_Power_Factor": "50",
                "Leading_Current_Power_Factor": "100",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Estimated energy use", response.data)
        self.assertNotIn(b"could not convert string", response.data)

    def test_invalid_sensor_input_is_reported_inline(self):
        response = self.client.post(
            "/predict",
            data={
                "date": "2018-06-30T12:15",
                "Load_Type": "Light_Load",
                "Lagging_Current_Reactive.Power_kVarh": "-1",
                "Leading_Current_Reactive_Power_kVarh": "1",
                "Lagging_Current_Power_Factor": "50",
                "Leading_Current_Power_Factor": "100",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Sensor readings cannot be negative.", response.data)


if __name__ == "__main__":
    unittest.main()
