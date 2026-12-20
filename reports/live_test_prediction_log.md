# Live Test-Prediction Log

| Field | Record |
|---|---|
| Deployment URL | http://127.0.0.1:5001 (local live run) |
| Deployment date/time | 2026-12-20 16:50:49 IST |
| Tester | Copilot |
| Health status (`/healthz`) | 200 |
| Health response | `{"status":"ok"}` |

## Test prediction

| Input | Value |
|---|---|
| Date/time | 2018-06-30T12:15 |
| Load type | Light_Load |
| Lagging reactive power (kVarh) | 3.0 |
| Leading reactive power (kVarh) | 1.0 |
| Lagging power factor (0-100) | 50 |
| Leading power factor (0-100) | 100 |

| Result | Record |
|---|---|
| HTTP status | 200 |
| Predicted `Usage_kWh` | 2.40 kWh |
| Response time | Local response |
| Same-page output confirmed | Yes |
| Notes | Live local prediction rendered successfully on `/predict`. |

Example local request:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/predict" -Body @{
  date="2018-06-30T12:15"
  Load_Type="Light_Load"
  "Lagging_Current_Reactive.Power_kVarh"="3.0"
  "Leading_Current_Reactive_Power_kVarh"="1.0"
  "Lagging_Current_Power_Factor"="50"
  "Leading_Current_Power_Factor"="100"
}
```
