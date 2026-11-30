# Top Glove Revenue Forecasting

Forecasting Top Glove Corporation's (Bursa: 7113.KL) quarterly revenue with four models, a Monte Carlo risk range, and a 4-page Power BI dashboard.

**Result:** Holt's linear trend method had the lowest error on the 2026 holdout (MAPE 3.98%), ahead of ARIMA(1,1,0) (5.23%), Naive (6.06%) and multiple linear regression (15.31%).

> **Read the accuracy figures with care.** The holdout is only **2 quarters** (2026 Q1 and Q2). One more quarter could change the ranking. In Q1 alone, Naive was closer than Holt.

## Dashboard

| | |
| --- | --- |
| ![Overview](screenshots/01_overview.png) | ![Model comparison](screenshots/02_model_comparison.png) |
| **Overview**: revenue 2001–2026 with the Holt forecast | **Model comparison**: MAE, RMSE, MAPE for all 4 models |
| ![Forecast vs actual](screenshots/03_forecast_vs_actual.png) | ![Risk view](screenshots/04_risk_overview.png) |
| **Forecast vs actual**: each model against 2026 Q1–Q2 | **Risk view**: Monte Carlo P5 / P50 / P95 and a threshold slider |

Open `TopGlove_Forecast_Dashboard.pbix` in Power BI Desktop, or see `TopGlove_Forecast_Dashboard.pdf`.

## Results (holdout: 2026 Q1 and Q2)

Actual revenue: RM884m (Q1), RM1,005m (Q2).

| Rank | Model | Forecast Q1 (RM m) | Forecast Q2 (RM m) | MAE (RM m) | RMSE (RM m) | MAPE |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Holt's linear trend | 950.00 | 1,010.00 | 35.50 | 46.80 | 3.98% |
| 2 | ARIMA(1,1,0) | 925.93 | 947.45 | 49.74 | 50.35 | 5.23% |
| 3 | Naive | 890.00 | 890.00 | 60.50 | 81.43 | 6.06% |
| 4 | Multiple linear regression | 1,084.59 | 1,084.59 | 140.09 | 152.60 | 15.31% |

The dashboard shows MLR MAE as 140.10 because the workbook stores the forecast rounded to 1,084.6.

**Monte Carlo (10,000 trials per quarter, Holt residuals bootstrapped, seed 42)**

| Quarter | P5 | P25 | P50 | P75 | P95 | Actual |
| --- | --- | --- | --- | --- | --- | --- |
| 2026 Q1 | 752.7 | 923.5 | 952.3 | 990.0 | 1,179.4 | 884 |
| 2026 Q2 | 19.9 | 935.8 | 1,024.0 | 1,129.8 | 1,834.1 | 1,005 |

## Data

100 quarterly observations, 2001 Q1 – 2025 Q4:

- `Revenue_RMmil`: Top Glove quarterly revenue (RM million), from company quarterly results
- `Latex_RMkg`: latex price (RM/kg), Malaysian Rubber Board
- `CrudeOil_USDbbl`: crude oil price (USD/barrel)
- `FX_MYRUSD`: MYR per USD exchange rate

`data/TopGlove_PowerBI_Data.xlsx` is the dashboard's data source (history, forecasts, accuracy, ARIMA candidates, Monte Carlo percentiles and all 20,000 draws). `data/topglove_overview_clean.csv` is the same history as the scripts' input.

## Methods

- **Naive:** next quarter = last quarter.
- **Holt's linear trend:** exponential smoothing with level and trend; α and β optimised (both ≈ 1.0).
- **Multiple linear regression:** revenue on latex, crude oil and FX (OLS, R² = 0.191), macro values held at 2025 Q4 levels.
- **ARIMA:** ADF test (level p = 0.15, first difference p < 0.001, so d = 1); five candidates compared on AIC/BIC and holdout error.
- **Accuracy:** MAE, RMSE and MAPE on the 2026 holdout.
- **Monte Carlo:** 10,000 two-quarter paths; each quarter adds a resampled historical Holt residual, and Q2 is built recursively on the simulated Q1.

## Run the scripts

Python 3.10+:

```bash
pip install pandas numpy statsmodels
python scripts/forecast_models.py
python scripts/monte_carlo_simulation.py
```

Run from the repository root. Both scripts reproduce the figures above.

## Limitations

- **Two-quarter holdout.** Too short to call one model reliably better. A rolling-origin backtest over several years would be a stronger test.
- **ARIMA was chosen on holdout error.** ARIMA(2,1,0) had the lowest AIC/BIC; ARIMA(1,1,0) was kept because it scored best on the same 2 quarters used to rank the models, which flatters its error.
- **Holt with α ≈ β ≈ 1** behaves almost like "last value plus last change", so it adapts fast but is noisy.
- **Monte Carlo lower tail is too wide.** Residuals are resampled in RM, including the 2020–2022 COVID swings, so 2.1% of Q1 and 4.8% of Q2 draws fall below zero. Q2's P5 of RM19.9m is a limitation of the method, not a realistic floor; P25–P75 is the more useful range. Resampling percentage errors, or excluding 2020–2022, would tighten it.
- **MLR** explains little of revenue's variation (R² = 0.191).

## Context

Built for the group project in GEB 3213 Forecasting Method for Management, Universiti Teknologi PETRONAS (2026). This repository holds my part: the forecasting models, the Monte Carlo simulation and the Power BI dashboard.

Author: Muhammad Safuan bin Rosmi
