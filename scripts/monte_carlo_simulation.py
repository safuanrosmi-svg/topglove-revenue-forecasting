import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt

# -----------------------------------------------------------
# 1. Load data and refit the chosen model (FIT / Holt's method,
#    selected in Section 8 as the most accurate model: MAPE 3.98%)
# -----------------------------------------------------------
df = pd.read_csv("data/topglove_overview_clean.csv")
y = df["Revenue_RMmil"].values

holt_model = Holt(y, initialization_method="estimated").fit(optimized=True)
alpha = holt_model.params["smoothing_level"]
beta = holt_model.params["smoothing_trend"]
print(f"Fitted Holt parameters: alpha={alpha:.4f}, beta={beta:.4f}")

# -----------------------------------------------------------
# 2. Extract historical one-step-ahead forecast errors (residuals)
#    These represent the model's real, observed forecasting error
#    distribution and are used to simulate future uncertainty.
# -----------------------------------------------------------
fitted = holt_model.fittedvalues
residuals = y[1:] - fitted[1:]   # first point excluded (warm-up, no prior forecast)
resid_std = np.std(residuals, ddof=1)
print(f"Number of residuals: {len(residuals)}")
print(f"Residual mean: {np.mean(residuals):.2f}")
print(f"Residual std dev: {resid_std:.2f}")

# -----------------------------------------------------------
# 3. Monte Carlo simulation
#    For each of N trials, simulate a random path forward two
#    quarters by (a) taking the point forecast, (b) adding a
#    randomly resampled historical residual as the shock, then
#    (c) feeding that simulated value back into the model to
#    compute the next quarter's forecast (since alpha/beta are
#    close to 1, both level and trend update almost entirely
#    from the most recent simulated observation).
# -----------------------------------------------------------
level_last = y[-1]          # 2025 Q4 actual = 890.0
level_prev = y[-2]          # 2025 Q3 actual
trend_last = level_last - level_prev
print(f"Starting level (2025 Q4): {level_last}")
print(f"Starting trend: {trend_last}")

np.random.seed(42)          # fixed seed so results are reproducible
N = 10000
sims_q1 = np.zeros(N)
sims_q2 = np.zeros(N)

for i in range(N):
    # --- 2026 Q1 ---
    forecast_q1 = level_last + trend_last
    eps1 = np.random.choice(residuals)          # resample a real historical shock
    sim_q1 = forecast_q1 + eps1

    # --- 2026 Q2 (recursively built on the simulated Q1 value) ---
    new_level = sim_q1                          # alpha ~ 1: level = last simulated value
    new_trend = sim_q1 - level_last              # beta ~ 1: trend = latest change
    forecast_q2 = new_level + new_trend
    eps2 = np.random.choice(residuals)
    sim_q2 = forecast_q2 + eps2

    sims_q1[i] = sim_q1
    sims_q2[i] = sim_q2

# -----------------------------------------------------------
# 4. Summarise simulation results
# -----------------------------------------------------------
for label, arr in [("2026 Q1", sims_q1), ("2026 Q2", sims_q2)]:
    p5, p25, p50, p75, p95 = np.percentile(arr, [5, 25, 50, 75, 95])
    print(f"\n{label}:")
    print(f"  Mean:            RM{arr.mean():.1f} million")
    print(f"  Median (P50):    RM{p50:.1f} million")
    print(f"  5th percentile:  RM{p5:.1f} million")
    print(f"  25th percentile: RM{p25:.1f} million")
    print(f"  75th percentile: RM{p75:.1f} million")
    print(f"  95th percentile: RM{p95:.1f} million")
    print(f"  90% interval width (P5-P95): RM{p95-p5:.1f} million")

# Actual reported revenue, for comparison
actual = {"2026 Q1": 884.0, "2026 Q2": 1005.0}
print("\nActual reported revenue:", actual)
