# HIT140 – Investigation A
# Bat vs Rat: Risk, Reward, Vigilance (dataset1) + Regressions (dataset2)

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# 1) LOAD DATA
DATASET1 = "/content/drive/MyDrive/HIT140/dataset1.csv"
DATASET2 = "/content/drive/MyDrive/HIT140/dataset2.csv"

# dataset1: parse datetime day-first
d1 = pd.read_csv(
    DATASET1,
    parse_dates=["start_time", "rat_period_start", "rat_period_end", "sunset_time"],
    dayfirst=True
)

# dataset2
d2 = pd.read_csv(DATASET2)

# 2) DATASET1

# Was a rat present exactly when the bat landed?

d1["rat_present"] = (
    (d1["start_time"] >= d1["rat_period_start"]) &
    (d1["start_time"] <= d1["rat_period_end"])
)

print("Rat Present counts")
print(d1["rat_present"].value_counts(dropna=False))

# Risk & Reward (proportions)

risk_counts_pct = d1["risk"].value_counts(normalize=True) * 100
reward_counts_pct = d1["reward"].value_counts(normalize=True) * 100


print(risk_counts_pct)
print(f"Risk-(taking): {risk_counts_pct.get(1,0):.2f}%")
print(f"Risk-(avoidance): {risk_counts_pct.get(0,0):.2f}%\n")


print(reward_counts_pct)
print(f"Reward (success): {reward_counts_pct.get(1,0):.2f}%")
print(f"No reward (failure): {reward_counts_pct.get(0,0):.2f}%\n")

# Vigilance (binary), based on Q3 of bat_landing_to_food

Q3 = d1["bat_landing_to_food"].quantile(0.75)
d1["vigilance"] = (d1["bat_landing_to_food"] > Q3).astype(int)

vigilance_counts_pct = d1["vigilance"].value_counts(normalize=True) * 100
print("Vigilance")
print("Q3 (seconds):", Q3)
print(vigilance_counts_pct)
print(f"Vigilance (1): {vigilance_counts_pct.get(1,0):.2f}%")
print(f"Not vigilance (0): {vigilance_counts_pct.get(0,0):.2f}%\n")

# 3) DATASET2

for col in ["rat_minutes", "food_availability", "bat_landing_number", "rat_arrival_number"]:
    d2[col] = pd.to_numeric(d2[col], errors="coerce")

# Impute rat_minutes:
# - if rat_minutes is NaN AND rat_arrival_number is NaN -> fill 0
# - if rat_minutes is NaN AND rat_arrival_number is present -> fill with median rat_minutes
median_rat_minutes = d2["rat_minutes"].median()

def fill_rat_minutes(row):
    rm = row["rat_minutes"]
    ra = row["rat_arrival_number"]
    if pd.isna(rm):
        return 0 if pd.isna(ra) else median_rat_minutes
    return rm

d2["rat_minutes"] = d2.apply(fill_rat_minutes, axis=1)

# 4) OLS REGRESSIONS (statsmodels)
# OLS single predictor: bat_landing_number ~ rat_minutes
y = d2["bat_landing_number"]
X1 = sm.add_constant(d2[["rat_minutes"]])
ols1 = sm.OLS(y, X1).fit()
print("bat_landing_number ~ rat_minutes")
print(ols1.summary(), "\n")

# OLS multiple predictors: bat_landing_number ~ rat_minutes + food_availability
X2 = sm.add_constant(d2[["rat_minutes","food_availability"]])
ols2 = sm.OLS(y, X2).fit()
print("bat_landing_number ~ rat_minutes + food_availability")
print(ols2.summary(), "\n")

# 5) VISUALISATION

try:
    plt.figure(figsize=(7,5))
    plt.scatter(d2["rat_minutes"], y, alpha=0.5, label="observations")
    # draw OLS(1-var) fitted line
    xgrid = np.linspace(d2["rat_minutes"].min(), d2["rat_minutes"].max(), 200)
    yhat = ols1.params["const"] + ols1.params["rat_minutes"] * xgrid
    plt.plot(xgrid, yhat, color="red", lw=2, label="OLS fit (1 var)")
    plt.xlabel("Rat Minutes")
    plt.ylabel("Bat Landing Number")
    plt.title("Bat Landing vs Rat Minutes")
    plt.legend(); plt.grid(True); plt.tight_layout()

except Exception as e:
    print("Plot skipped:", e)

# 6) TEXT SUMMARY
risk_rate   = d1["risk"].mean()
reward_rate = d1["reward"].mean()
vigil_share = d1["vigilance"].mean()

def pct(x):
    return f"{100*x:.2f}%" if pd.notna(x) else "NA"

print("SUMMARY")
print(f"- Reward rate: {pct(reward_rate)}")
print(f"- Risk-taking rate: {pct(risk_rate)}")
print(f"- Vigilance (≥Q3 coded as 1): {pct(vigil_share)}")
print(f"- OLS(1 var) slope rat_minutes: {ols1.params.get('rat_minutes', np.nan):.3f}, "
      f"p={ols1.pvalues.get('rat_minutes', np.nan):.3g}, R²={ols1.rsquared:.3f}")
print(f"- OLS(multi) slopes: rat_minutes={ols2.params.get('rat_minutes', np.nan):.3f} "
      f"(p={ols2.pvalues.get('rat_minutes', np.nan):.3g}), "
      f"food={ols2.params.get('food_availability', np.nan):.3f} "
      f"(p={ols2.pvalues.get('food_availability', np.nan):.3g}), R²={ols2.rsquared:.3f}")