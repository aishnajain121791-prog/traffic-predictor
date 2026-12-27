"""Train and score all models on the same test rows, then plot predictions."""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from data import load_data

LAGS = [0, 1, 2, 3, 6, 12]
HORIZONS = [3, 6, 12]            # steps of 5 minutes
TRAIN_SAMPLE = 1_000_000

clean = load_data().replace(0, np.nan)   # zeros mean missing
idx = clean.index
start = int(len(clean) * 0.8)            # first 80% train, last 20% test
values = clean.to_numpy(np.float32)
sensors = values.shape[1]

# Historical average from training data only
train = clean.iloc[:start]
averages = train.groupby([train.index.day_of_week, train.index.time]).mean()
keys = pd.MultiIndex.from_arrays([idx.day_of_week, idx.time])
usual = averages.reindex(keys).to_numpy(np.float32)

minute = (idx.hour * 60 + idx.minute).to_numpy()
day = idx.day_of_week.to_numpy()

def features(times, steps):
    target = times + steps
    columns = [values[times - lag].ravel() for lag in LAGS]
    columns += [usual[target].ravel(),
                np.repeat(minute[target], sensors),
                np.repeat(day[target], sensors)]
    return np.column_stack(columns).astype(np.float32)

rng = np.random.default_rng(42)
results, plots = {}, {}

for steps in HORIZONS:
    times = np.arange(max(LAGS), len(values) - steps)
    train_times = times[times + steps < start]
    test_times = times[times + steps >= start]

    X = features(train_times, steps)
    y = values[train_times + steps].ravel()
    rows = np.flatnonzero(~np.isnan(y) & ~np.isnan(X[:, 0]))
    pick = rng.choice(rows, min(TRAIN_SAMPLE, len(rows)), replace=False)
    model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                         objective="reg:absoluteerror")
    model.fit(X[pick], y[pick])

    actual = values[test_times + steps]
    predictions = {
        "Stays the same": values[test_times],
        "Historical average": usual[test_times + steps],
        "XGBoost": model.predict(features(test_times, steps)).reshape(actual.shape),
    }

    # One shared mask: every model is scored on exactly the same rows
    mask = ~np.isnan(actual)
    for p in predictions.values():
        mask &= ~np.isnan(p)

    minutes = steps * 5
    results[minutes] = {name: np.abs(p[mask] - actual[mask]).mean()
                        for name, p in predictions.items()}
    plots[minutes] = (idx[test_times + steps], actual[:, 0], predictions["XGBoost"][:, 0])
    print(f"{minutes} min done")

table = pd.DataFrame(results)
print("\n| Model | " + " | ".join(f"{m} min" for m in table.columns) + " |")
print("|---" * (len(table.columns) + 1) + "|")
for name, row in table.iterrows():
    print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in row) + " |")

best_baseline = table.drop("XGBoost").min()
gain = (1 - table.loc["XGBoost"] / best_baseline) * 100
print("\nXGBoost vs best baseline (%):", gain.round(1).to_dict())

# Predicted vs actual: first two test days, first sensor
os.makedirs("images", exist_ok=True)
fig, axes = plt.subplots(len(plots), 1, figsize=(12, 8), sharex=True)
first_day = idx[start].normalize() + pd.Timedelta(days=1)
for ax, (minutes, (when, actual, predicted)) in zip(axes, plots.items()):
    show = (when >= first_day) & (when < first_day + pd.Timedelta(days=2))
    ax.plot(when[show], actual[show], label="Actual")
    ax.plot(when[show], predicted[show], label="XGBoost")
    ax.set_title(f"{minutes} minutes ahead, sensor {clean.columns[0]}")
    ax.set_ylabel("mph")
    ax.legend()
fig.tight_layout()
fig.savefig("images/predicted_vs_actual.png", dpi=150)
