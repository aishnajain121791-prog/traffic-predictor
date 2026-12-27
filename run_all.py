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
VALID_SAMPLE = 200_000
SLOW = 40                        # mph; actual speed below this = congestion
K = 3                            # neighbours in each direction
# Best (max_depth, learning_rate) per horizon from the earlier validation run
SETTINGS = {3: (6, 0.05), 6: (8, 0.05), 12: (8, 0.1)}

clean = load_data().replace(0, np.nan)   # zeros mean missing
idx = clean.index
train_end = int(len(clean) * 0.7)        # 70% train
start = int(len(clean) * 0.8)            # 10% validation, last 20% test
values = clean.to_numpy(np.float32)
sensors = values.shape[1]

# Historical average from training data only
train = clean.iloc[:train_end]
averages = train.groupby([train.index.day_of_week, train.index.time]).mean()
keys = pd.MultiIndex.from_arrays([idx.day_of_week, idx.time])
usual = averages.reindex(keys).to_numpy(np.float32)

minute = (idx.hour * 60 + idx.minute).to_numpy()
day = idx.day_of_week.to_numpy()

# Nearest sensors by road distance, in each direction
ids = list(clean.columns)
position = {name: i for i, name in enumerate(ids)}
roads = pd.read_csv("data/distances_la_2012.csv", dtype={"from": str, "to": str})
roads = roads[roads["from"].isin(position) & roads["to"].isin(position)
              & (roads["from"] != roads["to"])].sort_values("cost")
neighbours = []                  # (sensor index or -1, distance) per column
for own, other in [("from", "to"), ("to", "from")]:
    index = np.full((sensors, K), -1)
    distance = np.full((sensors, K), np.nan, np.float32)
    for name, group in roads.groupby(own):
        near = group.head(K)
        index[position[name], :len(near)] = [position[n] for n in near[other]]
        distance[position[name], :len(near)] = near["cost"].to_numpy()
    neighbours += [(index[:, k], distance[:, k]) for k in range(K)]

def features(times, steps, use_neighbours):
    target = times + steps
    columns = [values[times - lag].ravel() for lag in LAGS]
    columns += [usual[target].ravel(),
                np.repeat(minute[target], sensors),
                np.repeat(day[target], sensors)]
    columns += [(values[times] - values[times - 1]).ravel(),   # 5 min change
                    (values[times] - values[times - 3]).ravel(),   # 15 min change
                    (values[times] - usual[times]).ravel()]        # vs usual now
    if use_neighbours:
        for index, distance in neighbours:
            now = values[times][:, index]
            before = values[times - 3][:, index]
            now[:, index < 0] = np.nan       # no neighbour
            before[:, index < 0] = np.nan
            columns += [now.ravel(), (now - before).ravel(),
                        np.tile(distance, len(times))]
    return np.column_stack(columns).astype(np.float32)

rng = np.random.default_rng(42)
def sample(times, steps, size):
    """Pick random (time, sensor) rows that have a current and a target speed."""
    y = values[times + steps].ravel()
    ok = np.flatnonzero(~np.isnan(y) & ~np.isnan(values[times].ravel()))
    return rng.choice(ok, min(size, len(ok)), replace=False), y

results, slow_results, plots, chosen = {}, {}, {}, {}

for steps in HORIZONS:
    times = np.arange(max(LAGS), len(values) - steps)
    train_times = times[times + steps < train_end]
    valid_times = times[(times >= train_end) & (times + steps < start)]
    test_times = times[times + steps >= start]

    pick, y = sample(train_times, steps, TRAIN_SAMPLE)
    valid_pick, valid_y = sample(valid_times, steps, VALID_SAMPLE)

    # Compare with and without neighbours on validation only
    depth, rate = SETTINGS[steps]
    valid_actual = valid_y[valid_pick]
    best = None
    for use in [False, True]:
        X = features(train_times, steps, use)[pick]
        X_valid = features(valid_times, steps, use)[valid_pick]
        candidate = XGBRegressor(
            n_estimators=1500, max_depth=depth, learning_rate=rate,
            objective="reg:absoluteerror", eval_metric="mae",
            early_stopping_rounds=30)
        candidate.fit(X, y[pick], eval_set=[(X_valid, valid_actual)],
                      verbose=False)
        error = np.abs(candidate.predict(X_valid) - valid_actual)
        print(f"  neighbours={use} trees={candidate.best_iteration + 1} "
              f"valid MAE={error.mean():.3f} "
              f"valid congestion MAE={error[valid_actual < SLOW].mean():.3f}")
        if best is None or error.mean() < best[0]:
            best = (error.mean(), candidate, use)

    _, model, use = best
    chosen[steps * 5] = dict(neighbours=use, trees=model.best_iteration + 1)

    actual = values[test_times + steps]
    predictions = {
        "Stays the same": values[test_times],
        "Historical average": usual[test_times + steps],
        "XGBoost": model.predict(features(test_times, steps, use)).reshape(actual.shape),
    }

    # One shared mask: every model is scored on exactly the same rows
    mask = ~np.isnan(actual)
    for p in predictions.values():
        mask &= ~np.isnan(p)

    minutes = steps * 5
    results[minutes] = {name: np.abs(p[mask] - actual[mask]).mean()
                        for name, p in predictions.items()}
    slow = mask & (actual < SLOW)
    slow_results[minutes] = {name: np.abs(p[slow] - actual[slow]).mean()
                             for name, p in predictions.items()}
    plots[minutes] = (idx[test_times + steps], actual[:, 0], predictions["XGBoost"][:, 0])
    print(f"{minutes} min done")

def show(title, data):
    table = pd.DataFrame(data)
    print(f"\n{title}")
    print("| Model | " + " | ".join(f"{m} min" for m in table.columns) + " |")
    print("|---" * (len(table.columns) + 1) + "|")
    for name, row in table.iterrows():
        print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
    gain = (1 - table.loc["XGBoost"] / table.drop("XGBoost").min()) * 100
    print("XGBoost vs best baseline (%):",
          {m: round(float(v), 1) for m, v in gain.items()})

show("All test rows", results)
show(f"Congestion only (actual below {SLOW} mph)", slow_results)
print("\nChosen settings:", chosen)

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
