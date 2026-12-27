import h5py
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

with h5py.File("data/metr-la.h5", "r") as f:
    g = f["df"]
    df = pd.DataFrame(g["block0_values"][:], index=pd.to_datetime(g["axis1"][:], unit="ns"))

clean = df.replace(0, np.nan)
start = int(len(clean) * 0.8)
idx = clean.index
train = clean.iloc[:start]

# Usual speed per sensor, weekday and time (training data only)
averages = train.groupby([train.index.day_of_week, train.index.time]).mean()
usual = averages.reindex(pd.MultiIndex.from_arrays([idx.day_of_week, idx.time])).to_numpy(np.float32)

values = clean.to_numpy(np.float32)
minute = (idx.hour * 60 + idx.minute).to_numpy()
day = idx.day_of_week.to_numpy()
sensors = values.shape[1]
lags = [0, 1, 2, 3, 6, 12]

def make_data(times, steps):
    target = times + steps
    columns = [values[times - lag].ravel() for lag in lags]
    columns += [usual[target].ravel(),
                np.repeat(minute[target], sensors),
                np.repeat(day[target], sensors)]
    X = np.column_stack(columns).astype(np.float32)
    y = values[target].ravel()
    keep = ~np.isnan(y) & ~np.isnan(X[:, 0])
    return X[keep], y[keep]

rng = np.random.default_rng(42)

for steps in [3, 6, 12]:
    times = np.arange(max(lags), len(values) - steps)
    X_train, y_train = make_data(times[times + steps < start], steps)
    X_test, y_test = make_data(times[times + steps >= start], steps)

    pick = rng.choice(len(y_train), 1_000_000, replace=False)   # sample for speed
    model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                         objective="reg:absoluteerror")
    model.fit(X_train[pick], y_train[pick])

    mae = np.mean(np.abs(model.predict(X_test) - y_test))
    print(steps * 5, "min XGBoost MAE:", mae)