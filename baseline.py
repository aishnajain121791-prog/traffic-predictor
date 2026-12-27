import h5py
import numpy as np
import pandas as pd

with h5py.File("data/metr-la.h5", "r") as f:
    g = f["df"]
    df = pd.DataFrame(
        g["block0_values"][:],
        index=pd.to_datetime(g["axis1"][:], unit="ns"),
        columns=g["axis0"][:].astype(str),
    )

clean = df.replace(0, np.nan)
start = int(len(clean) * 0.8)
train, test = clean.iloc[:start], clean.iloc[start:]

# Averages come from training data only, to avoid leakage
averages = train.groupby([train.index.dayofweek, train.index.time]).mean()
keys = pd.MultiIndex.from_arrays([test.index.dayofweek, test.index.time])
prediction = averages.reindex(keys).to_numpy()

print("Historical average MAE:", np.nanmean(np.abs(test.to_numpy() - prediction)))