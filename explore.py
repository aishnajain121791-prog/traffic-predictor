import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the data directly with h5py
with h5py.File("data/metr-la.h5", "r") as f:
    g = f["df"]
    df = pd.DataFrame(
        g["block0_values"][:],
        index=pd.to_datetime(g["axis1"][:], unit="ns"),
        columns=g["axis0"][:].astype(str),
    )

print("Shape:", df.shape)
print("Dates:", df.index.min(), "to", df.index.max())
print("Share of zeros:", (df == 0).mean().mean())

# Baseline: speed stays the same
clean = df.replace(0, np.nan)    # zeros mean missing readings
start = int(len(clean) * 0.8)    # last 20% is the test set

for steps in [3, 6, 12]:         # each step is 5 minutes
    error = (clean - clean.shift(steps)).iloc[start:].abs()
    print(steps * 5, "min MAE:", np.nanmean(error.values))

# Plot one week for 3 sensors
df.iloc[:288 * 7, :3].plot(figsize=(12, 4))
plt.ylabel("Speed (mph)")
plt.show()