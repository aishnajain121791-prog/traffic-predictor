"""Shared data loading for METR-LA."""
import h5py
import pandas as pd

def load_data(path="data/metr-la.h5"):
    with h5py.File(path, "r") as f:
        g = f["df"]
        return pd.DataFrame(
            g["block0_values"][:],
            index=pd.to_datetime(g["axis1"][:], unit="ns"),
            columns=g["axis0"][:].astype(str),
        )
