# Traffic Speed Predictor

Predicts road traffic speed 15, 30 and 60 minutes ahead, using historical sensor data from Los Angeles.

## Data

METR-LA: speed readings (mph) from 207 sensors, every 5 minutes, from 1 March to 27 June 2012 (34,272 time steps). About 8% of readings are zero and are treated as missing.

The data is not included in this repository. Download `metr-la.h5` using the link in the [DCRNN repository](https://github.com/liyaguang/DCRNN) and place it in a `data/` folder.

## Approach

The data is split by time: the first 80% for training and the last 20% for testing.

1. **Stays the same:** the future speed equals the current speed.
2. **Historical average:** the usual speed for that sensor, weekday and time, learned from training data only.
3. **XGBoost:** uses recent speeds (lags), the historical average, time of day and day of week. One model per horizon, trained on a random sample of 1,000,000 rows.

## Results

Mean absolute error (MAE) in mph on the test set. Lower is better.

| Model | 15 min | 30 min | 60 min |
|---|---|---|---|
| Stays the same | 3.46 | 4.14 | 5.30 |
| Historical average | 4.15 | 4.15 | 4.15 |
| XGBoost | **2.91** | **3.33** | **3.71** |

XGBoost reduces error by about 16%, 20% and 10% compared with the best baseline at each horizon.

## How to run

```bash
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install pandas numpy matplotlib h5py xgboost scikit-learn
python explore.py            # data check, plot and first baseline
python baseline.py           # historical average
python train_xgb.py          # XGBoost
```

## Limitations

- XGBoost skips test rows where the current reading is missing, so it is scored on a slightly different set of rows from the baselines.
- No separate validation set or hyperparameter tuning yet.
- The model does not use the road network, weather or incidents.
- The data is from 2012 and covers only four months.

## Next steps

- Train an LSTM and compare it with XGBoost.
- Serve predictions with FastAPI and show them on a map.
