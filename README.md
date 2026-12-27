# Traffic Speed Predictor

Predicts road traffic speed 15, 30 and 60 minutes ahead, using historical sensor data from Los Angeles.

## Data

METR-LA: speed readings (mph) from 207 sensors, every 5 minutes, from 1 March to 27 June 2012 (34,272 time steps). About 8% of readings are zero and are treated as missing.

The data is not included in this repository. Download `metr-la.h5` using the link in the [DCRNN repository](https://github.com/liyaguang/DCRNN) and place it in a `data/` folder. Also download `data/sensor_graph/distances_la_2012.csv` from the same repository into that folder.

## Approach

The data is split by time: 70% training, 10% validation and 20% test. All models are scored on the same test rows.

1. **Stays the same:** the future speed equals the current speed.
2. **Historical average:** the usual speed for that sensor, weekday and time, learned from training data only.
3. **XGBoost:** one model per horizon, using recent speeds, speed changes over 5 and 15 minutes, the difference from the usual speed, the historical average, time of day, day of week, and readings from the three nearest sensors by road distance in each direction. Settings are chosen on the validation set.

## Results

Mean absolute error (MAE) in mph on the test set. Lower is better.

| Model | 15 min | 30 min | 60 min |
|---|---|---|---|
| Stays the same | 3.46 | 4.14 | 5.30 |
| Historical average | 4.17 | 4.17 | 4.17 |
| XGBoost | **2.88** | **3.28** | **3.65** |

XGBoost reduces error by about 17%, 21% and 12% compared with the best baseline at each horizon.

### During congestion (actual speed below 40 mph)

| Model | 15 min | 30 min | 60 min |
|---|---|---|---|
| Stays the same | **7.20** | 9.49 | 13.20 |
| Historical average | 12.84 | 12.80 | 12.78 |
| XGBoost | 7.29 | **9.38** | **11.25** |

In slow traffic, errors are much higher. XGBoost is about level with "stays the same" at 15 and 30 minutes, and about 12% better at 60 minutes. The overall average hides this.

### Effect of nearby sensors (validation MAE)

| | 15 min | 30 min | 60 min |
|---|---|---|---|
| Without, all rows | 2.74 | 3.12 | 3.52 |
| With, all rows | 2.69 | 3.05 | 3.45 |
| Without, congestion | 7.51 | 9.52 | 11.23 |
| With, congestion | 7.21 | 9.12 | 10.90 |

![Predicted vs actual speed](images/predicted_vs_actual.png)

## How to run

```bash
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python run_all.py            # tuning, results tables and plot
```

## Limitations

- Predictions are often late when traffic slows suddenly.
- Nearby sensors are picked by road distance only, and weather and incidents are not used.
- Only a few hyperparameter settings were tried.
- The data is from 2012 and covers only four months.

## Next steps

- Train an LSTM and compare it with XGBoost.
- Serve predictions with FastAPI and show them on a map.
