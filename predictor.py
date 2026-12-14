"""Student predictor: replace the example function with your own method.

Students choose, implement and train their own predictor (GBM, MLP, LSTM, etc.).
No architecture, training routine, weights or checkpoint is provided here.
Train separately and load your own artifacts inside this module if needed.
The controller always calls the same two-argument function below.

Use only information available at the start of the target UTC day. The controller
never provides today's actual prices to this function. Feature column order is
defined in price_inputs.py.
"""

import numpy as np
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from price_inputs import FEATURE_COLUMNS
_MODEL_PATH = Path(__file__).parent / "gbm_model.joblib"
_gbm = None   # loaded once, then reused for every day

def predict_prices_ML(day_features, past_seven_days_prices):
    """GBM predictor: 13 features + 7 daily price lags + 7-day mean. 
    Return today's 24 hourly prices in EUR/MWh, ordered 00--23 UTC.

    day_features: NumPy array (24, 13), today's hourly forecast features in
        FEATURE_COLUMNS order from price_inputs.py, available before delivery.
    past_seven_days_prices: NumPy array (7, 24), actual prices in EUR/MWh.
        Row 0 is the oldest day; row 6 is yesterday. Columns are hours 00--23.
    Returns: NumPy array (24,), one finite price per hour. Negatives are allowed.

    Replace this example with your own trained or statistical predictor.
    Keep the function name, signature, shapes and units unchanged. GBM/MLP
    methods may flatten the inputs; sequence models may keep them as arrays.
    Model loading and caching are your implementation choices."""
    # Illustration: average each hour across the previous seven days.
    # This deliberately ignores day_features and requires no training.
    global _gbm
    if _gbm is None:
        _gbm = joblib.load(_MODEL_PATH)
    model, cols = _gbm["model"], _gbm["feature_cols"]

    X = pd.DataFrame(day_features, columns=FEATURE_COLUMNS)
    past = np.asarray(past_seven_days_prices)
    for d in range(1, 8):
        X[f"price_lag_{d}d"] = past[7 - d]          # row 6 = yesterday
    X["price_lag_mean_7d"] = past.mean(axis=0)

    return model.predict(X[cols]).astype(float)     # shape (24,)

def predict_prices_DL(day_features, past_seven_days_prices):
    return np.mean(past_seven_days_prices, axis=0)
