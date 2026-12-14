# EV Charging Optimization with ML Price Forecasting

**Forecasting day-ahead electricity prices to schedule EV charging more cheaply.**
On a full held-out year (2023), our gradient boosting forecaster cut charging cost **30%** compared with a 7-day-average baseline, closing **76% of the gap** to a schedule with perfect knowledge of prices.

*Columbia University, IEOR 4010 final project (Fall 2026) · Priya Pradhan & Katherine Hsu*

---

## The problem

A parking lot with **10 EV charging ports** pays a different electricity price every hour. Vehicles arrive and leave at different times, each needing a certain amount of energy. A scheduler can charge cheaply only if it knows **tomorrow's prices in advance**, so better forecasts lead to lower charging cost.

**Our task:** predict tomorrow's 24 hourly prices (EUR/MWh) using only information available before the day starts. Then pass those forecasts to an EV charging scheduler built on the [EV2Gym](https://github.com/StavrosOrf/EV2Gym) simulator.

## Data and features

- **Target:** hourly day-ahead electricity price (EUR/MWh)
- **13 forecast features per hour:** hour, weekday, seasonality (sin/cos of the year), holidays, temperature, load, wind, solar, gas price, carbon price, available capacity, net imports
- **Price history:** actual prices for the previous 7 days
- **No look-ahead:** all features are forecasts issued before the target day, and all splits are in time order

## Models

### 1. Gradient boosting (scikit-learn `HistGradientBoostingRegressor`)
- **Inputs:** the 13 features plus the same-hour price on each of the last 7 days and their 7-day mean
- **Tuning:** grid search over learning rate, depth, leaf count and minimum leaf size, using **5-fold time-series cross-validation** (`TimeSeriesSplit`) to avoid leaking future data
- **Best settings:** learning rate 0.03, 15 max leaf nodes, 20 min samples per leaf, no depth limit

### 2. Neural network (PyTorch MLP)
- **Inputs:** 480 values (24 hours × 13 features + 7 days × 24 prices), standardized with training-set statistics only
- **Architecture:** 480 → 128 → 64 → 24, with ReLU and 20% dropout. 71K parameters, kept small because there are only about 760 training days.
- **Training:** AdamW (lr 1e-3, weight decay 1e-4), MSE loss, early stopping on validation loss (patience 20)

## Results: held-out 2023 test year

Each forecaster drives the same EV charging scheduler over January 11 – December 31, 2023.

| Price forecast | Price MSE | Schedule cost | Gap closed* |
|---|---:|---:|---:|
| Perfect foresight (optimal) | 0.00 | 949.59 | 100.0% |
| Charge as fast as possible (no forecast) | – | 3,897.47 | −378.4% |
| 7-day average (baseline) | 4,126.15 | 1,565.78 | 0.0% |
| **Gradient boosting (ours)** | **855.27** | **1,097.59** | **76.0%** |
| PyTorch MLP (ours) | 1,241.93 | 1,212.51 | 57.3% |

\*Share of the cost gap between the 7-day-average baseline and perfect foresight that each method closes.

**Takeaways**
- Gradient boosting cut price error **79%** and charging cost **30%** vs. the baseline
- The MLP cut price error **70%** and charging cost **23%**
- On this small tabular dataset (about 760 training days), gradient boosting beat the neural network on both measures

| Gradient boosting: error by boosting iteration | MLP: loss per epoch (early stopping at epoch 13) |
|---|---|
| ![GBM training error](results/gbm_training_error.png) | ![MLP loss](results/mlp_loss.png) |

## Also in this project: an LLM agent

We also built an agent with **Google ADK** and **Gemini on Vertex AI** that answers questions about a day's charging schedule. It calls EV2Gym simulation tools to compare charging strategies on profit, unmet energy and peak grid power, and it answers only with numbers the tools return.

## Repository contents

| File | What it is |
|---|---|
| `GBMandMLP.ipynb` | Feature engineering, model training, tuning and evaluation for both models |
| `predictor.py` | Loads the trained models and returns 24 hourly price forecasts for the scheduler |
| `results/` | Final results table and training plots |
| `requirements.txt` | Python dependencies |

**Note:** the course dataset, the EV2Gym evaluation harness and other course-provided files aren't included here, so the notebook won't run as-is. This repo is meant to show the modeling approach and results.

## Tools

Python · pandas · NumPy · scikit-learn · PyTorch · Matplotlib · EV2Gym · Google ADK · Vertex AI
