# S&P 500 Market Direction Prediction (Random Forest, Backtesting)

A machine learning project that predicts whether the S&P 500 index will close higher the next day, using a random forest classifier evaluated with a time-series backtest. This started as a Dataquest portfolio project, which I worked through to understand time-series validation and feature engineering for financial data.

This is a methods exercise in backtesting and feature engineering, not a trading strategy. Predicting daily market direction is close to a coin flip, and the results reflect that.

## What it does

- Downloads the full S&P 500 daily price history with `yfinance` (or reads the saved `sp500.csv` if it is present).
- Defines a binary target: whether tomorrow's close is higher than today's.
- Trains a random forest classifier and evaluates it with a **backtest** that trains on the past and predicts forward in steps, so the model never sees future data.
- Engineers features over several horizons (2, 5, 60, 250 and 1000 days): the ratio of the close to its rolling average and the number of recent up days.
- Uses a probability threshold of 0.6, so the model only predicts "up" when it is more confident, trading coverage for precision.

## Results

Precision is the metric of interest (of the days the model predicts "up", how often it is right), because a prediction is only useful if it beats the base rate of up days (about 54%).

| Stage | Precision | Base rate (up days) |
|-------|-----------|--------------------|
| Simple model, single test split | ~0.47 | ~0.54 |
| Backtested baseline model | ~0.53 | ~0.54 |
| Engineered features with 0.6 threshold | ~0.57 | ~0.55 |

The first model does worse than simply assuming the market goes up. Backtesting brings it in line with the base rate, and the engineered features with a stricter threshold give a small edge (about 57% against a 55% base rate). That edge is marginal and would not survive trading costs. Time-ordered data cannot be shuffled or split at random without leaking future information, which is why the backtest trains only on the past at each step.

## How to run

Run `market_prediction.ipynb` with `sp500.csv` in the same folder. It was last run with pandas 2.3 and scikit-learn 1.x.

## Tech stack

Python, pandas, scikit-learn (RandomForestClassifier), yfinance.
