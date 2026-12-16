# Project 12 - Stock Market Prediction with LSTM

This project was made for the Computer Science laboratory course. The idea of the project is to build an LSTM-based neural network that predicts the daily direction of the S&P 500 index using technical indicators.

## Overview

The model fetches historical S&P 500 data starting from 2010 and computes technical indicators such as RSI, ATR, Bollinger Bands and moving average ratios. Based on these, the LSTM network predicts the next day's logarithmic return. The logarithmic return is used as the target variable instead of raw prices so that the data remains stationary across the entire time range.

## Technologies

- **Runtime:** Python 3.14
- **Deep learning:** PyTorch (LSTM architecture)
- **Data:** yfinance (S&P 500, ticker `^GSPC`)
- **Preprocessing:** NumPy, Pandas, scikit-learn

## Project Structure

```
src/
  dataProcess.py  # Data fetching, feature computation, scaling and sequence creation
  model.py        # StockLSTM architecture
  train.py        # Training loop, validation and learning rate scheduling
  main.py         # Main program: pipeline, training and evaluation
  test_model.pth  # Saved model state
```

## Getting Started

### Requirements

- Python 3.14
- pip

### Installation

```bash
python -m venv venv
source venv/bin/activate
pip install torch numpy pandas scikit-learn yfinance
```

### Training and Evaluating the Model

```bash
cd src
python main.py
```

The program fetches the data automatically, trains the model and prints the results.

## Architecture

| Parameter | Value |
|-----------|-------|
| Model | LSTM |
| Features | 7 |
| Hidden size | 64 |
| Layers | 2 |
| Dropout | 0.2 |
| Sequence length | 60 days |
| Optimizer | Adam |
| Loss function | MSELoss |

## Features

| Feature | Description |
|---------|-------------|
| `RSI` | Relative Strength Index (0–100) |
| `ATR_pct` | Average True Range relative to price |
| `BB_width` | Bollinger Band width relative to SMA_20 |
| `BB_pct` | Price position within the Bollinger Bands (0–1) |
| `EMA_ratio` | EMA_12 / SMA_20, short-term momentum signal |
| `SMA_ratio` | SMA_20 / SMA_50, trend direction signal |
| `Volume_relative` | Daily volume relative to the 20-day average volume |

## Results

| Metric | Result |
|--------|--------|
| Directional accuracy | 56.6% |
| MAE | 0.6456% (logarithmic return) |
| Training loss | ~0.0027 |
| Validation loss | ~0.0018 |
