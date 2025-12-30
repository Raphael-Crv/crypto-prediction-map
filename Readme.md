# Cryptocurrency Prediction & Clustering Map

A machine learning application that predicts future cryptocurrency returns and visualizes trading pairs through interactive behavioral clustering.

## Features

- **Real-time Data**: Fetches live cryptocurrency data from Binance exchange
- **Technical Analysis**: Calculates 11 technical indicators including volatility, RSI, momentum, and volume trends
- **ML Prediction**: XGBoost regression model predicts 7-day returns with anti-overfitting measures
- **Behavioral Clustering**: K-means clustering groups cryptocurrencies by trading behavior
- **Interactive Visualization**: UMAP-based 2D projection with color-coded investment scores
- **Investment Analysis**: Automatic identification of top/bottom performers and cluster characteristics

## Demo

The application generates an interactive HTML map where:
- **Green** = Predicted positive returns (potential buy)
- **Yellow** = Neutral predictions (hold)
- **Red** = Predicted negative returns (avoid)

Hover over any cryptocurrency to view detailed metrics.

## Installation

### Requirements
- Python 3.8+
- pip package manager

### Setup

```bash
# Clone the repository
git clone https://github.com/Raphael-Crv/crypto-prediction-clustering.git
cd crypto-prediction-clustering

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
ccxt>=4.0.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
umap-learn>=0.5.0
plotly>=5.0.0
```

## Usage

### Basic Usage

```bash
python crypto_prediction_clustering.py
```

This will:
1. Fetch USD trading pairs from Binance
2. Build training dataset with 90 days of historical data
3. Train XGBoost model with anti-overfitting regularization
4. Generate predictions for current market conditions
5. Create `crypto_prediction_map.html` with interactive visualization

### Configuration

Edit the constants at the top of the script:

```python
FIAT_CURRENCY = "USD"      # Target currency (USD, EUR, etc.)
HISTORICAL_DAYS = 90       # Days of historical data
PREDICTION_WINDOW = 7      # Prediction horizon in days
N_CLUSTERS = 5             # Number of behavioral clusters
OUTPUT_HTML = "crypto_prediction_map.html"
```

### Programmatic Usage

```python
from crypto_prediction_clustering import CryptoPredictionClustering

# Initialize predictor
predictor = CryptoPredictionClustering(
    fiat_currency="USD",
    historical_days=90
)

# Run full pipeline
predictor.run(output_file="my_crypto_map.html")
```

## Model Architecture

### Features (11 indicators)
1. **Relative Volatility** - Price variance normalized by mean price (%)
2. **Average Return** - Mean daily percentage change
3. **Momentum (7d)** - Short-term price trend
4. **Momentum (30d)** - Long-term price trend  
5. **Average Volume** - Mean trading volume
6. **Volume Std Dev** - Volume volatility
7. **Volume Trend** - Recent vs historical volume
8. **Price Range** - High-low spread (%)
9. **RSI** - Relative Strength Index
10. **Sharpe Ratio** - Risk-adjusted return
11. **Trend Strength** - Linear regression slope

### XGBoost Model
- **Algorithm**: Gradient Boosted Trees (regression)
- **Anti-overfitting**: L1/L2 regularization, reduced depth, subsampling
- **Training**: 80/20 train-test split with feature scaling
- **Performance**: Typical R² ~0.35-0.40 on test set (good for volatile crypto markets)

### Clustering
- **Algorithm**: K-means (5 clusters by default)
- **Dimensionality Reduction**: UMAP for 2D visualization
- **Purpose**: Group cryptocurrencies with similar trading behavior

## Performance Metrics

Typical model performance (may vary):
- **MAE (Test)**: 1.8-2.0% - Average prediction error
- **R² (Test)**: 0.35-0.40 - Explains ~35-40% of variance
- **Overfitting Gap**: 0.40-0.50 - Train R² minus Test R²

Note: Cryptocurrency markets are highly volatile and influenced by external factors (news, regulations, social media), making perfect predictions impossible. The model identifies trends and relative opportunities.

## Output

### Console Output
```
Model Performance:
  Train - MAE: 1.24% | R²: 0.855
  Test  - MAE: 1.84% | R²: 0.365
  Overfitting gap: 0.491

Top Features:
  momentum_7d         : 0.183
  volume_std          : 0.140
  volume_trend        : 0.121

Top 10 Predicted Returns (7 days):
   1. APT      + 3.32% | Vol: 37.9% | RSI:  36
   2. DOT      + 1.99% | Vol: 25.7% | RSI:  39
   ...
```

### HTML Visualization
Interactive Plotly scatter plot with:
- X/Y axes: UMAP projection (abstract dimensions)
- Color: Predicted 7-day return (green = positive, red = negative)
- Size/Labels: Cryptocurrency symbols
- Hover: Detailed metrics for each crypto
- Clusters: Behavioral groupings

## Limitations

- **Not Financial Advice**: This is an educational ML project, not investment advice
- **Prediction Uncertainty**: MAE ~2% means predictions can be off by ±2% on average
- **External Factors**: Cannot account for news, regulations, or market manipulation
- **Historical Data**: Performance based on past patterns, not guaranteed for future
- **Data Availability**: Limited to cryptocurrencies available on Binance

## Use Cases

- **Research**: Study cryptocurrency market behavior and correlations
- **Education**: Learn ML regression, clustering, and technical analysis
- **Portfolio Planning**: Identify potential investment opportunities (use cautiously)
- **Market Analysis**: Understand which cryptos behave similarly

## Technical Details

### Data Collection
- Source: Binance exchange via CCXT library
- Frequency: Daily OHLCV (Open, High, Low, Close, Volume)
- Window: 90+ days of historical data
- Sliding Window: Generates multiple training samples per crypto

### Machine Learning Pipeline
1. **Data Fetching**: Retrieve OHLCV data for all active pairs
2. **Feature Engineering**: Calculate 11 technical indicators
3. **Dataset Creation**: Sliding window approach (overlapping samples)
4. **Preprocessing**: StandardScaler normalization
5. **Training**: XGBoost regression with regularization
6. **Prediction**: Generate forecasts for current market
7. **Clustering**: K-means on scaled features
8. **Visualization**: UMAP projection + Plotly rendering

## Contributing

Contributions welcome! Areas for improvement:
- Additional technical indicators (MACD, Bollinger Bands)
- Sentiment analysis integration (Twitter, Reddit)
- Hyperparameter optimization (GridSearch)
- Backtesting framework
- Multiple prediction windows (1d, 7d, 30d)

## License

MIT License - Feel free to use and modify

## Disclaimer

**This software is for educational purposes only.** Cryptocurrency trading involves significant risk. The predictions made by this model are not financial advice. Always do your own research and never invest more than you can afford to lose.

## Author

**Raphael-Crv**
- GitHub: [@Raphael-Crv](https://github.com/Raphael-Crv)

## Acknowledgments

- Binance for API access via CCXT
- XGBoost developers for the ML library
- UMAP creators for dimensionality reduction
- Plotly team for visualization tools