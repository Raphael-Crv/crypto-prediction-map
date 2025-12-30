"""
Cryptocurrency Prediction and Clustering Map

A machine learning application that predicts future cryptocurrency returns using XGBoost
and visualizes trading pairs through interactive clustering maps.

Features:
- Fetches real-time crypto data from Binance
- Calculates technical indicators (volatility, RSI, momentum, volume trends)
- Trains XGBoost regression model to predict 7-day returns
- Clusters cryptocurrencies by behavior patterns
- Generates interactive 2D visualization maps

Author: Raphael-Crv
License: MIT
"""

import ccxt
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.cluster import KMeans
import xgboost as xgb
import umap
import plotly.express as px
import warnings

warnings.filterwarnings('ignore')

# Configuration
FIAT_CURRENCY = "USD"
HISTORICAL_DAYS = 90
PREDICTION_WINDOW = 7
N_CLUSTERS = 5
OUTPUT_HTML = "crypto_prediction_map.html"


class CryptoPredictionClustering:
    """
    Machine learning system for cryptocurrency return prediction and behavioral clustering.
    
    Uses technical indicators and XGBoost regression to predict future returns,
    then clusters cryptocurrencies and visualizes them in 2D space using UMAP.
    """
    
    def __init__(self, fiat_currency=FIAT_CURRENCY, historical_days=HISTORICAL_DAYS):
        """
        Initialize the prediction and clustering system.
        
        Args:
            fiat_currency (str): Target fiat currency for trading pairs
            historical_days (int): Number of historical days for feature calculation
        """
        self.fiat_currency = fiat_currency
        self.historical_days = historical_days
        self.exchange = None
        self.model = None
        self.scaler = None
        self._initialize_exchange()
    
    def _initialize_exchange(self):
        """Initialize Binance exchange connection."""
        try:
            self.exchange = ccxt.binance({
                'rateLimit': 1000,
                'enableRateLimit': True,
            })
        except Exception as e:
            print(f"Error initializing Binance exchange: {e}")
            exit(1)
    
    def get_fiat_pairs(self):
        """
        Retrieve all active crypto/fiat trading pairs.
        
        Returns:
            list: Sorted list of trading pair symbols
        """
        try:
            print(f"Fetching {self.fiat_currency} trading pairs...")
            markets = self.exchange.load_markets()
            pairs = [
                symbol for symbol, market in markets.items() 
                if market['quote'] == self.fiat_currency and market['active']
            ]
            print(f"Found {len(pairs)} active pairs\n")
            return sorted(pairs)
        except Exception as e:
            print(f"Error fetching trading pairs: {e}")
            return []
    
    def fetch_ohlcv(self, symbol):
        """
        Fetch OHLCV (Open, High, Low, Close, Volume) data for a symbol.
        
        Args:
            symbol (str): Trading pair symbol
            
        Returns:
            pd.DataFrame: OHLCV data with timestamps, or None if insufficient data
        """
        try:
            lookback = self.historical_days + PREDICTION_WINDOW + 5
            since = self.exchange.milliseconds() - lookback * 24 * 60 * 60 * 1000
            ohlcv = self.exchange.fetch_ohlcv(symbol, '1d', since=since)
            
            if len(ohlcv) < self.historical_days + PREDICTION_WINDOW:
                return None
            
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df.sort_values('timestamp').reset_index(drop=True)
        except:
            return None
    
    def calculate_features(self, prices, volumes):
        """
        Calculate technical indicators and features from price/volume data.
        
        Features include:
        - Relative volatility (%)
        - Average daily return
        - Short/long term momentum
        - Volume statistics and trends
        - RSI (Relative Strength Index)
        - Sharpe-like ratio
        - Trend strength
        
        Args:
            prices (np.ndarray): Array of closing prices
            volumes (np.ndarray): Array of trading volumes
            
        Returns:
            dict: Dictionary of calculated features
        """
        mean_price = np.mean(prices)
        
        # Relative volatility (%)
        squared_deviations = (mean_price - prices) ** 2
        variance = np.sum(squared_deviations) / len(prices)
        volatility = (np.sqrt(variance) / mean_price) * 100 if mean_price > 0 else 0
        
        # Returns
        returns = np.diff(prices) / prices[:-1]
        avg_return = np.mean(returns) * 100
        
        # Momentum indicators
        momentum_7d = (prices[-1] - prices[-7]) / prices[-7] * 100 if len(prices) > 7 else 0
        momentum_30d = (prices[-1] - prices[-30]) / prices[-30] * 100 if len(prices) > 30 else 0
        
        # Volume analysis
        avg_volume = np.mean(volumes)
        volume_std = np.std(volumes)
        recent_vol = volumes[-7:].mean()
        old_vol = volumes[:-7].mean()
        volume_trend = (recent_vol - old_vol) / avg_volume if avg_volume > 0 else 0
        
        # Price range
        price_range = (prices.max() - prices.min()) / mean_price * 100
        
        # RSI calculation
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        rs = gains / losses if losses != 0 else 0
        rsi = 100 - (100 / (1 + rs)) if rs != 0 else 50
        
        # Risk-adjusted return
        sharpe = avg_return / volatility if volatility > 0 else 0
        
        # Trend strength via linear regression
        x = np.arange(len(prices))
        slope = np.polyfit(x, prices, 1)[0]
        trend_strength = (slope / mean_price) * 100 * len(prices)
        
        return {
            'volatility': volatility,
            'avg_return': avg_return,
            'momentum_7d': momentum_7d,
            'momentum_30d': momentum_30d,
            'avg_volume': avg_volume,
            'volume_std': volume_std,
            'volume_trend': volume_trend,
            'price_range': price_range,
            'rsi': rsi,
            'sharpe': sharpe,
            'trend_strength': trend_strength
        }
    
    def calculate_future_return(self, prices, current_idx):
        """
        Calculate future return over prediction window.
        
        Args:
            prices (np.ndarray): Complete price array
            current_idx (int): Current index position
            
        Returns:
            float: Percentage return over prediction window, or None if insufficient data
        """
        if current_idx + PREDICTION_WINDOW >= len(prices):
            return None
        
        current_price = prices[current_idx]
        future_price = prices[current_idx + PREDICTION_WINDOW]
        
        return (future_price - current_price) / current_price * 100
    
    def build_training_dataset(self, pairs):
        """
        Build training dataset using sliding window approach.
        
        Creates multiple samples per cryptocurrency using sliding windows
        to maximize training data while maintaining temporal relationships.
        
        Args:
            pairs (list): List of trading pair symbols
            
        Returns:
            pd.DataFrame: Training dataset with features and target returns
        """
        print(f"Building training dataset from {len(pairs)} pairs...")
        
        training_data = []
        successful_pairs = 0
        
        for i, symbol in enumerate(pairs, 1):
            df = self.fetch_ohlcv(symbol)
            if df is None or len(df) < self.historical_days + PREDICTION_WINDOW:
                continue
            
            successful_pairs += 1
            
            # Sliding window with step size of 1 day
            for idx in range(self.historical_days, len(df) - PREDICTION_WINDOW, 1):
                window = df.iloc[idx - self.historical_days:idx]
                prices = window['close'].values
                volumes = window['volume'].values
                
                features = self.calculate_features(prices, volumes)
                
                all_prices = df['close'].values
                future_return = self.calculate_future_return(all_prices, idx)
                
                if future_return is not None:
                    features['future_return'] = future_return
                    features['symbol'] = symbol.split('/')[0]
                    training_data.append(features)
            
            if (i % 10 == 0):
                print(f"  Progress: {i}/{len(pairs)} pairs | Samples: {len(training_data)}")
        
        print(f"Dataset created: {len(training_data)} samples from {successful_pairs} cryptocurrencies\n")
        
        return pd.DataFrame(training_data)
    
    def train_model(self, df_train):
        """
        Train XGBoost regression model with anti-overfitting measures.
        
        Uses regularization, reduced complexity, and proper train/test split
        to prevent overfitting on limited cryptocurrency data.
        
        Args:
            df_train (pd.DataFrame): Training dataset with features and targets
        """
        print("Training XGBoost regression model...")
        
        feature_cols = ['volatility', 'avg_return', 'momentum_7d', 'momentum_30d',
                       'avg_volume', 'volume_std', 'volume_trend', 'price_range', 
                       'rsi', 'sharpe', 'trend_strength']
        
        X = df_train[feature_cols].values
        y = df_train['future_return'].values
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Feature scaling
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # XGBoost with anti-overfitting hyperparameters
        self.model = xgb.XGBRegressor(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.7,
            colsample_bytree=0.7,
            min_child_weight=5,
            gamma=0.3,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train_scaled, y_train, verbose=False)
        
        # Model evaluation
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        mae_train = mean_absolute_error(y_train, y_pred_train)
        mae_test = mean_absolute_error(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        
        print(f"Model Performance:")
        print(f"  Train - MAE: {mae_train:.2f}% | R²: {r2_train:.3f}")
        print(f"  Test  - MAE: {mae_test:.2f}% | R²: {r2_test:.3f}")
        print(f"  Overfitting gap: {r2_train - r2_test:.3f}")
        
        # Feature importance analysis
        importance_dict = self.model.get_booster().get_score(importance_type='weight')
        
        if importance_dict:
            feature_importance = pd.DataFrame({
                'feature': [feature_cols[int(k.replace('f', ''))] for k in importance_dict.keys()],
                'importance': list(importance_dict.values())
            }).sort_values('importance', ascending=False)
            
            feature_importance['importance'] = feature_importance['importance'] / feature_importance['importance'].sum()
            
            print("\nTop Features:")
            for _, row in feature_importance.head(5).iterrows():
                print(f"  {row['feature']:20s}: {row['importance']:.3f}")
        print()
    
    def predict_current_cryptos(self, pairs):
        """
        Generate predictions for current cryptocurrency data.
        
        Args:
            pairs (list): List of trading pair symbols
            
        Returns:
            pd.DataFrame: Predictions with features and predicted returns
        """
        print("Generating predictions for current data...")
        
        predictions = []
        
        for i, symbol in enumerate(pairs, 1):
            df = self.fetch_ohlcv(symbol)
            if df is None or len(df) < self.historical_days:
                continue
            
            window = df.tail(self.historical_days)
            prices = window['close'].values
            volumes = window['volume'].values
            
            features = self.calculate_features(prices, volumes)
            features['base'] = symbol.split('/')[0]
            features['last_price'] = prices[-1]
            
            feature_cols = ['volatility', 'avg_return', 'momentum_7d', 'momentum_30d',
                           'avg_volume', 'volume_std', 'volume_trend', 'price_range', 
                           'rsi', 'sharpe', 'trend_strength']
            
            X = np.array([features[col] for col in feature_cols]).reshape(1, -1)
            X_scaled = self.scaler.transform(X)
            
            predicted_return = self.model.predict(X_scaled)[0]
            features['predicted_return'] = predicted_return
            
            predictions.append(features)
        
        print(f"Predictions generated for {len(predictions)} cryptocurrencies\n")
        
        return pd.DataFrame(predictions)
    
    def cluster_and_visualize(self, df, output_file=OUTPUT_HTML):
        """
        Perform clustering and create interactive visualization.
        
        Uses K-means clustering on scaled features and UMAP for 2D projection.
        Generates interactive Plotly visualization with color-coded investment scores.
        
        Args:
            df (pd.DataFrame): Prediction data with features
            output_file (str): Output HTML filename
        """
        print("Creating clustering visualization...")
        
        feature_cols = ['volatility', 'avg_return', 'momentum_7d', 'momentum_30d',
                       'avg_volume', 'volume_std', 'volume_trend', 'price_range', 
                       'rsi', 'sharpe', 'trend_strength']
        
        # Feature scaling for clustering
        scaler_cluster = StandardScaler()
        X_scaled = scaler_cluster.fit_transform(df[feature_cols])
        
        # K-means clustering
        kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
        df['cluster'] = kmeans.fit_predict(X_scaled)
        
        # UMAP dimensionality reduction for visualization
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
        embedding = reducer.fit_transform(X_scaled)
        
        df['x'] = embedding[:, 0]
        df['y'] = embedding[:, 1]
        
        # Create interactive scatter plot
        fig = px.scatter(
            df,
            x='x',
            y='y',
            color='predicted_return',
            text='base',
            hover_name='base',
            hover_data={
                'x': False,
                'y': False,
                'predicted_return': ':.2f',
                'volatility': ':.2f',
                'momentum_7d': ':.2f',
                'rsi': ':.1f',
                'cluster': True
            },
            color_continuous_scale='RdYlGn',
            color_continuous_midpoint=0,
            title=f'Cryptocurrency Investment Prediction Map<br>' +
                  f'<sub>{len(df)} cryptocurrencies | {PREDICTION_WINDOW}-day return predictions</sub>'
        )
        
        fig.update_traces(
            textposition='top center',
            textfont_size=8,
            marker=dict(size=12, line=dict(width=1, color='white'))
        )
        
        fig.update_layout(
            width=1400,
            height=900,
            showlegend=True,
            hovermode='closest'
        )
        
        fig.write_html(output_file)
        print(f"Visualization saved to: {output_file}")
        
        # Display analysis
        self._analyze_predictions(df)
    
    def _analyze_predictions(self, df):
        """
        Analyze and display prediction results.
        
        Args:
            df (pd.DataFrame): Prediction data with clusters
        """
        print("\n" + "="*60)
        print("INVESTMENT ANALYSIS")
        print("="*60)
        
        # Top performers
        top_10 = df.nlargest(10, 'predicted_return')
        print(f"\nTop 10 Predicted Returns ({PREDICTION_WINDOW} days):")
        for i, (_, data) in enumerate(top_10.iterrows(), 1):
            print(f"  {i:2d}. {data['base']:8s} {data['predicted_return']:+6.2f}% "
                  f"| Vol: {data['volatility']:4.1f}% | RSI: {data['rsi']:3.0f}")
        
        # Bottom performers
        bottom_10 = df.nsmallest(10, 'predicted_return')
        print(f"\nBottom 10 Predicted Returns:")
        for i, (_, data) in enumerate(bottom_10.iterrows(), 1):
            print(f"  {i:2d}. {data['base']:8s} {data['predicted_return']:+6.2f}% "
                  f"| Vol: {data['volatility']:4.1f}% | RSI: {data['rsi']:3.0f}")
        
        # Cluster analysis
        print(f"\nCluster Analysis:")
        for i in range(N_CLUSTERS):
            cluster_data = df[df['cluster'] == i]
            avg_pred = cluster_data['predicted_return'].mean()
            print(f"  Cluster {i} ({len(cluster_data):2d} cryptos): "
                  f"Avg return {avg_pred:+5.2f}% | "
                  f"Top: {', '.join(cluster_data.nlargest(3, 'predicted_return')['base'].values)}")
        print()
    
    def run(self, output_file=OUTPUT_HTML):
        """
        Execute complete prediction and clustering pipeline.
        
        Args:
            output_file (str): Output HTML filename for visualization
        """
        print("="*60)
        print("CRYPTOCURRENCY PREDICTION & CLUSTERING")
        print("="*60)
        print(f"Configuration:")
        print(f"  Currency: {self.fiat_currency}")
        print(f"  Historical days: {self.historical_days}")
        print(f"  Prediction window: {PREDICTION_WINDOW} days")
        print(f"  Clusters: {N_CLUSTERS}\n")
        
        # Fetch trading pairs
        pairs = self.get_fiat_pairs()
        if not pairs:
            print("No trading pairs found. Exiting.")
            return
        
        # Build training dataset
        df_train = self.build_training_dataset(pairs)
        if len(df_train) < 100:
            print("Insufficient training data. Exiting.")
            return
        
        # Train model
        self.train_model(df_train)
        
        # Generate predictions
        df_predictions = self.predict_current_cryptos(pairs)
        
        # Create visualization
        self.cluster_and_visualize(df_predictions, output_file)
        
        print("="*60)
        print(f"Analysis complete. Open {output_file} to view results.")
        print("="*60)


def main():
    """Main execution function."""
    predictor = CryptoPredictionClustering(
        fiat_currency=FIAT_CURRENCY,
        historical_days=HISTORICAL_DAYS
    )
    predictor.run(output_file=OUTPUT_HTML)


if __name__ == "__main__":
    main()