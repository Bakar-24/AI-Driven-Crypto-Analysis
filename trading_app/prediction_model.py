"""
Enhanced Trading Prediction Model
Focused on MACD, RSI, EMA, Support/Resistance with 3-tier entry system
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class EnhancedTradingPredictor:
    """
    Focused trading predictor using MACD, RSI, EMA, and S/R levels
    """
    
    # Popular trading pairs
    POPULAR_TICKERS = [
        'BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD',
        'SOL-USD', 'DOGE-USD', 'DOT-USD', 'MATIC-USD', 'AVAX-USD',
        'LINK-USD', 'UNI-USD', 'ATOM-USD', 'LTC-USD', 'BCH-USD',
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA'
    ]
    
    def __init__(self):
        self.support_levels = []
        self.resistance_levels = []
        
    def fetch_data(self, ticker, period='1y', interval='1d'):
        """
        Fetch historical data with improved error handling
        """
        try:
            stock = yf.Ticker(ticker)
            data = stock.history(period=period, interval=interval, auto_adjust=True)
            
            if data.empty:
                # Try alternate date range method
                period_days = {
                    '1mo': 30, '3mo': 90, '6mo': 180, 
                    '1y': 365, '2y': 730, '5y': 1825
                }
                days = period_days.get(period, 365)
                end_date = datetime.now()
                start_date = end_date - timedelta(days=days)
                data = stock.history(start=start_date, end=end_date, interval=interval, auto_adjust=True)
            
            if data.empty:
                raise ValueError(f"No data available for {ticker}")
            
            # Validate required columns
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing = [col for col in required_columns if col not in data.columns]
            if missing:
                raise ValueError(f"Missing columns: {missing}")
            
            data = data.dropna(subset=['Close', 'Volume'])
            
            if len(data) < 50:
                raise ValueError(f"Insufficient data: {len(data)} points (need 50+)")
            
            return data
            
        except Exception as e:
            error_msg = str(e)
            if "delisted" in error_msg.lower() or "not found" in error_msg.lower():
                raise ValueError(f"Invalid ticker '{ticker}'. Use format like 'BTC-USD' for crypto or 'AAPL' for stocks")
            raise ValueError(f"Error fetching data: {error_msg}")
    
    def calculate_ema(self, df, periods=[9, 21, 50, 200]):
        """
        Calculate Exponential Moving Averages
        """
        data = df.copy()
        
        for period in periods:
            if len(data) >= period:
                data[f'EMA_{period}'] = data['Close'].ewm(span=period, adjust=False).mean()
            else:
                # Use shorter EMA as fallback
                fallback = min(periods)
                data[f'EMA_{period}'] = data['Close'].ewm(span=fallback, adjust=False).mean()
        
        return data
    
    def calculate_rsi(self, df, period=14):
        """
        Calculate Relative Strength Index
        """
        data = df.copy()
        delta = data['Close'].diff()
        
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / (loss + 1e-10)
        data['RSI'] = 100 - (100 / (1 + rs))
        
        return data
    
    def calculate_macd(self, df, fast=12, slow=26, signal=9):
        """
        Calculate MACD (Moving Average Convergence Divergence)
        """
        data = df.copy()
        
        # Calculate EMAs for MACD
        ema_fast = data['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = data['Close'].ewm(span=slow, adjust=False).mean()
        
        # MACD line
        data['MACD'] = ema_fast - ema_slow
        
        # Signal line
        data['MACD_Signal'] = data['MACD'].ewm(span=signal, adjust=False).mean()
        
        # MACD Histogram
        data['MACD_Hist'] = data['MACD'] - data['MACD_Signal']
        
        return data
    
    def calculate_support_resistance(self, df, window=20, num_levels=3):
        """
        Calculate Support and Resistance levels using swing highs/lows
        """
        data = df.copy()
        
        # Find swing highs and lows
        data['Swing_High'] = data['High'].rolling(window=window, center=True).max()
        data['Swing_Low'] = data['Low'].rolling(window=window, center=True).min()
        
        # Identify actual swing points
        data['Is_Swing_High'] = (data['High'] == data['Swing_High'])
        data['Is_Swing_Low'] = (data['Low'] == data['Swing_Low'])
        
        # Extract recent swing points
        recent_data = data.tail(100)  # Look at last 100 periods
        
        # Get resistance levels (swing highs)
        swing_highs = recent_data[recent_data['Is_Swing_High']]['High'].values
        # Get support levels (swing lows)
        swing_lows = recent_data[recent_data['Is_Swing_Low']]['Low'].values
        
        # Cluster similar levels (within 1% of each other)
        def cluster_levels(levels, tolerance=0.01):
            if len(levels) == 0:
                return []
            
            levels = sorted(levels, reverse=True)
            clusters = []
            current_cluster = [levels[0]]
            
            for level in levels[1:]:
                if abs(level - current_cluster[0]) / current_cluster[0] <= tolerance:
                    current_cluster.append(level)
                else:
                    clusters.append(np.mean(current_cluster))
                    current_cluster = [level]
            
            clusters.append(np.mean(current_cluster))
            return clusters[:num_levels]
        
        self.resistance_levels = cluster_levels(swing_highs)
        self.support_levels = cluster_levels(swing_lows, tolerance=0.01)
        self.support_levels.reverse()  # Lowest to highest
        
        # Add to dataframe for reference
        data['Nearest_Resistance'] = min(self.resistance_levels) if self.resistance_levels else data['High'].max()
        data['Nearest_Support'] = max(self.support_levels) if self.support_levels else data['Low'].min()
        
        return data
    
    def calculate_all_indicators(self, df):
        """
        Calculate all required indicators
        """
        data = df.copy()
        
        # Calculate each indicator
        data = self.calculate_ema(data)
        data = self.calculate_rsi(data)
        data = self.calculate_macd(data)
        data = self.calculate_support_resistance(data)
        
        # Add price change
        data['Price_Change'] = data['Close'].pct_change() * 100
        
        # Replace inf values
        data = data.replace([np.inf, -np.inf], np.nan)
        
        return data
    
    def generate_signal_with_tiers(self, df):
        """
        Generate 3-tier entry/exit signals with confidence scoring
        """
        latest = df.iloc[-1]
        current_price = latest['Close']
        
        # Initialize scores
        buy_score = 0
        sell_score = 0
        
        # --- RSI Analysis (Weight: 30) ---
        rsi = latest['RSI']
        if not np.isnan(rsi):
            if rsi < 25:  # Extremely oversold
                buy_score += 30
            elif rsi < 35:  # Oversold
                buy_score += 20
            elif rsi < 45:  # Slightly oversold
                buy_score += 10
            elif rsi > 75:  # Extremely overbought
                sell_score += 30
            elif rsi > 65:  # Overbought
                sell_score += 20
            elif rsi > 55:  # Slightly overbought
                sell_score += 10
        
        # --- MACD Analysis (Weight: 30) ---
        macd = latest['MACD']
        macd_signal = latest['MACD_Signal']
        macd_hist = latest['MACD_Hist']
        
        if not np.isnan(macd) and not np.isnan(macd_signal):
            # Bullish crossover
            if macd > macd_signal and macd_hist > 0:
                if macd_hist > 0.1:  # Strong momentum
                    buy_score += 30
                else:
                    buy_score += 20
            # Bearish crossover
            elif macd < macd_signal and macd_hist < 0:
                if macd_hist < -0.1:  # Strong momentum
                    sell_score += 30
                else:
                    sell_score += 20
        
        # --- EMA Analysis (Weight: 25) ---
        ema_9 = latest.get('EMA_9', current_price)
        ema_21 = latest.get('EMA_21', current_price)
        ema_50 = latest.get('EMA_50', current_price)
        
        # Golden cross pattern
        if ema_9 > ema_21 > ema_50:
            buy_score += 25
        # Death cross pattern
        elif ema_9 < ema_21 < ema_50:
            sell_score += 25
        # Partial alignment
        elif ema_9 > ema_21:
            buy_score += 15
        elif ema_9 < ema_21:
            sell_score += 15
        
        # --- Support/Resistance Analysis (Weight: 15) ---
        nearest_support = latest.get('Nearest_Support', current_price * 0.95)
        nearest_resistance = latest.get('Nearest_Resistance', current_price * 1.05)
        
        # Distance from support/resistance
        distance_to_support = abs(current_price - nearest_support) / current_price
        distance_to_resistance = abs(current_price - nearest_resistance) / current_price
        
        if distance_to_support < 0.02:  # Within 2% of support
            buy_score += 15
        elif distance_to_support < 0.05:  # Within 5% of support
            buy_score += 10
        
        if distance_to_resistance < 0.02:  # Within 2% of resistance
            sell_score += 15
        elif distance_to_resistance < 0.05:  # Within 5% of resistance
            sell_score += 10
        
        # --- Determine Signal and Tier ---
        total_score = buy_score - sell_score
        max_score = 100
        
        # Normalize to 0-100 confidence
        confidence = ((total_score / max_score) + 1) * 50
        confidence = max(0, min(100, confidence))
        
        # Determine signal and tier
        if confidence >= 75:
            signal = 'BUY'
            tier = 1  # Strong buy
            tier_name = 'STRONG BUY'
        elif confidence >= 60:
            signal = 'BUY'
            tier = 2  # Moderate buy
            tier_name = 'MODERATE BUY'
        elif confidence >= 50:
            signal = 'BUY'
            tier = 3  # Weak buy
            tier_name = 'WEAK BUY'
        elif confidence >= 40:
            signal = 'HOLD'
            tier = 0
            tier_name = 'HOLD'
        elif confidence >= 30:
            signal = 'SELL'
            tier = 3  # Weak sell
            tier_name = 'WEAK SELL'
        elif confidence >= 20:
            signal = 'SELL'
            tier = 2  # Moderate sell
            tier_name = 'MODERATE SELL'
        else:
            signal = 'SELL'
            tier = 1  # Strong sell
            tier_name = 'STRONG SELL'
        
        return {
            'signal': signal,
            'tier': tier,
            'tier_name': tier_name,
            'confidence': confidence,
            'buy_score': buy_score,
            'sell_score': sell_score
        }
    
    def calculate_three_tier_entries(self, df, signal_info):
        """
        Calculate 3-tier entry and exit points with fixed 5% position sizing
        """
        latest = df.iloc[-1]
        current_price = latest['Close']
        signal = signal_info['signal']
        tier = signal_info['tier']
        
        # Fixed position sizing: 5% total split across tiers
        if signal == 'BUY':
            if tier == 1:  # Strong buy - aggressive entry
                entries = [
                    {'price': current_price * 0.995, 'size': 2.0, 'label': 'Entry 1 (Aggressive)'},
                    {'price': current_price * 0.985, 'size': 2.0, 'label': 'Entry 2 (Scale)'},
                    {'price': current_price * 0.970, 'size': 1.0, 'label': 'Entry 3 (Deep Dip)'}
                ]
                exits = [
                    {'price': current_price * 1.03, 'size': 1.5, 'label': 'Exit 1 (Quick)'},
                    {'price': current_price * 1.06, 'size': 2.0, 'label': 'Exit 2 (Target)'},
                    {'price': current_price * 1.10, 'size': 1.5, 'label': 'Exit 3 (Moon)'}
                ]
                stop_loss = current_price * 0.96
                
            elif tier == 2:  # Moderate buy - balanced
                entries = [
                    {'price': current_price * 0.990, 'size': 1.5, 'label': 'Entry 1 (Current)'},
                    {'price': current_price * 0.975, 'size': 2.0, 'label': 'Entry 2 (Dip)'},
                    {'price': current_price * 0.955, 'size': 1.5, 'label': 'Entry 3 (Deep)'}
                ]
                exits = [
                    {'price': current_price * 1.04, 'size': 1.5, 'label': 'Exit 1 (Safe)'},
                    {'price': current_price * 1.07, 'size': 2.0, 'label': 'Exit 2 (Target)'},
                    {'price': current_price * 1.12, 'size': 1.5, 'label': 'Exit 3 (Stretch)'}
                ]
                stop_loss = current_price * 0.95
                
            else:  # Weak buy - conservative
                entries = [
                    {'price': current_price * 0.985, 'size': 1.0, 'label': 'Entry 1 (Wait)'},
                    {'price': current_price * 0.970, 'size': 2.0, 'label': 'Entry 2 (Confirm)'},
                    {'price': current_price * 0.950, 'size': 2.0, 'label': 'Entry 3 (Value)'}
                ]
                exits = [
                    {'price': current_price * 1.05, 'size': 2.0, 'label': 'Exit 1 (Quick)'},
                    {'price': current_price * 1.08, 'size': 2.0, 'label': 'Exit 2 (Safe)'},
                    {'price': current_price * 1.15, 'size': 1.0, 'label': 'Exit 3 (Bonus)'}
                ]
                stop_loss = current_price * 0.94
                
        elif signal == 'SELL':
            if tier == 1:  # Strong sell
                entries = [
                    {'price': current_price * 1.005, 'size': 2.0, 'label': 'Exit 1 (Immediate)'},
                    {'price': current_price * 1.015, 'size': 2.0, 'label': 'Exit 2 (Bounce)'},
                    {'price': current_price * 1.030, 'size': 1.0, 'label': 'Exit 3 (Rally)'}
                ]
                exits = entries  # For sells, entries are exits
                stop_loss = current_price * 1.04
                
            elif tier == 2:  # Moderate sell
                entries = [
                    {'price': current_price * 1.010, 'size': 1.5, 'label': 'Exit 1 (Current)'},
                    {'price': current_price * 1.025, 'size': 2.0, 'label': 'Exit 2 (Pump)'},
                    {'price': current_price * 1.045, 'size': 1.5, 'label': 'Exit 3 (Peak)'}
                ]
                exits = entries
                stop_loss = current_price * 1.05
                
            else:  # Weak sell
                entries = [
                    {'price': current_price * 1.015, 'size': 1.0, 'label': 'Exit 1 (Wait)'},
                    {'price': current_price * 1.030, 'size': 2.0, 'label': 'Exit 2 (Confirm)'},
                    {'price': current_price * 1.050, 'size': 2.0, 'label': 'Exit 3 (Top)'}
                ]
                exits = entries
                stop_loss = current_price * 1.06
                
        else:  # HOLD
            entries = [
                {'price': current_price * 0.98, 'size': 1.67, 'label': 'Entry 1 (Dip)'},
                {'price': current_price * 0.95, 'size': 1.67, 'label': 'Entry 2 (Drop)'},
                {'price': current_price * 0.92, 'size': 1.66, 'label': 'Entry 3 (Crash)'}
            ]
            exits = [
                {'price': current_price * 1.03, 'size': 1.67, 'label': 'Exit 1'},
                {'price': current_price * 1.06, 'size': 1.67, 'label': 'Exit 2'},
                {'price': current_price * 1.09, 'size': 1.66, 'label': 'Exit 3'}
            ]
            stop_loss = current_price * 0.94
        
        # Calculate risk/reward
        avg_entry = np.mean([e['price'] for e in entries])
        avg_exit = np.mean([e['price'] for e in exits])
        risk = abs(avg_entry - stop_loss)
        reward = abs(avg_exit - avg_entry)
        risk_reward = reward / risk if risk > 0 else 1
        
        return {
            'entries': entries,
            'exits': exits,
            'stop_loss': stop_loss,
            'total_position_size': 5.0,  # Fixed 5%
            'risk_reward': risk_reward,
            'avg_entry': avg_entry,
            'avg_exit': avg_exit
        }
    
    def predict(self, ticker, period='1y', interval='1d'):
        """
        Main prediction function with 3-tier entry/exit system
        """
        # Fetch and process data
        df = self.fetch_data(ticker, period, interval)
        df = self.calculate_all_indicators(df)
        df = df.dropna()
        
        if len(df) < 30:
            raise ValueError(f"Insufficient data after processing: {len(df)} points")
        
        # Generate signals
        signal_info = self.generate_signal_with_tiers(df)
        
        # Calculate entry/exit points
        trade_plan = self.calculate_three_tier_entries(df, signal_info)
        
        # Get latest data
        latest = df.iloc[-1]
        
        # Compile results
        results = {
            'ticker': ticker,
            'timestamp': datetime.now().isoformat(),
            'current_price': float(latest['Close']),
            'signal': signal_info['signal'],
            'tier': signal_info['tier'],
            'tier_name': signal_info['tier_name'],
            'confidence': float(signal_info['confidence']),
            'indicators': {
                'RSI': float(latest['RSI']) if not np.isnan(latest['RSI']) else 50,
                'MACD': float(latest['MACD']) if not np.isnan(latest['MACD']) else 0,
                'MACD_Signal': float(latest['MACD_Signal']) if not np.isnan(latest['MACD_Signal']) else 0,
                'MACD_Hist': float(latest['MACD_Hist']) if not np.isnan(latest['MACD_Hist']) else 0,
                'EMA_9': float(latest.get('EMA_9', latest['Close'])),
                'EMA_21': float(latest.get('EMA_21', latest['Close'])),
                'EMA_50': float(latest.get('EMA_50', latest['Close'])),
                'EMA_200': float(latest.get('EMA_200', latest['Close']))
            },
            'support_resistance': {
                'support_levels': [float(s) for s in self.support_levels],
                'resistance_levels': [float(r) for r in self.resistance_levels],
                'nearest_support': float(latest.get('Nearest_Support', latest['Close'] * 0.95)),
                'nearest_resistance': float(latest.get('Nearest_Resistance', latest['Close'] * 1.05))
            },
            'trade_plan': {
                'entries': trade_plan['entries'],
                'exits': trade_plan['exits'],
                'stop_loss': float(trade_plan['stop_loss']),
                'position_size': trade_plan['total_position_size'],
                'risk_reward': float(trade_plan['risk_reward']),
                'avg_entry': float(trade_plan['avg_entry']),
                'avg_exit': float(trade_plan['avg_exit'])
            },
            'historical_prices': df['Close'].tail(60).tolist()
        }
        
        return results
    
    @classmethod
    def get_popular_tickers(cls):
        """
        Return list of popular tickers
        """
        return cls.POPULAR_TICKERS