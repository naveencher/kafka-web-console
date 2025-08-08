"""
Technical Indicators Module

Provides a comprehensive set of technical indicators for trading analysis.
Includes trend, momentum, volatility, and volume indicators.
"""

import pandas as pd
import numpy as np
from typing import Union, Tuple, Optional
import ta


class TechnicalIndicators:
    """Collection of technical indicators for trading analysis."""
    
    @staticmethod
    def sma(data: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average."""
        return data.rolling(window=period).mean()
    
    @staticmethod
    def ema(data: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average."""
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(data: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index.
        
        Args:
            data: Price series (typically close prices)
            period: RSI period (default: 14)
            
        Returns:
            RSI values
        """
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    @staticmethod
    def macd(data: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """
        MACD (Moving Average Convergence Divergence).
        
        Returns:
            DataFrame with MACD line, signal line, and histogram
        """
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return pd.DataFrame({
            'macd': macd_line,
            'signal': signal_line,
            'histogram': histogram
        })
    
    @staticmethod
    def bollinger_bands(data: pd.Series, period: int = 20, std_dev: float = 2) -> pd.DataFrame:
        """
        Bollinger Bands.
        
        Returns:
            DataFrame with upper band, middle band (SMA), and lower band
        """
        middle_band = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()
        
        upper_band = middle_band + (std_dev * std)
        lower_band = middle_band - (std_dev * std)
        
        return pd.DataFrame({
            'upper': upper_band,
            'middle': middle_band,
            'lower': lower_band,
            'bandwidth': upper_band - lower_band,
            'percent_b': (data - lower_band) / (upper_band - lower_band)
        })
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Average True Range - volatility indicator.
        
        Args:
            high: High prices
            low: Low prices
            close: Close prices
            period: ATR period
            
        Returns:
            ATR values
        """
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        return atr
    
    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, 
                   k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
        """
        Stochastic Oscillator.
        
        Returns:
            DataFrame with %K and %D values
        """
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()
        
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        d_percent = k_percent.rolling(window=d_period).mean()
        
        return pd.DataFrame({
            'k': k_percent,
            'd': d_percent
        })
    
    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Average Directional Index - trend strength indicator.
        
        Returns:
            ADX values
        """
        # Calculate directional movement
        plus_dm = high.diff()
        minus_dm = low.diff()
        
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm > 0] = 0
        
        # Calculate true range
        tr = TechnicalIndicators.atr(high, low, close, period=1)
        
        # Calculate directional indicators
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / tr.rolling(window=period).mean())
        minus_di = 100 * (abs(minus_dm).rolling(window=period).mean() / tr.rolling(window=period).mean())
        
        # Calculate ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()
        
        return adx
    
    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        On-Balance Volume - volume indicator.
        
        Returns:
            OBV values
        """
        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        return obv
    
    @staticmethod
    def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        Volume Weighted Average Price.
        
        Returns:
            VWAP values
        """
        typical_price = (high + low + close) / 3
        return (typical_price * volume).cumsum() / volume.cumsum()
    
    @staticmethod
    def fibonacci_retracements(high: float, low: float) -> dict:
        """
        Calculate Fibonacci retracement levels.
        
        Args:
            high: Highest price in the range
            low: Lowest price in the range
            
        Returns:
            Dict with Fibonacci levels
        """
        diff = high - low
        
        return {
            '0.0%': high,
            '23.6%': high - (diff * 0.236),
            '38.2%': high - (diff * 0.382),
            '50.0%': high - (diff * 0.500),
            '61.8%': high - (diff * 0.618),
            '78.6%': high - (diff * 0.786),
            '100.0%': low
        }
    
    @staticmethod
    def pivot_points(high: float, low: float, close: float) -> dict:
        """
        Calculate pivot points for support and resistance.
        
        Returns:
            Dict with pivot points
        """
        pivot = (high + low + close) / 3
        
        return {
            'pivot': pivot,
            'r1': (2 * pivot) - low,
            'r2': pivot + (high - low),
            'r3': high + 2 * (pivot - low),
            's1': (2 * pivot) - high,
            's2': pivot - (high - low),
            's3': low - 2 * (high - pivot)
        }
    
    @staticmethod
    def ichimoku_cloud(high: pd.Series, low: pd.Series, 
                      tenkan: int = 9, kijun: int = 26, senkou_b: int = 52) -> pd.DataFrame:
        """
        Ichimoku Cloud indicator.
        
        Returns:
            DataFrame with Ichimoku components
        """
        # Tenkan-sen (Conversion Line)
        tenkan_sen = (high.rolling(window=tenkan).max() + low.rolling(window=tenkan).min()) / 2
        
        # Kijun-sen (Base Line)
        kijun_sen = (high.rolling(window=kijun).max() + low.rolling(window=kijun).min()) / 2
        
        # Senkou Span A (Leading Span A)
        senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(kijun)
        
        # Senkou Span B (Leading Span B)
        senkou_span_b = ((high.rolling(window=senkou_b).max() + low.rolling(window=senkou_b).min()) / 2).shift(kijun)
        
        # Chikou Span (Lagging Span)
        chikou_span = low.shift(-kijun)
        
        return pd.DataFrame({
            'tenkan_sen': tenkan_sen,
            'kijun_sen': kijun_sen,
            'senkou_span_a': senkou_span_a,
            'senkou_span_b': senkou_span_b,
            'chikou_span': chikou_span
        })
    
    @staticmethod
    def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all major indicators to a DataFrame with OHLCV data.
        
        Args:
            df: DataFrame with columns: open, high, low, close, volume
            
        Returns:
            DataFrame with all indicators added
        """
        # Trend indicators
        df['sma_20'] = TechnicalIndicators.sma(df['close'], 20)
        df['sma_50'] = TechnicalIndicators.sma(df['close'], 50)
        df['sma_200'] = TechnicalIndicators.sma(df['close'], 200)
        df['ema_12'] = TechnicalIndicators.ema(df['close'], 12)
        df['ema_26'] = TechnicalIndicators.ema(df['close'], 26)
        
        # Momentum indicators
        df['rsi'] = TechnicalIndicators.rsi(df['close'])
        
        macd_data = TechnicalIndicators.macd(df['close'])
        df['macd'] = macd_data['macd']
        df['macd_signal'] = macd_data['signal']
        df['macd_histogram'] = macd_data['histogram']
        
        stoch_data = TechnicalIndicators.stochastic(df['high'], df['low'], df['close'])
        df['stoch_k'] = stoch_data['k']
        df['stoch_d'] = stoch_data['d']
        
        # Volatility indicators
        bb_data = TechnicalIndicators.bollinger_bands(df['close'])
        df['bb_upper'] = bb_data['upper']
        df['bb_middle'] = bb_data['middle']
        df['bb_lower'] = bb_data['lower']
        df['bb_bandwidth'] = bb_data['bandwidth']
        df['bb_percent'] = bb_data['percent_b']
        
        df['atr'] = TechnicalIndicators.atr(df['high'], df['low'], df['close'])
        
        # Volume indicators
        df['obv'] = TechnicalIndicators.obv(df['close'], df['volume'])
        df['vwap'] = TechnicalIndicators.vwap(df['high'], df['low'], df['close'], df['volume'])
        
        # Trend strength
        df['adx'] = TechnicalIndicators.adx(df['high'], df['low'], df['close'])
        
        return df


class SignalGenerator:
    """Generate trading signals based on technical indicators."""
    
    @staticmethod
    def golden_cross(short_ma: pd.Series, long_ma: pd.Series) -> pd.Series:
        """
        Golden Cross signal (bullish).
        
        Returns:
            1 for buy signal, 0 otherwise
        """
        return ((short_ma > long_ma) & (short_ma.shift(1) <= long_ma.shift(1))).astype(int)
    
    @staticmethod
    def death_cross(short_ma: pd.Series, long_ma: pd.Series) -> pd.Series:
        """
        Death Cross signal (bearish).
        
        Returns:
            -1 for sell signal, 0 otherwise
        """
        return -((short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))).astype(int)
    
    @staticmethod
    def rsi_signals(rsi: pd.Series, oversold: float = 30, overbought: float = 70) -> pd.Series:
        """
        RSI-based signals.
        
        Returns:
            1 for oversold (buy), -1 for overbought (sell), 0 otherwise
        """
        signals = pd.Series(0, index=rsi.index)
        signals[rsi < oversold] = 1
        signals[rsi > overbought] = -1
        return signals
    
    @staticmethod
    def macd_signals(macd: pd.Series, signal: pd.Series) -> pd.Series:
        """
        MACD crossover signals.
        
        Returns:
            1 for bullish crossover, -1 for bearish crossover, 0 otherwise
        """
        bullish = ((macd > signal) & (macd.shift(1) <= signal.shift(1))).astype(int)
        bearish = -((macd < signal) & (macd.shift(1) >= signal.shift(1))).astype(int)
        return bullish + bearish
    
    @staticmethod
    def bollinger_band_signals(close: pd.Series, upper: pd.Series, lower: pd.Series) -> pd.Series:
        """
        Bollinger Band signals.
        
        Returns:
            1 for lower band touch (buy), -1 for upper band touch (sell), 0 otherwise
        """
        signals = pd.Series(0, index=close.index)
        signals[close <= lower] = 1
        signals[close >= upper] = -1
        return signals