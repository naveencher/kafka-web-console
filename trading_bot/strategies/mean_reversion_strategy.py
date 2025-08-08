"""
Mean Reversion Trading Strategy

Implements a mean reversion strategy that identifies and trades
price deviations from statistical means.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime

from .base_strategy import BaseStrategy, Signal, Position
from ..indicators.technical_indicators import TechnicalIndicators


class MeanReversionStrategy(BaseStrategy):
    """
    Mean reversion trading strategy implementation.
    
    This strategy uses Bollinger Bands, RSI, and statistical measures
    to identify oversold/overbought conditions and trade reversions to the mean.
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Strategy-specific parameters
        strategy_config = config.get('strategies', {}).get('mean_reversion', {})
        self.bb_period = strategy_config.get('bb_period', 20)
        self.bb_std = strategy_config.get('bb_std', 2)
        self.deviation_threshold = strategy_config.get('deviation_threshold', 2.5)
        self.lookback_period = strategy_config.get('lookback_period', 100)
        
        # Risk parameters
        self.stop_loss_pct = config.get('risk_management', {}).get('stop_loss', 3.0) / 100
        self.take_profit_pct = config.get('risk_management', {}).get('take_profit', 6.0) / 100
        
        # Z-score parameters
        self.zscore_entry_threshold = 2.0
        self.zscore_exit_threshold = 0.5
        
    def generate_signals(self, data: pd.DataFrame, symbol: str) -> Optional[Signal]:
        """
        Generate mean reversion trading signals.
        
        Args:
            data: DataFrame with OHLCV data and indicators
            symbol: Trading symbol
            
        Returns:
            Signal object or None
        """
        if len(data) < self.lookback_period:
            return None
        
        # Calculate indicators if not present
        if 'bb_upper' not in data.columns:
            bb_data = TechnicalIndicators.bollinger_bands(data['close'], self.bb_period, self.bb_std)
            data['bb_upper'] = bb_data['upper']
            data['bb_middle'] = bb_data['middle']
            data['bb_lower'] = bb_data['lower']
            data['bb_percent'] = bb_data['percent_b']
        
        if 'rsi' not in data.columns:
            data['rsi'] = TechnicalIndicators.rsi(data['close'], 14)
        
        # Calculate z-score
        data['zscore'] = self._calculate_zscore(data['close'], self.lookback_period)
        
        # Get latest data
        current = data.iloc[-1]
        prev = data.iloc[-2]
        
        # Check for existing position
        has_position = symbol in self.positions
        
        if not has_position:
            # Look for extreme deviations to enter positions
            
            # Buy signal - price significantly below mean
            buy_conditions = [
                # Price below lower Bollinger Band
                current['close'] <= current['bb_lower'],
                # Z-score indicates oversold
                current['zscore'] <= -self.zscore_entry_threshold,
                # RSI oversold
                current['rsi'] < 30,
                # Price starting to reverse (momentum shift)
                current['close'] > prev['close'],
                # Not in strong downtrend
                self._check_trend_filter(data, 'buy')
            ]
            
            signal_strength = sum(buy_conditions) / len(buy_conditions)
            
            if signal_strength >= 0.6:
                # Calculate dynamic stop loss based on ATR
                atr = TechnicalIndicators.atr(data['high'], data['low'], data['close'], 14).iloc[-1]
                stop_loss = current['close'] - (2 * atr)
                take_profit = current['bb_middle']  # Target the mean
                
                return Signal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    action='buy',
                    strength=signal_strength,
                    price=current['close'],
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=self._calculate_confidence(data, 'buy'),
                    metadata={
                        'zscore': current['zscore'],
                        'bb_percent': current['bb_percent'],
                        'rsi': current['rsi'],
                        'distance_from_mean': (current['close'] - current['bb_middle']) / current['bb_middle']
                    }
                )
            
            # Sell signal (short) - price significantly above mean
            sell_conditions = [
                # Price above upper Bollinger Band
                current['close'] >= current['bb_upper'],
                # Z-score indicates overbought
                current['zscore'] >= self.zscore_entry_threshold,
                # RSI overbought
                current['rsi'] > 70,
                # Price starting to reverse
                current['close'] < prev['close'],
                # Not in strong uptrend
                self._check_trend_filter(data, 'sell')
            ]
            
            signal_strength = sum(sell_conditions) / len(sell_conditions)
            
            if signal_strength >= 0.6:
                # Calculate dynamic stop loss based on ATR
                atr = TechnicalIndicators.atr(data['high'], data['low'], data['close'], 14).iloc[-1]
                stop_loss = current['close'] + (2 * atr)
                take_profit = current['bb_middle']  # Target the mean
                
                return Signal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    action='sell',
                    strength=signal_strength,
                    price=current['close'],
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=self._calculate_confidence(data, 'sell'),
                    metadata={
                        'zscore': current['zscore'],
                        'bb_percent': current['bb_percent'],
                        'rsi': current['rsi'],
                        'distance_from_mean': (current['close'] - current['bb_middle']) / current['bb_middle']
                    }
                )
        
        else:
            # Exit existing position
            position = self.positions[symbol]
            
            if position.side == 'long':
                # Exit long position
                exit_conditions = [
                    # Price returned to mean
                    current['close'] >= current['bb_middle'],
                    # Z-score normalized
                    abs(current['zscore']) <= self.zscore_exit_threshold,
                    # Take profit reached
                    current['close'] >= position.take_profit if position.take_profit else False,
                    # RSI no longer oversold
                    current['rsi'] > 50
                ]
            else:
                # Exit short position
                exit_conditions = [
                    # Price returned to mean
                    current['close'] <= current['bb_middle'],
                    # Z-score normalized
                    abs(current['zscore']) <= self.zscore_exit_threshold,
                    # Take profit reached
                    current['close'] <= position.take_profit if position.take_profit else False,
                    # RSI no longer overbought
                    current['rsi'] < 50
                ]
            
            signal_strength = sum(exit_conditions) / len(exit_conditions)
            
            if signal_strength >= 0.5:
                action = 'sell' if position.side == 'long' else 'buy'
                return Signal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    action=action,
                    strength=signal_strength,
                    price=current['close'],
                    confidence=self._calculate_confidence(data, action),
                    metadata={
                        'zscore': current['zscore'],
                        'profit_pct': (current['close'] - position.entry_price) / position.entry_price
                    }
                )
        
        return None
    
    def calculate_position_size(self, signal: Signal, portfolio_value: float, 
                              current_positions: Dict[str, Position]) -> float:
        """
        Calculate position size based on volatility and signal strength.
        
        Args:
            signal: Trading signal
            portfolio_value: Current portfolio value
            current_positions: Current open positions
            
        Returns:
            Position size (quantity)
        """
        # Maximum risk per trade
        max_risk_per_trade = self.config.get('risk_management', {}).get('max_risk_per_trade', 2.0) / 100
        
        # Calculate position value based on Kelly Criterion
        win_rate = self.performance_metrics.get('win_rate', 0.5)
        avg_win = abs(self.performance_metrics.get('avg_win', 0.06))
        avg_loss = abs(self.performance_metrics.get('avg_loss', 0.03))
        
        if avg_loss > 0:
            kelly_fraction = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
            kelly_fraction = max(0, min(kelly_fraction, 0.25))  # Cap at 25%
        else:
            kelly_fraction = 0.1
        
        # Adjust by signal strength and confidence
        position_fraction = kelly_fraction * signal.strength * signal.confidence
        position_value = portfolio_value * min(position_fraction, max_risk_per_trade)
        
        # Apply maximum position limits
        max_positions = self.config.get('trading', {}).get('max_positions', 3)
        if len(current_positions) >= max_positions:
            return 0.0
        
        # Calculate quantity
        quantity = position_value / signal.price
        
        return round(quantity, 8)
    
    def _check_exit_conditions(self, position: Position, current_data: pd.Series) -> Tuple[bool, str]:
        """
        Check mean reversion-specific exit conditions.
        
        Returns:
            Tuple of (should_exit, reason)
        """
        # Check if price has reverted to mean
        if 'bb_middle' in current_data:
            if position.side == 'long' and current_data['close'] >= current_data['bb_middle']:
                return True, "mean_reversion_complete"
            elif position.side == 'short' and current_data['close'] <= current_data['bb_middle']:
                return True, "mean_reversion_complete"
        
        # Check if z-score has normalized
        if 'zscore' in current_data and abs(current_data['zscore']) < 0.5:
            return True, "zscore_normalized"
        
        # Time-based exit for positions that don't revert
        if hasattr(position, 'entry_time'):
            holding_period = (datetime.now() - position.entry_time).days
            max_holding_days = 10  # Mean reversion should happen relatively quickly
            
            if holding_period > max_holding_days:
                return True, "max_holding_period"
        
        return False, ""
    
    def _calculate_zscore(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate z-score for a series."""
        rolling_mean = series.rolling(window=period).mean()
        rolling_std = series.rolling(window=period).std()
        zscore = (series - rolling_mean) / rolling_std
        return zscore
    
    def _check_trend_filter(self, data: pd.DataFrame, action: str) -> bool:
        """
        Check if the overall trend supports the mean reversion trade.
        Avoid trading against strong trends.
        """
        # Calculate longer-term trend
        if len(data) < 200:
            return True  # Not enough data, allow trade
        
        sma_50 = TechnicalIndicators.sma(data['close'], 50).iloc[-1]
        sma_200 = TechnicalIndicators.sma(data['close'], 200).iloc[-1]
        current_price = data['close'].iloc[-1]
        
        if action == 'buy':
            # For buy signals, avoid if in strong downtrend
            return not (current_price < sma_50 < sma_200)
        else:
            # For sell signals, avoid if in strong uptrend
            return not (current_price > sma_50 > sma_200)
    
    def _calculate_confidence(self, data: pd.DataFrame, action: str) -> float:
        """
        Calculate confidence level for mean reversion signals.
        
        Args:
            data: Market data
            action: 'buy' or 'sell'
            
        Returns:
            Confidence level (0-1)
        """
        confidence_factors = []
        current = data.iloc[-1]
        
        # Bollinger Band position
        if 'bb_percent' in current:
            if action == 'buy':
                # Lower values are better for buy
                bb_confidence = 1.0 - min(1.0, max(0.0, current['bb_percent']))
            else:
                # Higher values are better for sell
                bb_confidence = min(1.0, max(0.0, current['bb_percent']))
            confidence_factors.append(bb_confidence)
        
        # Z-score strength
        if 'zscore' in current:
            zscore_abs = abs(current['zscore'])
            if zscore_abs > 2:
                confidence_factors.append(0.9)
            elif zscore_abs > 1.5:
                confidence_factors.append(0.7)
            else:
                confidence_factors.append(0.5)
        
        # RSI confirmation
        if 'rsi' in current:
            if action == 'buy' and current['rsi'] < 30:
                confidence_factors.append(0.9)
            elif action == 'sell' and current['rsi'] > 70:
                confidence_factors.append(0.9)
            else:
                confidence_factors.append(0.6)
        
        # Volume spike (indicating potential reversal)
        if 'volume' in data.columns:
            avg_volume = data['volume'].rolling(20).mean().iloc[-1]
            if current['volume'] > avg_volume * 1.5:
                confidence_factors.append(0.8)
            else:
                confidence_factors.append(0.6)
        
        return np.mean(confidence_factors) if confidence_factors else 0.5