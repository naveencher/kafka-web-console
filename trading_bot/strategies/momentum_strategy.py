"""
Momentum Trading Strategy

Implements a momentum-based trading strategy that identifies and trades
in the direction of strong price movements.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime

from .base_strategy import BaseStrategy, Signal, Position
from ..indicators.technical_indicators import TechnicalIndicators, SignalGenerator


class MomentumStrategy(BaseStrategy):
    """
    Momentum trading strategy implementation.
    
    This strategy uses RSI, MACD, and moving averages to identify
    momentum in price movements and trade in that direction.
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Strategy-specific parameters
        self.rsi_period = config.get('strategies', {}).get('momentum', {}).get('rsi_period', 14)
        self.rsi_oversold = config.get('strategies', {}).get('momentum', {}).get('rsi_oversold', 30)
        self.rsi_overbought = config.get('strategies', {}).get('momentum', {}).get('rsi_overbought', 70)
        self.fast_ma = config.get('strategies', {}).get('momentum', {}).get('fast_ma', 20)
        self.slow_ma = config.get('strategies', {}).get('momentum', {}).get('slow_ma', 50)
        self.volume_factor = config.get('strategies', {}).get('momentum', {}).get('volume_factor', 1.5)
        
        # Risk parameters
        self.stop_loss_pct = config.get('risk_management', {}).get('stop_loss', 3.0) / 100
        self.take_profit_pct = config.get('risk_management', {}).get('take_profit', 6.0) / 100
        
    def generate_signals(self, data: pd.DataFrame, symbol: str) -> Optional[Signal]:
        """
        Generate momentum-based trading signals.
        
        Args:
            data: DataFrame with OHLCV data and indicators
            symbol: Trading symbol
            
        Returns:
            Signal object or None
        """
        if len(data) < self.slow_ma:
            return None
        
        # Get latest data
        current = data.iloc[-1]
        prev = data.iloc[-2]
        
        # Calculate indicators if not present
        if 'rsi' not in data.columns:
            data['rsi'] = TechnicalIndicators.rsi(data['close'], self.rsi_period)
        if f'sma_{self.fast_ma}' not in data.columns:
            data[f'sma_{self.fast_ma}'] = TechnicalIndicators.sma(data['close'], self.fast_ma)
        if f'sma_{self.slow_ma}' not in data.columns:
            data[f'sma_{self.slow_ma}'] = TechnicalIndicators.sma(data['close'], self.slow_ma)
        if 'macd' not in data.columns:
            macd_data = TechnicalIndicators.macd(data['close'])
            data['macd'] = macd_data['macd']
            data['macd_signal'] = macd_data['signal']
            data['macd_histogram'] = macd_data['histogram']
        
        # Update current with calculated values
        current = data.iloc[-1]
        prev = data.iloc[-2]
        
        # Check for existing position
        has_position = symbol in self.positions
        
        # Volume confirmation
        volume_confirmed = current['volume'] > data['volume'].rolling(20).mean().iloc[-1] * self.volume_factor
        
        # Generate buy signal
        if not has_position:
            buy_conditions = [
                # RSI momentum (coming out of oversold)
                current['rsi'] > self.rsi_oversold and prev['rsi'] <= self.rsi_oversold,
                # Price above moving averages
                current['close'] > current[f'sma_{self.fast_ma}'],
                current[f'sma_{self.fast_ma}'] > current[f'sma_{self.slow_ma}'],
                # MACD bullish crossover
                current['macd'] > current['macd_signal'] and prev['macd'] <= prev['macd_signal'],
                # Volume confirmation
                volume_confirmed
            ]
            
            # Calculate signal strength based on conditions met
            signal_strength = sum(buy_conditions) / len(buy_conditions)
            
            if signal_strength >= 0.6:  # At least 60% conditions met
                return Signal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    action='buy',
                    strength=signal_strength,
                    price=current['close'],
                    stop_loss=current['close'] * (1 - self.stop_loss_pct),
                    take_profit=current['close'] * (1 + self.take_profit_pct),
                    confidence=self._calculate_confidence(data, 'buy'),
                    metadata={
                        'rsi': current['rsi'],
                        'macd': current['macd'],
                        'volume_ratio': current['volume'] / data['volume'].rolling(20).mean().iloc[-1]
                    }
                )
        
        # Generate sell signal (for existing position)
        elif has_position:
            position = self.positions[symbol]
            
            sell_conditions = [
                # RSI overbought
                current['rsi'] > self.rsi_overbought,
                # Price below fast MA
                current['close'] < current[f'sma_{self.fast_ma}'],
                # MACD bearish crossover
                current['macd'] < current['macd_signal'] and prev['macd'] >= prev['macd_signal'],
                # Profit target reached
                (current['close'] - position.entry_price) / position.entry_price > self.take_profit_pct
            ]
            
            signal_strength = sum(sell_conditions) / len(sell_conditions)
            
            if signal_strength >= 0.5:  # At least 50% conditions met for exit
                return Signal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    action='sell',
                    strength=signal_strength,
                    price=current['close'],
                    confidence=self._calculate_confidence(data, 'sell'),
                    metadata={
                        'rsi': current['rsi'],
                        'macd': current['macd'],
                        'profit_pct': (current['close'] - position.entry_price) / position.entry_price
                    }
                )
        
        return None
    
    def calculate_position_size(self, signal: Signal, portfolio_value: float, 
                              current_positions: Dict[str, Position]) -> float:
        """
        Calculate position size using Kelly Criterion with safety factor.
        
        Args:
            signal: Trading signal
            portfolio_value: Current portfolio value
            current_positions: Current open positions
            
        Returns:
            Position size (quantity)
        """
        # Maximum risk per trade
        max_risk_per_trade = self.config.get('risk_management', {}).get('max_risk_per_trade', 2.0) / 100
        
        # Calculate position value based on signal strength and confidence
        base_position_value = portfolio_value * max_risk_per_trade
        
        # Adjust based on signal strength and confidence
        position_value = base_position_value * signal.strength * signal.confidence
        
        # Apply maximum position limits
        max_positions = self.config.get('trading', {}).get('max_positions', 3)
        if len(current_positions) >= max_positions:
            return 0.0
        
        # Calculate quantity based on current price
        quantity = position_value / signal.price
        
        # Round to appropriate precision (this would be symbol-specific in practice)
        return round(quantity, 8)
    
    def _check_exit_conditions(self, position: Position, current_data: pd.Series) -> Tuple[bool, str]:
        """
        Check momentum-specific exit conditions.
        
        Returns:
            Tuple of (should_exit, reason)
        """
        # Trailing stop loss
        if self.config.get('risk_management', {}).get('trailing_stop', {}).get('enabled', False):
            activation_profit = self.config.get('risk_management', {}).get('trailing_stop', {}).get('activation_profit', 2.0) / 100
            trail_percent = self.config.get('risk_management', {}).get('trailing_stop', {}).get('trail_percent', 1.0) / 100
            
            profit_pct = (current_data['close'] - position.entry_price) / position.entry_price
            
            if profit_pct >= activation_profit:
                # Calculate trailing stop level
                highest_price = max(position.current_price or position.entry_price, current_data['close'])
                trailing_stop = highest_price * (1 - trail_percent)
                
                if current_data['close'] <= trailing_stop:
                    return True, "trailing_stop"
        
        # Momentum exhaustion - RSI divergence
        if 'rsi' in current_data:
            if position.side == 'long' and current_data['rsi'] > self.rsi_overbought:
                return True, "momentum_exhaustion"
        
        # Time-based exit (optional)
        if hasattr(position, 'entry_time'):
            holding_period = (datetime.now() - position.entry_time).days
            max_holding_days = self.config.get('strategies', {}).get('momentum', {}).get('max_holding_days', 30)
            
            if holding_period > max_holding_days:
                return True, "max_holding_period"
        
        return False, ""
    
    def _calculate_confidence(self, data: pd.DataFrame, action: str) -> float:
        """
        Calculate confidence level for a signal based on multiple factors.
        
        Args:
            data: Market data
            action: 'buy' or 'sell'
            
        Returns:
            Confidence level (0-1)
        """
        confidence_factors = []
        
        current = data.iloc[-1]
        
        # Trend alignment
        if f'sma_{self.fast_ma}' in data.columns and f'sma_{self.slow_ma}' in data.columns:
            if action == 'buy':
                trend_aligned = current[f'sma_{self.fast_ma}'] > current[f'sma_{self.slow_ma}']
            else:
                trend_aligned = current[f'sma_{self.fast_ma}'] < current[f'sma_{self.slow_ma}']
            confidence_factors.append(1.0 if trend_aligned else 0.5)
        
        # RSI confirmation
        if 'rsi' in data.columns:
            if action == 'buy':
                rsi_favorable = 30 < current['rsi'] < 70
            else:
                rsi_favorable = current['rsi'] > 50
            confidence_factors.append(1.0 if rsi_favorable else 0.5)
        
        # Volume confirmation
        if 'volume' in data.columns:
            avg_volume = data['volume'].rolling(20).mean().iloc[-1]
            volume_strong = current['volume'] > avg_volume * 1.2
            confidence_factors.append(1.0 if volume_strong else 0.7)
        
        # MACD histogram momentum
        if 'macd_histogram' in data.columns:
            if action == 'buy':
                macd_momentum = current['macd_histogram'] > 0 and current['macd_histogram'] > data['macd_histogram'].iloc[-2]
            else:
                macd_momentum = current['macd_histogram'] < 0 and current['macd_histogram'] < data['macd_histogram'].iloc[-2]
            confidence_factors.append(1.0 if macd_momentum else 0.6)
        
        # Calculate average confidence
        return np.mean(confidence_factors) if confidence_factors else 0.5