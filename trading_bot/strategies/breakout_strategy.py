"""
Breakout Trading Strategy

Implements a breakout strategy that identifies and trades
price breakouts from support/resistance levels.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, List
from datetime import datetime

from .base_strategy import BaseStrategy, Signal, Position
from ..indicators.technical_indicators import TechnicalIndicators


class BreakoutStrategy(BaseStrategy):
    """
    Breakout trading strategy implementation.
    
    This strategy identifies support/resistance levels and trades breakouts
    with volume confirmation and momentum indicators.
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Strategy-specific parameters
        strategy_config = config.get('strategies', {}).get('breakout', {})
        self.lookback_period = strategy_config.get('lookback_period', 20)
        self.volume_confirmation = strategy_config.get('volume_confirmation', True)
        self.confirmation_candles = strategy_config.get('confirmation_candles', 2)
        self.atr_multiplier = strategy_config.get('atr_multiplier', 2.0)
        
        # Risk parameters
        self.stop_loss_pct = config.get('risk_management', {}).get('stop_loss', 3.0) / 100
        self.take_profit_pct = config.get('risk_management', {}).get('take_profit', 6.0) / 100
        
        # Breakout thresholds
        self.breakout_threshold = 0.002  # 0.2% above/below level
        self.false_breakout_threshold = 0.005  # 0.5% pullback indicates false breakout
        
    def generate_signals(self, data: pd.DataFrame, symbol: str) -> Optional[Signal]:
        """
        Generate breakout trading signals.
        
        Args:
            data: DataFrame with OHLCV data and indicators
            symbol: Trading symbol
            
        Returns:
            Signal object or None
        """
        if len(data) < self.lookback_period:
            return None
        
        # Calculate support and resistance levels
        support_levels, resistance_levels = self._identify_support_resistance(data)
        
        # Calculate ATR for volatility-based stops
        if 'atr' not in data.columns:
            data['atr'] = TechnicalIndicators.atr(data['high'], data['low'], data['close'], 14)
        
        # Calculate volume moving average
        data['volume_ma'] = data['volume'].rolling(window=20).mean()
        
        # Get latest data
        current = data.iloc[-1]
        recent_data = data.iloc[-self.confirmation_candles:]
        
        # Check for existing position
        has_position = symbol in self.positions
        
        if not has_position:
            # Look for breakout opportunities
            
            # Resistance breakout (bullish)
            if resistance_levels:
                nearest_resistance = min(resistance_levels, key=lambda x: abs(x - current['close']))
                
                buy_conditions = [
                    # Price broke above resistance
                    current['close'] > nearest_resistance * (1 + self.breakout_threshold),
                    # Confirmation: stayed above for multiple candles
                    all(candle['close'] > nearest_resistance for candle in recent_data.to_dict('records')),
                    # Volume confirmation
                    current['volume'] > current['volume_ma'] * 1.5 if self.volume_confirmation else True,
                    # Momentum confirmation (price accelerating)
                    current['close'] > recent_data['close'].mean(),
                    # Not overextended (check distance from breakout)
                    (current['close'] - nearest_resistance) / nearest_resistance < 0.05  # Less than 5% extension
                ]
                
                signal_strength = sum(buy_conditions) / len(buy_conditions)
                
                if signal_strength >= 0.7:
                    # Dynamic stop loss below the breakout level
                    stop_loss = nearest_resistance - (current['atr'] * self.atr_multiplier)
                    # Dynamic take profit based on ATR
                    take_profit = current['close'] + (current['atr'] * self.atr_multiplier * 3)
                    
                    return Signal(
                        timestamp=datetime.now(),
                        symbol=symbol,
                        action='buy',
                        strength=signal_strength,
                        price=current['close'],
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        confidence=self._calculate_confidence(data, 'buy', nearest_resistance),
                        metadata={
                            'breakout_level': nearest_resistance,
                            'breakout_type': 'resistance',
                            'volume_ratio': current['volume'] / current['volume_ma'],
                            'atr': current['atr']
                        }
                    )
            
            # Support breakdown (bearish)
            if support_levels:
                nearest_support = min(support_levels, key=lambda x: abs(x - current['close']))
                
                sell_conditions = [
                    # Price broke below support
                    current['close'] < nearest_support * (1 - self.breakout_threshold),
                    # Confirmation: stayed below for multiple candles
                    all(candle['close'] < nearest_support for candle in recent_data.to_dict('records')),
                    # Volume confirmation
                    current['volume'] > current['volume_ma'] * 1.5 if self.volume_confirmation else True,
                    # Momentum confirmation (price declining)
                    current['close'] < recent_data['close'].mean(),
                    # Not overextended
                    (nearest_support - current['close']) / nearest_support < 0.05
                ]
                
                signal_strength = sum(sell_conditions) / len(sell_conditions)
                
                if signal_strength >= 0.7:
                    # Dynamic stop loss above the breakdown level
                    stop_loss = nearest_support + (current['atr'] * self.atr_multiplier)
                    # Dynamic take profit based on ATR
                    take_profit = current['close'] - (current['atr'] * self.atr_multiplier * 3)
                    
                    return Signal(
                        timestamp=datetime.now(),
                        symbol=symbol,
                        action='sell',
                        strength=signal_strength,
                        price=current['close'],
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        confidence=self._calculate_confidence(data, 'sell', nearest_support),
                        metadata={
                            'breakout_level': nearest_support,
                            'breakout_type': 'support',
                            'volume_ratio': current['volume'] / current['volume_ma'],
                            'atr': current['atr']
                        }
                    )
        
        else:
            # Manage existing position
            position = self.positions[symbol]
            
            # Check for false breakout or reversal
            if position.side == 'long':
                # Check if price fell back below breakout level (false breakout)
                if hasattr(position, 'metadata') and position.metadata and 'breakout_level' in position.metadata:
                    breakout_level = position.metadata['breakout_level']
                    if current['close'] < breakout_level * (1 - self.false_breakout_threshold):
                        return Signal(
                            timestamp=datetime.now(),
                            symbol=symbol,
                            action='sell',
                            strength=0.8,
                            price=current['close'],
                            confidence=0.7,
                            metadata={
                                'exit_reason': 'false_breakout',
                                'profit_pct': (current['close'] - position.entry_price) / position.entry_price
                            }
                        )
            
            elif position.side == 'short':
                # Check if price rose back above breakdown level
                if hasattr(position, 'metadata') and position.metadata and 'breakout_level' in position.metadata:
                    breakout_level = position.metadata['breakout_level']
                    if current['close'] > breakout_level * (1 + self.false_breakout_threshold):
                        return Signal(
                            timestamp=datetime.now(),
                            symbol=symbol,
                            action='buy',
                            strength=0.8,
                            price=current['close'],
                            confidence=0.7,
                            metadata={
                                'exit_reason': 'false_breakout',
                                'profit_pct': (position.entry_price - current['close']) / position.entry_price
                            }
                        )
        
        return None
    
    def calculate_position_size(self, signal: Signal, portfolio_value: float, 
                              current_positions: Dict[str, Position]) -> float:
        """
        Calculate position size based on breakout strength and volatility.
        
        Args:
            signal: Trading signal
            portfolio_value: Current portfolio value
            current_positions: Current open positions
            
        Returns:
            Position size (quantity)
        """
        # Maximum risk per trade
        max_risk_per_trade = self.config.get('risk_management', {}).get('max_risk_per_trade', 2.0) / 100
        
        # Calculate risk based on stop loss distance
        if signal.stop_loss:
            risk_per_unit = abs(signal.price - signal.stop_loss)
            max_loss_amount = portfolio_value * max_risk_per_trade
            base_quantity = max_loss_amount / risk_per_unit
        else:
            # Fallback to percentage-based sizing
            base_quantity = (portfolio_value * max_risk_per_trade) / signal.price
        
        # Adjust by signal strength and confidence
        quantity = base_quantity * signal.strength * signal.confidence
        
        # Apply maximum position limits
        max_positions = self.config.get('trading', {}).get('max_positions', 3)
        if len(current_positions) >= max_positions:
            return 0.0
        
        return round(quantity, 8)
    
    def _check_exit_conditions(self, position: Position, current_data: pd.Series) -> Tuple[bool, str]:
        """
        Check breakout-specific exit conditions.
        
        Returns:
            Tuple of (should_exit, reason)
        """
        # Trailing stop for profitable positions
        if position.side == 'long':
            highest_price = max(position.entry_price, current_data['high'])
            trailing_stop = highest_price - (current_data['atr'] * 2)
            
            if current_data['close'] < trailing_stop and position.unrealized_pnl > 0:
                return True, "trailing_stop"
        
        elif position.side == 'short':
            lowest_price = min(position.entry_price, current_data['low'])
            trailing_stop = lowest_price + (current_data['atr'] * 2)
            
            if current_data['close'] > trailing_stop and position.unrealized_pnl > 0:
                return True, "trailing_stop"
        
        # Time-based exit for stalled breakouts
        if hasattr(position, 'entry_time'):
            holding_period = (datetime.now() - position.entry_time).days
            
            # If position hasn't moved significantly in expected direction
            if holding_period > 5:
                expected_move = position.entry_price * 0.02  # 2% expected move
                actual_move = abs(current_data['close'] - position.entry_price)
                
                if actual_move < expected_move:
                    return True, "stalled_breakout"
        
        return False, ""
    
    def _identify_support_resistance(self, data: pd.DataFrame) -> Tuple[List[float], List[float]]:
        """
        Identify support and resistance levels using pivot points and recent highs/lows.
        
        Returns:
            Tuple of (support_levels, resistance_levels)
        """
        lookback_data = data.iloc[-self.lookback_period:]
        
        # Method 1: Recent highs and lows
        recent_highs = []
        recent_lows = []
        
        for i in range(2, len(lookback_data) - 2):
            # Check for local high
            if (lookback_data['high'].iloc[i] > lookback_data['high'].iloc[i-1] and
                lookback_data['high'].iloc[i] > lookback_data['high'].iloc[i-2] and
                lookback_data['high'].iloc[i] > lookback_data['high'].iloc[i+1] and
                lookback_data['high'].iloc[i] > lookback_data['high'].iloc[i+2]):
                recent_highs.append(lookback_data['high'].iloc[i])
            
            # Check for local low
            if (lookback_data['low'].iloc[i] < lookback_data['low'].iloc[i-1] and
                lookback_data['low'].iloc[i] < lookback_data['low'].iloc[i-2] and
                lookback_data['low'].iloc[i] < lookback_data['low'].iloc[i+1] and
                lookback_data['low'].iloc[i] < lookback_data['low'].iloc[i+2]):
                recent_lows.append(lookback_data['low'].iloc[i])
        
        # Method 2: Pivot points
        pivot_data = TechnicalIndicators.pivot_points(
            lookback_data['high'].iloc[-1],
            lookback_data['low'].iloc[-1],
            lookback_data['close'].iloc[-1]
        )
        
        # Combine support levels
        support_levels = recent_lows + [pivot_data['s1'], pivot_data['s2']]
        support_levels = list(set([s for s in support_levels if s < data['close'].iloc[-1]]))
        
        # Combine resistance levels
        resistance_levels = recent_highs + [pivot_data['r1'], pivot_data['r2']]
        resistance_levels = list(set([r for r in resistance_levels if r > data['close'].iloc[-1]]))
        
        return sorted(support_levels), sorted(resistance_levels)
    
    def _calculate_confidence(self, data: pd.DataFrame, action: str, breakout_level: float) -> float:
        """
        Calculate confidence level for breakout signals.
        
        Args:
            data: Market data
            action: 'buy' or 'sell'
            breakout_level: The level that was broken
            
        Returns:
            Confidence level (0-1)
        """
        confidence_factors = []
        current = data.iloc[-1]
        
        # Volume confirmation strength
        if 'volume' in data.columns:
            volume_ratio = current['volume'] / data['volume'].rolling(20).mean().iloc[-1]
            if volume_ratio > 2:
                confidence_factors.append(0.9)
            elif volume_ratio > 1.5:
                confidence_factors.append(0.7)
            else:
                confidence_factors.append(0.5)
        
        # Breakout distance (not too extended)
        breakout_distance = abs(current['close'] - breakout_level) / breakout_level
        if breakout_distance < 0.02:  # Less than 2% extension
            confidence_factors.append(0.8)
        elif breakout_distance < 0.05:  # Less than 5%
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.4)
        
        # ATR-based volatility check
        if 'atr' in current:
            atr_ratio = current['atr'] / current['close']
            if 0.01 < atr_ratio < 0.03:  # Moderate volatility
                confidence_factors.append(0.8)
            else:
                confidence_factors.append(0.6)
        
        # Trend alignment
        sma_20 = data['close'].rolling(20).mean().iloc[-1]
        sma_50 = data['close'].rolling(50).mean().iloc[-1] if len(data) >= 50 else sma_20
        
        if action == 'buy' and current['close'] > sma_20 > sma_50:
            confidence_factors.append(0.9)
        elif action == 'sell' and current['close'] < sma_20 < sma_50:
            confidence_factors.append(0.9)
        else:
            confidence_factors.append(0.6)
        
        return np.mean(confidence_factors) if confidence_factors else 0.5