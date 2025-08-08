"""
Base Strategy Class

Abstract base class for all trading strategies.
Defines the interface and common functionality for strategy implementations.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass
class Signal:
    """Trading signal data structure."""
    timestamp: datetime
    symbol: str
    action: str  # 'buy', 'sell', 'hold'
    strength: float  # Signal strength 0-1
    price: float
    quantity: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    confidence: float = 0.5
    metadata: Dict = None


@dataclass
class Position:
    """Position data structure."""
    symbol: str
    side: str  # 'long' or 'short'
    entry_price: float
    quantity: float
    entry_time: datetime
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    current_price: Optional[float] = None
    unrealized_pnl: Optional[float] = None
    realized_pnl: float = 0.0


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.positions: Dict[str, Position] = {}
        self.signals_history: List[Signal] = []
        self.performance_metrics = {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_pnl': 0.0,
            'win_rate': 0.0,
            'avg_win': 0.0,
            'avg_loss': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0
        }
        
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame, symbol: str) -> Optional[Signal]:
        """
        Generate trading signals based on market data.
        
        Args:
            data: DataFrame with OHLCV data and indicators
            symbol: Trading symbol
            
        Returns:
            Signal object or None
        """
        pass
    
    @abstractmethod
    def calculate_position_size(self, signal: Signal, portfolio_value: float, 
                              current_positions: Dict[str, Position]) -> float:
        """
        Calculate the position size for a given signal.
        
        Args:
            signal: Trading signal
            portfolio_value: Current portfolio value
            current_positions: Current open positions
            
        Returns:
            Position size (quantity)
        """
        pass
    
    def should_exit_position(self, position: Position, current_data: pd.Series) -> Tuple[bool, str]:
        """
        Determine if a position should be closed.
        
        Args:
            position: Current position
            current_data: Latest market data
            
        Returns:
            Tuple of (should_exit, reason)
        """
        current_price = current_data['close']
        
        # Check stop loss
        if position.stop_loss and current_price <= position.stop_loss:
            return True, "stop_loss"
        
        # Check take profit
        if position.take_profit and current_price >= position.take_profit:
            return True, "take_profit"
        
        # Strategy-specific exit conditions
        return self._check_exit_conditions(position, current_data)
    
    @abstractmethod
    def _check_exit_conditions(self, position: Position, current_data: pd.Series) -> Tuple[bool, str]:
        """
        Strategy-specific exit conditions.
        
        Returns:
            Tuple of (should_exit, reason)
        """
        pass
    
    def update_position(self, position: Position, current_price: float) -> Position:
        """Update position with current market data."""
        position.current_price = current_price
        
        if position.side == 'long':
            position.unrealized_pnl = (current_price - position.entry_price) * position.quantity
        else:  # short
            position.unrealized_pnl = (position.entry_price - current_price) * position.quantity
        
        return position
    
    def calculate_risk_reward_ratio(self, entry_price: float, stop_loss: float, 
                                   take_profit: float) -> float:
        """Calculate risk/reward ratio for a trade."""
        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)
        
        if risk == 0:
            return float('inf')
        
        return reward / risk
    
    def update_performance_metrics(self, closed_position: Position):
        """Update strategy performance metrics."""
        pnl = closed_position.realized_pnl
        
        self.performance_metrics['total_trades'] += 1
        self.performance_metrics['total_pnl'] += pnl
        
        if pnl > 0:
            self.performance_metrics['winning_trades'] += 1
        else:
            self.performance_metrics['losing_trades'] += 1
        
        # Update win rate
        if self.performance_metrics['total_trades'] > 0:
            self.performance_metrics['win_rate'] = (
                self.performance_metrics['winning_trades'] / 
                self.performance_metrics['total_trades']
            )
        
        # Update average win/loss
        if self.performance_metrics['winning_trades'] > 0:
            total_wins = sum(p.realized_pnl for p in self.get_closed_positions() if p.realized_pnl > 0)
            self.performance_metrics['avg_win'] = total_wins / self.performance_metrics['winning_trades']
        
        if self.performance_metrics['losing_trades'] > 0:
            total_losses = sum(p.realized_pnl for p in self.get_closed_positions() if p.realized_pnl < 0)
            self.performance_metrics['avg_loss'] = total_losses / self.performance_metrics['losing_trades']
    
    def get_closed_positions(self) -> List[Position]:
        """Get list of closed positions (placeholder - would be stored in practice)."""
        return []
    
    def validate_signal(self, signal: Signal) -> bool:
        """
        Validate a trading signal before execution.
        
        Args:
            signal: Trading signal to validate
            
        Returns:
            True if valid, False otherwise
        """
        # Basic validation
        if signal.action not in ['buy', 'sell', 'hold']:
            logger.warning(f"Invalid signal action: {signal.action}")
            return False
        
        if signal.strength < 0 or signal.strength > 1:
            logger.warning(f"Invalid signal strength: {signal.strength}")
            return False
        
        if signal.price <= 0:
            logger.warning(f"Invalid signal price: {signal.price}")
            return False
        
        # Strategy-specific validation
        return self._validate_signal_specific(signal)
    
    def _validate_signal_specific(self, signal: Signal) -> bool:
        """Strategy-specific signal validation."""
        return True
    
    def get_strategy_state(self) -> Dict:
        """Get current strategy state for persistence."""
        return {
            'positions': self.positions,
            'signals_history': self.signals_history[-100:],  # Keep last 100 signals
            'performance_metrics': self.performance_metrics
        }
    
    def load_strategy_state(self, state: Dict):
        """Load strategy state from persistence."""
        self.positions = state.get('positions', {})
        self.signals_history = state.get('signals_history', [])
        self.performance_metrics = state.get('performance_metrics', self.performance_metrics)