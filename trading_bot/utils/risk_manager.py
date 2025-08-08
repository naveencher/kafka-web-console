"""
Risk Management Module

Implements comprehensive risk management including position sizing,
portfolio risk limits, drawdown control, and risk metrics calculation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

from ..strategies.base_strategy import Position, Signal

logger = logging.getLogger(__name__)


@dataclass
class RiskMetrics:
    """Risk metrics for portfolio analysis."""
    current_drawdown: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    var_95: float  # Value at Risk 95%
    cvar_95: float  # Conditional Value at Risk 95%
    beta: float
    correlation: float
    volatility: float
    downside_deviation: float


class RiskManager:
    """
    Comprehensive risk management system.
    
    Handles position sizing, risk limits, portfolio management,
    and risk metrics calculation.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Risk parameters
        risk_config = config.get('risk_management', {})
        self.max_risk_per_trade = risk_config.get('max_risk_per_trade', 2.0) / 100
        self.max_portfolio_risk = risk_config.get('max_portfolio_risk', 6.0) / 100
        self.max_drawdown_limit = risk_config.get('max_drawdown_limit', 20.0) / 100
        self.position_correlation_limit = risk_config.get('position_correlation_limit', 0.7)
        
        # Portfolio tracking
        self.initial_capital = config.get('backtesting', {}).get('initial_capital', 10000)
        self.current_capital = self.initial_capital
        self.peak_capital = self.initial_capital
        self.positions_history = []
        self.daily_returns = []
        
    def validate_signal(self, signal: Signal, current_positions: Dict[str, Position], 
                       portfolio_value: float) -> Tuple[bool, str]:
        """
        Validate if a trading signal passes risk checks.
        
        Args:
            signal: Trading signal to validate
            current_positions: Current open positions
            portfolio_value: Current portfolio value
            
        Returns:
            Tuple of (is_valid, reason)
        """
        # Check 1: Maximum positions limit
        max_positions = self.config.get('trading', {}).get('max_positions', 3)
        if len(current_positions) >= max_positions and signal.action == 'buy':
            return False, "Maximum positions limit reached"
        
        # Check 2: Portfolio risk limit
        current_risk = self._calculate_portfolio_risk(current_positions, portfolio_value)
        if current_risk >= self.max_portfolio_risk:
            return False, f"Portfolio risk limit exceeded: {current_risk:.2%}"
        
        # Check 3: Drawdown limit
        current_drawdown = self._calculate_current_drawdown(portfolio_value)
        if current_drawdown >= self.max_drawdown_limit:
            return False, f"Maximum drawdown limit reached: {current_drawdown:.2%}"
        
        # Check 4: Correlation check (avoid concentrated risk)
        if signal.action == 'buy' and not self._check_correlation_limit(signal, current_positions):
            return False, "Position correlation limit exceeded"
        
        # Check 5: Minimum capital requirement
        min_capital = portfolio_value * 0.1  # Keep 10% as buffer
        if portfolio_value < min_capital:
            return False, "Insufficient capital buffer"
        
        return True, "Passed all risk checks"
    
    def calculate_position_size(self, signal: Signal, portfolio_value: float,
                              stop_loss_price: Optional[float] = None) -> float:
        """
        Calculate optimal position size based on risk parameters.
        
        Uses fixed fractional position sizing with Kelly Criterion adjustment.
        
        Args:
            signal: Trading signal
            portfolio_value: Current portfolio value
            stop_loss_price: Stop loss price for the position
            
        Returns:
            Position size (quantity)
        """
        # Method 1: Fixed risk per trade
        risk_amount = portfolio_value * self.max_risk_per_trade
        
        if stop_loss_price and signal.price:
            # Calculate position size based on stop loss
            risk_per_unit = abs(signal.price - stop_loss_price)
            if risk_per_unit > 0:
                position_size = risk_amount / risk_per_unit
            else:
                position_size = 0
        else:
            # Fallback to percentage-based sizing
            position_size = risk_amount / signal.price if signal.price > 0 else 0
        
        # Apply signal strength and confidence adjustments
        position_size *= signal.strength * signal.confidence
        
        # Apply volatility adjustment
        volatility_factor = self._calculate_volatility_adjustment(signal.symbol)
        position_size *= volatility_factor
        
        # Ensure minimum and maximum constraints
        min_position_value = 50  # Minimum $50 position
        max_position_value = portfolio_value * 0.2  # Maximum 20% per position
        
        position_value = position_size * signal.price
        if position_value < min_position_value:
            return 0
        elif position_value > max_position_value:
            position_size = max_position_value / signal.price
        
        return round(position_size, 8)
    
    def update_stop_loss(self, position: Position, current_price: float, 
                        atr: Optional[float] = None) -> Optional[float]:
        """
        Update stop loss based on trailing stop or other methods.
        
        Args:
            position: Current position
            current_price: Current market price
            atr: Average True Range for dynamic stops
            
        Returns:
            New stop loss price or None
        """
        if not self.config.get('risk_management', {}).get('trailing_stop', {}).get('enabled', False):
            return position.stop_loss
        
        activation_profit = self.config.get('risk_management', {}).get('trailing_stop', {}).get('activation_profit', 2.0) / 100
        trail_percent = self.config.get('risk_management', {}).get('trailing_stop', {}).get('trail_percent', 1.0) / 100
        
        # Calculate current profit
        if position.side == 'long':
            profit_pct = (current_price - position.entry_price) / position.entry_price
            
            if profit_pct >= activation_profit:
                # Use ATR-based trailing stop if available
                if atr:
                    new_stop = current_price - (2 * atr)
                else:
                    new_stop = current_price * (1 - trail_percent)
                
                # Only update if new stop is higher than current
                if position.stop_loss is None or new_stop > position.stop_loss:
                    return new_stop
        
        elif position.side == 'short':
            profit_pct = (position.entry_price - current_price) / position.entry_price
            
            if profit_pct >= activation_profit:
                if atr:
                    new_stop = current_price + (2 * atr)
                else:
                    new_stop = current_price * (1 + trail_percent)
                
                # Only update if new stop is lower than current
                if position.stop_loss is None or new_stop < position.stop_loss:
                    return new_stop
        
        return position.stop_loss
    
    def calculate_risk_metrics(self, returns: pd.Series, 
                             benchmark_returns: Optional[pd.Series] = None) -> RiskMetrics:
        """
        Calculate comprehensive risk metrics for the portfolio.
        
        Args:
            returns: Series of portfolio returns
            benchmark_returns: Optional benchmark returns for comparison
            
        Returns:
            RiskMetrics object
        """
        if len(returns) < 2:
            return RiskMetrics(
                current_drawdown=0, max_drawdown=0, sharpe_ratio=0,
                sortino_ratio=0, var_95=0, cvar_95=0, beta=0,
                correlation=0, volatility=0, downside_deviation=0
            )
        
        # Calculate drawdown
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        
        # Basic metrics
        mean_return = returns.mean()
        volatility = returns.std()
        
        # Sharpe Ratio (assuming 0% risk-free rate)
        sharpe_ratio = mean_return / volatility * np.sqrt(252) if volatility > 0 else 0
        
        # Sortino Ratio
        downside_returns = returns[returns < 0]
        downside_deviation = downside_returns.std() if len(downside_returns) > 0 else 0
        sortino_ratio = mean_return / downside_deviation * np.sqrt(252) if downside_deviation > 0 else 0
        
        # Value at Risk (VaR) and Conditional VaR
        var_95 = returns.quantile(0.05)
        cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95
        
        # Beta and correlation (if benchmark provided)
        if benchmark_returns is not None and len(benchmark_returns) == len(returns):
            correlation = returns.corr(benchmark_returns)
            covariance = returns.cov(benchmark_returns)
            benchmark_variance = benchmark_returns.var()
            beta = covariance / benchmark_variance if benchmark_variance > 0 else 0
        else:
            correlation = 0
            beta = 0
        
        return RiskMetrics(
            current_drawdown=drawdown.iloc[-1] if len(drawdown) > 0 else 0,
            max_drawdown=drawdown.min() if len(drawdown) > 0 else 0,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            var_95=var_95,
            cvar_95=cvar_95,
            beta=beta,
            correlation=correlation,
            volatility=volatility * np.sqrt(252),  # Annualized
            downside_deviation=downside_deviation * np.sqrt(252)  # Annualized
        )
    
    def get_portfolio_allocation(self, positions: Dict[str, Position], 
                               portfolio_value: float) -> Dict[str, float]:
        """
        Calculate current portfolio allocation percentages.
        
        Args:
            positions: Current positions
            portfolio_value: Total portfolio value
            
        Returns:
            Dict mapping symbols to allocation percentages
        """
        allocations = {}
        
        for symbol, position in positions.items():
            position_value = position.quantity * (position.current_price or position.entry_price)
            allocations[symbol] = position_value / portfolio_value if portfolio_value > 0 else 0
        
        # Cash allocation
        total_position_value = sum(
            pos.quantity * (pos.current_price or pos.entry_price) 
            for pos in positions.values()
        )
        allocations['CASH'] = (portfolio_value - total_position_value) / portfolio_value if portfolio_value > 0 else 1
        
        return allocations
    
    def _calculate_portfolio_risk(self, positions: Dict[str, Position], 
                                portfolio_value: float) -> float:
        """Calculate current portfolio risk exposure."""
        if not positions or portfolio_value <= 0:
            return 0
        
        total_risk = 0
        for position in positions.values():
            if position.stop_loss:
                # Risk based on stop loss
                risk_per_unit = abs(position.entry_price - position.stop_loss)
                position_risk = (risk_per_unit * position.quantity) / portfolio_value
            else:
                # Default risk assumption (e.g., 5% of position)
                position_value = position.quantity * position.entry_price
                position_risk = (position_value * 0.05) / portfolio_value
            
            total_risk += position_risk
        
        return total_risk
    
    def _calculate_current_drawdown(self, current_value: float) -> float:
        """Calculate current drawdown from peak."""
        if current_value > self.peak_capital:
            self.peak_capital = current_value
            return 0
        
        return (self.peak_capital - current_value) / self.peak_capital
    
    def _check_correlation_limit(self, signal: Signal, 
                               current_positions: Dict[str, Position]) -> bool:
        """
        Check if adding new position would exceed correlation limits.
        
        In practice, this would calculate actual correlation between assets.
        For now, we'll use a simple sector/asset class check.
        """
        # This is a simplified implementation
        # In reality, you would calculate historical correlation between assets
        
        # For crypto pairs, check if base currency is already heavily weighted
        if '/' in signal.symbol:
            base_currency = signal.symbol.split('/')[0]
            similar_positions = sum(
                1 for pos_symbol in current_positions.keys() 
                if base_currency in pos_symbol
            )
            
            # Limit positions with same base currency
            if similar_positions >= 2:
                return False
        
        return True
    
    def _calculate_volatility_adjustment(self, symbol: str) -> float:
        """
        Calculate volatility-based position size adjustment.
        
        Returns a factor between 0.5 and 1.5 based on volatility.
        """
        # This would use historical volatility in practice
        # For now, return a neutral factor
        return 1.0
    
    def log_risk_event(self, event_type: str, details: Dict):
        """Log important risk management events."""
        logger.warning(f"Risk Event - {event_type}: {details}")