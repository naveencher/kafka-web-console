"""
Portfolio Manager Module

Manages portfolio state, positions, orders, and execution tracking.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging
import json

from ..strategies.base_strategy import Position, Signal

logger = logging.getLogger(__name__)


class OrderStatus(Enum):
    """Order status enumeration."""
    PENDING = "pending"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class OrderType(Enum):
    """Order type enumeration."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


@dataclass
class Order:
    """Order data structure."""
    id: str
    symbol: str
    side: str  # 'buy' or 'sell'
    order_type: OrderType
    quantity: float
    price: Optional[float] = None
    stop_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0
    average_fill_price: float = 0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: Dict = field(default_factory=dict)


@dataclass
class Trade:
    """Trade execution data structure."""
    id: str
    order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    commission: float
    executed_at: datetime
    metadata: Dict = field(default_factory=dict)


class PortfolioManager:
    """
    Manages portfolio state, positions, and order execution.
    """
    
    def __init__(self, initial_capital: float, config: Dict):
        self.initial_capital = initial_capital
        self.config = config
        
        # Portfolio state
        self.cash_balance = initial_capital
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, Order] = {}
        self.trades: List[Trade] = []
        
        # Performance tracking
        self.portfolio_history = []
        self.daily_snapshots = []
        self.realized_pnl = 0
        self.unrealized_pnl = 0
        
        # Commission settings
        self.commission_rate = config.get('backtesting', {}).get('commission', 0.1) / 100
        
    def process_signal(self, signal: Signal, current_prices: Dict[str, float]) -> Optional[Order]:
        """
        Process a trading signal and create an order if valid.
        
        Args:
            signal: Trading signal to process
            current_prices: Current market prices
            
        Returns:
            Created order or None
        """
        # Validate signal
        if signal.symbol not in current_prices:
            logger.error(f"No price available for {signal.symbol}")
            return None
        
        current_price = current_prices[signal.symbol]
        
        # Determine order details based on signal
        if signal.action == 'buy':
            # Check if we have enough cash
            required_cash = signal.quantity * current_price * (1 + self.commission_rate)
            if required_cash > self.cash_balance:
                logger.warning(f"Insufficient cash for buy order: required {required_cash}, available {self.cash_balance}")
                return None
            
            order = self.create_order(
                symbol=signal.symbol,
                side='buy',
                quantity=signal.quantity,
                order_type=OrderType.MARKET,
                metadata={'signal': signal}
            )
            
        elif signal.action == 'sell':
            # Check if we have the position
            if signal.symbol not in self.positions:
                logger.warning(f"No position to sell for {signal.symbol}")
                return None
            
            position = self.positions[signal.symbol]
            sell_quantity = min(signal.quantity or position.quantity, position.quantity)
            
            order = self.create_order(
                symbol=signal.symbol,
                side='sell',
                quantity=sell_quantity,
                order_type=OrderType.MARKET,
                metadata={'signal': signal}
            )
        
        else:
            logger.warning(f"Invalid signal action: {signal.action}")
            return None
        
        return order
    
    def create_order(self, symbol: str, side: str, quantity: float, 
                    order_type: OrderType = OrderType.MARKET,
                    price: Optional[float] = None,
                    stop_price: Optional[float] = None,
                    metadata: Dict = None) -> Order:
        """Create a new order."""
        order_id = f"{symbol}_{side}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        
        order = Order(
            id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_price=stop_price,
            metadata=metadata or {}
        )
        
        self.orders[order_id] = order
        logger.info(f"Created order: {order_id} - {side} {quantity} {symbol}")
        
        return order
    
    def execute_order(self, order: Order, fill_price: float, 
                     fill_quantity: Optional[float] = None) -> Trade:
        """
        Execute an order at the given price.
        
        Args:
            order: Order to execute
            fill_price: Execution price
            fill_quantity: Quantity to fill (defaults to full order quantity)
            
        Returns:
            Trade execution record
        """
        if order.status not in [OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED]:
            logger.warning(f"Cannot execute order {order.id} with status {order.status}")
            return None
        
        # Determine fill quantity
        remaining_quantity = order.quantity - order.filled_quantity
        actual_fill_quantity = min(fill_quantity or remaining_quantity, remaining_quantity)
        
        # Calculate commission
        trade_value = actual_fill_quantity * fill_price
        commission = trade_value * self.commission_rate
        
        # Create trade record
        trade = Trade(
            id=f"trade_{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            quantity=actual_fill_quantity,
            price=fill_price,
            commission=commission,
            executed_at=datetime.now(),
            metadata=order.metadata
        )
        
        self.trades.append(trade)
        
        # Update order
        order.filled_quantity += actual_fill_quantity
        order.average_fill_price = (
            (order.average_fill_price * (order.filled_quantity - actual_fill_quantity) + 
             fill_price * actual_fill_quantity) / order.filled_quantity
        )
        order.updated_at = datetime.now()
        
        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
        else:
            order.status = OrderStatus.PARTIALLY_FILLED
        
        # Update portfolio
        self._update_portfolio_after_trade(trade)
        
        logger.info(f"Executed trade: {trade.id} - {trade.side} {trade.quantity} {trade.symbol} @ {trade.price}")
        
        return trade
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        if order_id not in self.orders:
            return False
        
        order = self.orders[order_id]
        if order.status == OrderStatus.PENDING:
            order.status = OrderStatus.CANCELLED
            order.updated_at = datetime.now()
            logger.info(f"Cancelled order: {order_id}")
            return True
        
        return False
    
    def update_positions(self, current_prices: Dict[str, float]):
        """Update all positions with current market prices."""
        self.unrealized_pnl = 0
        
        for symbol, position in self.positions.items():
            if symbol in current_prices:
                position.current_price = current_prices[symbol]
                
                if position.side == 'long':
                    position.unrealized_pnl = (position.current_price - position.entry_price) * position.quantity
                else:  # short
                    position.unrealized_pnl = (position.entry_price - position.current_price) * position.quantity
                
                self.unrealized_pnl += position.unrealized_pnl
    
    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate total portfolio value."""
        self.update_positions(current_prices)
        
        positions_value = sum(
            pos.quantity * (pos.current_price or pos.entry_price)
            for pos in self.positions.values()
        )
        
        return self.cash_balance + positions_value
    
    def get_portfolio_summary(self, current_prices: Dict[str, float]) -> Dict:
        """Get comprehensive portfolio summary."""
        portfolio_value = self.get_portfolio_value(current_prices)
        
        return {
            'portfolio_value': portfolio_value,
            'cash_balance': self.cash_balance,
            'positions_count': len(self.positions),
            'realized_pnl': self.realized_pnl,
            'unrealized_pnl': self.unrealized_pnl,
            'total_pnl': self.realized_pnl + self.unrealized_pnl,
            'return_pct': ((portfolio_value - self.initial_capital) / self.initial_capital) * 100,
            'positions': {
                symbol: {
                    'quantity': pos.quantity,
                    'entry_price': pos.entry_price,
                    'current_price': pos.current_price,
                    'unrealized_pnl': pos.unrealized_pnl,
                    'return_pct': ((pos.current_price or pos.entry_price) - pos.entry_price) / pos.entry_price * 100
                }
                for symbol, pos in self.positions.items()
            }
        }
    
    def save_daily_snapshot(self, date: datetime, current_prices: Dict[str, float]):
        """Save daily portfolio snapshot for performance tracking."""
        portfolio_value = self.get_portfolio_value(current_prices)
        
        snapshot = {
            'date': date,
            'portfolio_value': portfolio_value,
            'cash_balance': self.cash_balance,
            'positions_value': portfolio_value - self.cash_balance,
            'realized_pnl': self.realized_pnl,
            'unrealized_pnl': self.unrealized_pnl,
            'positions_count': len(self.positions),
            'positions': {
                symbol: {
                    'quantity': pos.quantity,
                    'value': pos.quantity * (pos.current_price or pos.entry_price)
                }
                for symbol, pos in self.positions.items()
            }
        }
        
        self.daily_snapshots.append(snapshot)
        self.portfolio_history.append({
            'timestamp': date,
            'value': portfolio_value
        })
    
    def _update_portfolio_after_trade(self, trade: Trade):
        """Update portfolio state after a trade execution."""
        if trade.side == 'buy':
            # Deduct cash
            total_cost = trade.quantity * trade.price + trade.commission
            self.cash_balance -= total_cost
            
            # Add or update position
            if trade.symbol in self.positions:
                position = self.positions[trade.symbol]
                # Average up the position
                new_quantity = position.quantity + trade.quantity
                new_entry_price = (
                    (position.entry_price * position.quantity + trade.price * trade.quantity) / 
                    new_quantity
                )
                position.quantity = new_quantity
                position.entry_price = new_entry_price
            else:
                # Create new position
                self.positions[trade.symbol] = Position(
                    symbol=trade.symbol,
                    side='long',
                    entry_price=trade.price,
                    quantity=trade.quantity,
                    entry_time=trade.executed_at
                )
        
        elif trade.side == 'sell':
            # Add cash
            total_proceeds = trade.quantity * trade.price - trade.commission
            self.cash_balance += total_proceeds
            
            # Update or close position
            if trade.symbol in self.positions:
                position = self.positions[trade.symbol]
                
                # Calculate realized P&L
                if position.side == 'long':
                    realized_pnl = (trade.price - position.entry_price) * trade.quantity - trade.commission
                else:  # short position
                    realized_pnl = (position.entry_price - trade.price) * trade.quantity - trade.commission
                
                self.realized_pnl += realized_pnl
                position.realized_pnl += realized_pnl
                
                # Update position quantity
                position.quantity -= trade.quantity
                
                # Remove position if fully closed
                if position.quantity <= 0:
                    del self.positions[trade.symbol]
    
    def get_performance_metrics(self) -> Dict:
        """Calculate performance metrics from portfolio history."""
        if len(self.portfolio_history) < 2:
            return {}
        
        df = pd.DataFrame(self.portfolio_history)
        df['returns'] = df['value'].pct_change()
        
        # Calculate metrics
        total_return = (df['value'].iloc[-1] - df['value'].iloc[0]) / df['value'].iloc[0]
        
        # Assuming daily data
        trading_days = len(df)
        annual_return = (1 + total_return) ** (252 / trading_days) - 1
        
        # Sharpe ratio (assuming 0% risk-free rate)
        daily_returns = df['returns'].dropna()
        if len(daily_returns) > 0 and daily_returns.std() > 0:
            sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # Maximum drawdown
        cumulative_returns = (1 + daily_returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        trades_df = pd.DataFrame([{
            'pnl': t.quantity * (t.price - self.positions.get(t.symbol, Position(
                symbol=t.symbol, side='long', entry_price=t.price, quantity=0, entry_time=t.executed_at
            )).entry_price) - t.commission if t.side == 'sell' else 0
        } for t in self.trades if t.side == 'sell'])
        
        if len(trades_df) > 0:
            winning_trades = len(trades_df[trades_df['pnl'] > 0])
            total_trades = len(trades_df)
            win_rate = winning_trades / total_trades if total_trades > 0 else 0
        else:
            win_rate = 0
        
        return {
            'total_return': total_return * 100,
            'annual_return': annual_return * 100,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown * 100,
            'win_rate': win_rate * 100,
            'total_trades': len([t for t in self.trades if t.side == 'sell']),
            'avg_trade_pnl': self.realized_pnl / len([t for t in self.trades if t.side == 'sell']) if len([t for t in self.trades if t.side == 'sell']) > 0 else 0
        }
    
    def export_trades(self, filepath: str):
        """Export trades to CSV file."""
        trades_data = [{
            'id': t.id,
            'order_id': t.order_id,
            'symbol': t.symbol,
            'side': t.side,
            'quantity': t.quantity,
            'price': t.price,
            'commission': t.commission,
            'executed_at': t.executed_at,
            'metadata': json.dumps(t.metadata)
        } for t in self.trades]
        
        df = pd.DataFrame(trades_data)
        df.to_csv(filepath, index=False)
        logger.info(f"Exported {len(self.trades)} trades to {filepath}")