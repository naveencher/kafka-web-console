"""
Backtesting Engine

Provides a comprehensive backtesting framework for evaluating trading strategies
on historical data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Type, Union
from datetime import datetime, timedelta
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from ..data.data_fetcher import DataFetcher
from ..strategies.base_strategy import BaseStrategy, Signal
from ..indicators.technical_indicators import TechnicalIndicators
from ..utils.risk_manager import RiskManager
from ..utils.portfolio_manager import PortfolioManager

logger = logging.getLogger(__name__)


class Backtester:
    """
    Main backtesting engine for strategy evaluation.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.data_fetcher = DataFetcher(config)
        self.risk_manager = RiskManager(config)
        
        # Backtesting parameters
        self.initial_capital = config.get('backtesting', {}).get('initial_capital', 10000)
        self.commission = config.get('backtesting', {}).get('commission', 0.1) / 100
        self.slippage = config.get('trading', {}).get('slippage', 0.1) / 100
        
        # Results storage
        self.results = {}
        self.trades = []
        self.equity_curve = []
        
    def run(self, strategy: BaseStrategy, symbols: List[str], 
            start_date: datetime, end_date: datetime, 
            timeframe: str = '1h') -> Dict:
        """
        Run backtest for a strategy.
        
        Args:
            strategy: Strategy instance to test
            symbols: List of symbols to trade
            start_date: Backtest start date
            end_date: Backtest end date
            timeframe: Data timeframe
            
        Returns:
            Dict with backtest results
        """
        logger.info(f"Starting backtest for {strategy.__class__.__name__} from {start_date} to {end_date}")
        
        # Initialize portfolio manager
        portfolio = PortfolioManager(self.initial_capital, self.config)
        
        # Fetch historical data for all symbols
        all_data = {}
        for symbol in symbols:
            logger.info(f"Fetching data for {symbol}")
            data = self.data_fetcher.fetch_ohlcv(symbol, timeframe, since=start_date)
            
            # Add technical indicators
            data = TechnicalIndicators.add_all_indicators(data)
            
            # Filter to date range
            data = data[(data.index >= start_date) & (data.index <= end_date)]
            
            if len(data) > 0:
                all_data[symbol] = data
            else:
                logger.warning(f"No data available for {symbol}")
        
        if not all_data:
            logger.error("No data available for backtesting")
            return {}
        
        # Get all unique timestamps
        all_timestamps = sorted(set().union(*[set(data.index) for data in all_data.values()]))
        
        # Run backtest
        logger.info("Running backtest simulation...")
        
        for timestamp in tqdm(all_timestamps, desc="Backtesting"):
            current_prices = {}
            
            # Get current prices for all symbols
            for symbol, data in all_data.items():
                if timestamp in data.index:
                    current_prices[symbol] = data.loc[timestamp, 'close']
            
            # Update portfolio positions
            portfolio.update_positions(current_prices)
            
            # Check existing positions for exit signals
            for symbol, position in list(portfolio.positions.items()):
                if symbol in all_data and timestamp in all_data[symbol].index:
                    current_data = all_data[symbol].loc[:timestamp]
                    
                    # Check if we should exit
                    should_exit, exit_reason = strategy.should_exit_position(
                        position, 
                        current_data.iloc[-1]
                    )
                    
                    if should_exit:
                        # Generate exit signal
                        exit_signal = Signal(
                            timestamp=timestamp,
                            symbol=symbol,
                            action='sell',
                            strength=1.0,
                            price=current_prices[symbol],
                            confidence=1.0,
                            metadata={'exit_reason': exit_reason}
                        )
                        
                        # Process exit order
                        order = portfolio.process_signal(exit_signal, current_prices)
                        if order:
                            # Apply slippage
                            fill_price = self._apply_slippage(
                                current_prices[symbol], 
                                order.side
                            )
                            
                            # Execute order
                            trade = portfolio.execute_order(order, fill_price)
                            if trade:
                                self.trades.append(trade)
                    
                    # Update stop loss if needed
                    if 'atr' in current_data.columns:
                        atr = current_data['atr'].iloc[-1]
                    else:
                        atr = None
                    
                    new_stop_loss = self.risk_manager.update_stop_loss(
                        position, 
                        current_prices[symbol],
                        atr
                    )
                    
                    if new_stop_loss:
                        position.stop_loss = new_stop_loss
            
            # Generate new signals for each symbol
            for symbol in symbols:
                if symbol not in all_data or timestamp not in all_data[symbol].index:
                    continue
                
                # Get data up to current timestamp
                current_data = all_data[symbol].loc[:timestamp]
                
                if len(current_data) < 50:  # Need minimum data for indicators
                    continue
                
                # Generate signal
                signal = strategy.generate_signals(current_data, symbol)
                
                if signal and signal.action in ['buy', 'sell']:
                    # Validate signal with risk manager
                    is_valid, reason = self.risk_manager.validate_signal(
                        signal,
                        portfolio.positions,
                        portfolio.get_portfolio_value(current_prices)
                    )
                    
                    if is_valid:
                        # Calculate position size
                        position_size = strategy.calculate_position_size(
                            signal,
                            portfolio.get_portfolio_value(current_prices),
                            portfolio.positions
                        )
                        
                        if position_size > 0:
                            signal.quantity = position_size
                            
                            # Process order
                            order = portfolio.process_signal(signal, current_prices)
                            if order:
                                # Apply slippage
                                fill_price = self._apply_slippage(
                                    current_prices[symbol],
                                    order.side
                                )
                                
                                # Execute order
                                trade = portfolio.execute_order(order, fill_price)
                                if trade:
                                    self.trades.append(trade)
                                    
                                    # Set stop loss and take profit for new position
                                    if signal.symbol in portfolio.positions:
                                        position = portfolio.positions[signal.symbol]
                                        position.stop_loss = signal.stop_loss
                                        position.take_profit = signal.take_profit
                    else:
                        logger.debug(f"Signal rejected: {reason}")
            
            # Save daily snapshot
            portfolio.save_daily_snapshot(timestamp, current_prices)
            
            # Record equity curve
            self.equity_curve.append({
                'timestamp': timestamp,
                'equity': portfolio.get_portfolio_value(current_prices),
                'cash': portfolio.cash_balance,
                'positions_value': portfolio.get_portfolio_value(current_prices) - portfolio.cash_balance
            })
        
        # Calculate final results
        self.results = self._calculate_results(portfolio, strategy)
        
        logger.info(f"Backtest completed. Total trades: {len(self.trades)}")
        
        return self.results
    
    def _apply_slippage(self, price: float, side: str) -> float:
        """Apply slippage to execution price."""
        if side == 'buy':
            return price * (1 + self.slippage)
        else:
            return price * (1 - self.slippage)
    
    def _calculate_results(self, portfolio: PortfolioManager, 
                          strategy: BaseStrategy) -> Dict:
        """Calculate comprehensive backtest results."""
        # Get performance metrics from portfolio
        performance = portfolio.get_performance_metrics()
        
        # Calculate additional metrics
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('timestamp', inplace=True)
        
        # Daily returns
        daily_returns = equity_df['equity'].pct_change().dropna()
        
        # Risk metrics
        risk_metrics = self.risk_manager.calculate_risk_metrics(daily_returns)
        
        # Trade analysis
        trades_df = pd.DataFrame([{
            'symbol': t.symbol,
            'side': t.side,
            'quantity': t.quantity,
            'price': t.price,
            'commission': t.commission,
            'executed_at': t.executed_at
        } for t in self.trades])
        
        # Calculate trade statistics
        if len(trades_df) > 0:
            buy_trades = trades_df[trades_df['side'] == 'buy']
            sell_trades = trades_df[trades_df['side'] == 'sell']
            
            avg_trade_duration = None
            if len(buy_trades) > 0 and len(sell_trades) > 0:
                # Match buy and sell trades (simplified)
                durations = []
                for symbol in trades_df['symbol'].unique():
                    symbol_buys = buy_trades[buy_trades['symbol'] == symbol].sort_values('executed_at')
                    symbol_sells = sell_trades[sell_trades['symbol'] == symbol].sort_values('executed_at')
                    
                    for i in range(min(len(symbol_buys), len(symbol_sells))):
                        duration = (symbol_sells.iloc[i]['executed_at'] - 
                                  symbol_buys.iloc[i]['executed_at']).total_seconds() / 3600
                        durations.append(duration)
                
                avg_trade_duration = np.mean(durations) if durations else 0
        else:
            avg_trade_duration = 0
        
        # Compile results
        results = {
            'strategy': strategy.__class__.__name__,
            'start_date': self.equity_curve[0]['timestamp'],
            'end_date': self.equity_curve[-1]['timestamp'],
            'initial_capital': self.initial_capital,
            'final_capital': self.equity_curve[-1]['equity'],
            'total_return': performance.get('total_return', 0),
            'annual_return': performance.get('annual_return', 0),
            'sharpe_ratio': risk_metrics.sharpe_ratio,
            'sortino_ratio': risk_metrics.sortino_ratio,
            'max_drawdown': risk_metrics.max_drawdown * 100,
            'volatility': risk_metrics.volatility * 100,
            'var_95': risk_metrics.var_95 * 100,
            'total_trades': len(self.trades),
            'win_rate': performance.get('win_rate', 0),
            'avg_trade_pnl': performance.get('avg_trade_pnl', 0),
            'avg_trade_duration_hours': avg_trade_duration,
            'profit_factor': self._calculate_profit_factor(portfolio),
            'commission_paid': sum(t.commission for t in self.trades),
            'equity_curve': equity_df,
            'trades': trades_df,
            'daily_returns': daily_returns,
            'portfolio_history': portfolio.portfolio_history
        }
        
        return results
    
    def _calculate_profit_factor(self, portfolio: PortfolioManager) -> float:
        """Calculate profit factor (gross profits / gross losses)."""
        if not self.trades:
            return 0
        
        profits = []
        losses = []
        
        # Simple P&L calculation (would be more complex with proper matching)
        for i, trade in enumerate(self.trades):
            if trade.side == 'sell':
                # Find corresponding buy
                for j in range(i-1, -1, -1):
                    if (self.trades[j].side == 'buy' and 
                        self.trades[j].symbol == trade.symbol):
                        pnl = (trade.price - self.trades[j].price) * trade.quantity - trade.commission
                        if pnl > 0:
                            profits.append(pnl)
                        else:
                            losses.append(abs(pnl))
                        break
        
        gross_profits = sum(profits)
        gross_losses = sum(losses)
        
        return gross_profits / gross_losses if gross_losses > 0 else float('inf')
    
    def plot_results(self, save_path: Optional[str] = None):
        """Generate visualization of backtest results."""
        if not self.results:
            logger.warning("No results to plot")
            return
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle(f"Backtest Results - {self.results['strategy']}", fontsize=16)
        
        # 1. Equity Curve
        ax = axes[0, 0]
        equity_df = self.results['equity_curve']
        ax.plot(equity_df.index, equity_df['equity'], label='Portfolio Value', linewidth=2)
        ax.fill_between(equity_df.index, self.initial_capital, equity_df['equity'], 
                       alpha=0.3, label='Profit/Loss')
        ax.axhline(y=self.initial_capital, color='r', linestyle='--', label='Initial Capital')
        ax.set_title('Equity Curve')
        ax.set_xlabel('Date')
        ax.set_ylabel('Portfolio Value ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Drawdown
        ax = axes[0, 1]
        cumulative_returns = (1 + self.results['daily_returns']).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max * 100
        ax.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
        ax.plot(drawdown.index, drawdown, color='red', linewidth=1)
        ax.set_title('Drawdown')
        ax.set_xlabel('Date')
        ax.set_ylabel('Drawdown (%)')
        ax.grid(True, alpha=0.3)
        
        # 3. Daily Returns Distribution
        ax = axes[1, 0]
        self.results['daily_returns'].hist(bins=50, ax=ax, alpha=0.7, color='blue')
        ax.axvline(x=0, color='r', linestyle='--')
        ax.set_title('Daily Returns Distribution')
        ax.set_xlabel('Daily Return (%)')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # 4. Monthly Returns Heatmap
        ax = axes[1, 1]
        monthly_returns = self.results['daily_returns'].resample('M').apply(
            lambda x: (1 + x).prod() - 1
        ) * 100
        
        if len(monthly_returns) > 0:
            monthly_pivot = pd.DataFrame({
                'Year': monthly_returns.index.year,
                'Month': monthly_returns.index.month,
                'Return': monthly_returns.values
            }).pivot(index='Month', columns='Year', values='Return')
            
            sns.heatmap(monthly_pivot, annot=True, fmt='.1f', cmap='RdYlGn', 
                       center=0, ax=ax, cbar_kws={'label': 'Return (%)'})
            ax.set_title('Monthly Returns Heatmap')
        
        # 5. Trade Analysis
        ax = axes[2, 0]
        if len(self.results['trades']) > 0:
            trades_by_symbol = self.results['trades'].groupby('symbol').size()
            trades_by_symbol.plot(kind='bar', ax=ax)
            ax.set_title('Trades by Symbol')
            ax.set_xlabel('Symbol')
            ax.set_ylabel('Number of Trades')
            ax.grid(True, alpha=0.3)
        
        # 6. Key Metrics
        ax = axes[2, 1]
        ax.axis('off')
        metrics_text = f"""
        Total Return: {self.results['total_return']:.2f}%
        Annual Return: {self.results['annual_return']:.2f}%
        Sharpe Ratio: {self.results['sharpe_ratio']:.2f}
        Max Drawdown: {self.results['max_drawdown']:.2f}%
        Win Rate: {self.results['win_rate']:.2f}%
        Total Trades: {self.results['total_trades']}
        Profit Factor: {self.results['profit_factor']:.2f}
        """
        ax.text(0.1, 0.5, metrics_text, transform=ax.transAxes, 
               fontsize=12, verticalalignment='center',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.set_title('Key Performance Metrics')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Results plot saved to {save_path}")
        else:
            plt.show()
    
    def export_results(self, filepath: str):
        """Export backtest results to file."""
        if not self.results:
            logger.warning("No results to export")
            return
        
        # Create results summary
        summary = {
            'strategy': self.results['strategy'],
            'start_date': str(self.results['start_date']),
            'end_date': str(self.results['end_date']),
            'initial_capital': self.results['initial_capital'],
            'final_capital': self.results['final_capital'],
            'total_return': self.results['total_return'],
            'annual_return': self.results['annual_return'],
            'sharpe_ratio': self.results['sharpe_ratio'],
            'max_drawdown': self.results['max_drawdown'],
            'total_trades': self.results['total_trades'],
            'win_rate': self.results['win_rate']
        }
        
        # Save to JSON
        import json
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=4)
        
        # Save detailed data
        base_path = filepath.rsplit('.', 1)[0]
        
        # Save equity curve
        self.results['equity_curve'].to_csv(f"{base_path}_equity_curve.csv")
        
        # Save trades
        if len(self.results['trades']) > 0:
            self.results['trades'].to_csv(f"{base_path}_trades.csv", index=False)
        
        logger.info(f"Results exported to {filepath}")