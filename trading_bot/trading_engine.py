"""
Live Trading Engine

Implements real-time trading execution with paper trading and live trading modes.
"""

import asyncio
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Type
from datetime import datetime, timedelta
import logging
import threading
import time
import ccxt
import schedule
from dataclasses import dataclass
from enum import Enum

from data.data_fetcher import DataFetcher, DataStream
from strategies.base_strategy import BaseStrategy, Signal
from indicators.technical_indicators import TechnicalIndicators
from utils.risk_manager import RiskManager
from utils.portfolio_manager import PortfolioManager, OrderType
from utils.notifications import NotificationManager

logger = logging.getLogger(__name__)


class TradingMode(Enum):
    """Trading mode enumeration."""
    PAPER = "paper"
    LIVE = "live"


class TradingEngine:
    """
    Main trading engine for live trading execution.
    """
    
    def __init__(self, config: Dict, mode: TradingMode = TradingMode.PAPER):
        self.config = config
        self.mode = mode
        self.is_running = False
        
        # Initialize components
        self.data_fetcher = DataFetcher(config)
        self.data_stream = DataStream(self.data_fetcher)
        self.risk_manager = RiskManager(config)
        self.notification_manager = NotificationManager(config)
        
        # Initialize exchange for live trading
        if mode == TradingMode.LIVE:
            self._initialize_exchange()
        else:
            self.exchange = None
        
        # Portfolio manager
        initial_capital = config.get('backtesting', {}).get('initial_capital', 10000)
        self.portfolio = PortfolioManager(initial_capital, config)
        
        # Strategy and symbols
        self.strategy: Optional[BaseStrategy] = None
        self.symbols: List[str] = []
        self.timeframe = config.get('trading', {}).get('timeframes', ['1h'])[0]
        
        # Data storage
        self.market_data: Dict[str, pd.DataFrame] = {}
        self.last_update: Dict[str, datetime] = {}
        
        # Performance tracking
        self.start_time = None
        self.trades_today = 0
        self.daily_pnl = 0
        
    def _initialize_exchange(self):
        """Initialize exchange connection for live trading."""
        exchange_config = self.config['exchange']
        exchange_name = exchange_config['name']
        
        if exchange_name == 'yfinance':
            logger.warning("yfinance does not support live trading")
            self.exchange = None
            return
        
        exchange_class = getattr(ccxt, exchange_name)
        self.exchange = exchange_class({
            'apiKey': exchange_config['api_key'],
            'secret': exchange_config['api_secret'],
            'enableRateLimit': True,
            'options': {
                'defaultType': 'spot',
            }
        })
        
        if exchange_config.get('testnet', True):
            self.exchange.set_sandbox_mode(True)
            
        logger.info(f"Initialized {exchange_name} exchange for live trading")
    
    def set_strategy(self, strategy: BaseStrategy):
        """Set the trading strategy."""
        self.strategy = strategy
        logger.info(f"Strategy set to {strategy.__class__.__name__}")
    
    def set_symbols(self, symbols: List[str]):
        """Set the symbols to trade."""
        self.symbols = symbols
        logger.info(f"Trading symbols set to: {symbols}")
    
    async def start(self):
        """Start the trading engine."""
        if not self.strategy:
            raise ValueError("No strategy set")
        
        if not self.symbols:
            raise ValueError("No symbols set")
        
        self.is_running = True
        self.start_time = datetime.now()
        
        logger.info(f"Starting trading engine in {self.mode.value} mode")
        self.notification_manager.send_notification(
            f"Trading bot started in {self.mode.value} mode",
            f"Strategy: {self.strategy.__class__.__name__}\nSymbols: {', '.join(self.symbols)}"
        )
        
        # Initialize market data
        await self._initialize_market_data()
        
        # Start data streaming
        asyncio.create_task(self._start_data_streaming())
        
        # Start trading loop
        asyncio.create_task(self._trading_loop())
        
        # Start monitoring
        asyncio.create_task(self._monitoring_loop())
        
        # Schedule daily tasks
        schedule.every().day.at("00:00").do(self._daily_reset)
        schedule.every().hour.do(self._hourly_report)
        
        # Keep running
        while self.is_running:
            schedule.run_pending()
            await asyncio.sleep(1)
    
    async def stop(self):
        """Stop the trading engine."""
        logger.info("Stopping trading engine...")
        self.is_running = False
        
        # Close all positions if configured
        if self.config.get('trading', {}).get('close_positions_on_stop', True):
            await self._close_all_positions()
        
        # Send final report
        self._send_performance_report()
        
        self.notification_manager.send_notification(
            "Trading bot stopped",
            f"Final P&L: ${self.portfolio.realized_pnl + self.portfolio.unrealized_pnl:.2f}"
        )
    
    async def _initialize_market_data(self):
        """Initialize historical market data for all symbols."""
        for symbol in self.symbols:
            logger.info(f"Loading historical data for {symbol}")
            
            # Fetch historical data
            since = datetime.now() - timedelta(days=30)
            data = self.data_fetcher.fetch_ohlcv(symbol, self.timeframe, since=since)
            
            # Add indicators
            data = TechnicalIndicators.add_all_indicators(data)
            
            self.market_data[symbol] = data
            self.last_update[symbol] = datetime.now()
    
    async def _start_data_streaming(self):
        """Start real-time data streaming."""
        # Subscribe to data updates
        for symbol in self.symbols:
            await self.data_stream.subscribe(symbol, self._on_price_update)
        
        # Start streaming
        await self.data_stream.start_streaming()
    
    async def _on_price_update(self, symbol: str, ticker: Dict):
        """Handle real-time price updates."""
        try:
            # Update current price in portfolio
            current_prices = {symbol: ticker['last']}
            self.portfolio.update_positions(current_prices)
            
            # Check if we need to update OHLCV data
            if symbol in self.last_update:
                time_since_update = (datetime.now() - self.last_update[symbol]).seconds
                
                # Update every minute for 1m timeframe, every 5 minutes for others
                update_interval = 60 if self.timeframe == '1m' else 300
                
                if time_since_update >= update_interval:
                    await self._update_market_data(symbol)
            
        except Exception as e:
            logger.error(f"Error processing price update for {symbol}: {e}")
    
    async def _update_market_data(self, symbol: str):
        """Update market data with latest candles."""
        try:
            # Fetch latest candles
            latest_data = self.data_fetcher.fetch_ohlcv(
                symbol, 
                self.timeframe, 
                limit=100
            )
            
            # Add indicators
            latest_data = TechnicalIndicators.add_all_indicators(latest_data)
            
            # Update stored data
            self.market_data[symbol] = latest_data
            self.last_update[symbol] = datetime.now()
            
            # Check for signals
            await self._check_signals(symbol)
            
        except Exception as e:
            logger.error(f"Error updating market data for {symbol}: {e}")
    
    async def _check_signals(self, symbol: str):
        """Check for trading signals for a symbol."""
        if symbol not in self.market_data:
            return
        
        data = self.market_data[symbol]
        if len(data) < 50:  # Need minimum data
            return
        
        # Generate signal
        signal = self.strategy.generate_signals(data, symbol)
        
        if signal and signal.action in ['buy', 'sell']:
            await self._process_signal(signal)
    
    async def _process_signal(self, signal: Signal):
        """Process a trading signal."""
        try:
            # Get current prices
            current_prices = {}
            for symbol in self.symbols:
                ticker = self.data_fetcher.fetch_ticker(symbol)
                current_prices[symbol] = ticker['last']
            
            # Validate signal with risk manager
            is_valid, reason = self.risk_manager.validate_signal(
                signal,
                self.portfolio.positions,
                self.portfolio.get_portfolio_value(current_prices)
            )
            
            if not is_valid:
                logger.info(f"Signal rejected: {reason}")
                return
            
            # Calculate position size
            position_size = self.strategy.calculate_position_size(
                signal,
                self.portfolio.get_portfolio_value(current_prices),
                self.portfolio.positions
            )
            
            if position_size <= 0:
                logger.info("Position size too small, skipping signal")
                return
            
            signal.quantity = position_size
            
            # Create order
            order = self.portfolio.process_signal(signal, current_prices)
            
            if order:
                # Execute order
                await self._execute_order(order)
                
                # Send notification
                self.notification_manager.send_notification(
                    f"Order executed: {order.side.upper()} {order.symbol}",
                    f"Quantity: {order.quantity:.8f}\nPrice: ${current_prices[order.symbol]:.2f}"
                )
        
        except Exception as e:
            logger.error(f"Error processing signal: {e}")
            self.notification_manager.send_notification(
                "Error processing signal",
                str(e)
            )
    
    async def _execute_order(self, order):
        """Execute an order."""
        if self.mode == TradingMode.PAPER:
            # Paper trading - simulate execution
            ticker = self.data_fetcher.fetch_ticker(order.symbol)
            
            if order.side == 'buy':
                fill_price = ticker['ask'] or ticker['last']
            else:
                fill_price = ticker['bid'] or ticker['last']
            
            # Apply slippage
            slippage = self.config.get('trading', {}).get('slippage', 0.1) / 100
            if order.side == 'buy':
                fill_price *= (1 + slippage)
            else:
                fill_price *= (1 - slippage)
            
            # Execute in portfolio
            trade = self.portfolio.execute_order(order, fill_price)
            
            if trade:
                self.trades_today += 1
                logger.info(f"Paper trade executed: {trade.side} {trade.quantity} {trade.symbol} @ {trade.price}")
        
        else:
            # Live trading
            if not self.exchange:
                logger.error("No exchange configured for live trading")
                return
            
            try:
                # Place order on exchange
                if order.order_type == OrderType.MARKET:
                    exchange_order = self.exchange.create_order(
                        symbol=order.symbol,
                        type='market',
                        side=order.side,
                        amount=order.quantity
                    )
                else:
                    exchange_order = self.exchange.create_order(
                        symbol=order.symbol,
                        type='limit',
                        side=order.side,
                        amount=order.quantity,
                        price=order.price
                    )
                
                # Wait for fill (simplified - in practice would monitor order status)
                await asyncio.sleep(1)
                
                # Get order status
                order_info = self.exchange.fetch_order(exchange_order['id'], order.symbol)
                
                if order_info['status'] == 'closed':
                    # Order filled
                    fill_price = order_info['average'] or order_info['price']
                    trade = self.portfolio.execute_order(order, fill_price)
                    
                    if trade:
                        self.trades_today += 1
                        logger.info(f"Live trade executed: {trade.side} {trade.quantity} {trade.symbol} @ {trade.price}")
                
            except Exception as e:
                logger.error(f"Error executing live order: {e}")
                self.notification_manager.send_notification(
                    "Order execution failed",
                    f"Error: {str(e)}"
                )
    
    async def _trading_loop(self):
        """Main trading loop."""
        while self.is_running:
            try:
                # Check existing positions
                await self._manage_positions()
                
                # Sleep based on timeframe
                sleep_time = self._get_sleep_time()
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error in trading loop: {e}")
                await asyncio.sleep(60)  # Wait before retrying
    
    async def _manage_positions(self):
        """Manage existing positions."""
        current_prices = {}
        
        # Get current prices
        for symbol in self.portfolio.positions.keys():
            ticker = self.data_fetcher.fetch_ticker(symbol)
            current_prices[symbol] = ticker['last']
        
        # Check each position
        for symbol, position in list(self.portfolio.positions.items()):
            if symbol not in self.market_data:
                continue
            
            current_data = self.market_data[symbol].iloc[-1]
            
            # Check exit conditions
            should_exit, exit_reason = self.strategy.should_exit_position(
                position,
                current_data
            )
            
            if should_exit:
                # Create exit signal
                exit_signal = Signal(
                    timestamp=datetime.now(),
                    symbol=symbol,
                    action='sell' if position.side == 'long' else 'buy',
                    strength=1.0,
                    price=current_prices[symbol],
                    quantity=position.quantity,
                    confidence=1.0,
                    metadata={'exit_reason': exit_reason}
                )
                
                await self._process_signal(exit_signal)
            
            else:
                # Update stop loss if needed
                if 'atr' in current_data:
                    new_stop_loss = self.risk_manager.update_stop_loss(
                        position,
                        current_prices[symbol],
                        current_data['atr']
                    )
                    
                    if new_stop_loss and new_stop_loss != position.stop_loss:
                        position.stop_loss = new_stop_loss
                        logger.info(f"Updated stop loss for {symbol} to {new_stop_loss}")
    
    async def _monitoring_loop(self):
        """Monitor performance and system health."""
        while self.is_running:
            try:
                # Get current portfolio value
                current_prices = {}
                for symbol in self.symbols:
                    ticker = self.data_fetcher.fetch_ticker(symbol)
                    current_prices[symbol] = ticker['last']
                
                portfolio_value = self.portfolio.get_portfolio_value(current_prices)
                
                # Check for risk limits
                if portfolio_value < self.portfolio.initial_capital * 0.8:
                    logger.warning("Portfolio down 20% - consider stopping")
                    self.notification_manager.send_notification(
                        "Risk Alert",
                        f"Portfolio down 20%: ${portfolio_value:.2f}"
                    )
                
                # Log performance
                logger.info(f"Portfolio Value: ${portfolio_value:.2f} | "
                          f"P&L: ${self.portfolio.realized_pnl + self.portfolio.unrealized_pnl:.2f} | "
                          f"Trades Today: {self.trades_today}")
                
                # Sleep for 5 minutes
                await asyncio.sleep(300)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(60)
    
    async def _close_all_positions(self):
        """Close all open positions."""
        logger.info("Closing all positions...")
        
        for symbol in list(self.portfolio.positions.keys()):
            position = self.portfolio.positions[symbol]
            
            # Create market order to close
            close_signal = Signal(
                timestamp=datetime.now(),
                symbol=symbol,
                action='sell' if position.side == 'long' else 'buy',
                strength=1.0,
                price=0,  # Market order
                quantity=position.quantity,
                confidence=1.0,
                metadata={'exit_reason': 'engine_stop'}
            )
            
            await self._process_signal(close_signal)
    
    def _get_sleep_time(self) -> int:
        """Get sleep time based on timeframe."""
        timeframe_seconds = {
            '1m': 60,
            '5m': 300,
            '15m': 900,
            '30m': 1800,
            '1h': 3600,
            '4h': 14400,
            '1d': 86400
        }
        
        # Sleep for half the timeframe
        return timeframe_seconds.get(self.timeframe, 3600) // 2
    
    def _daily_reset(self):
        """Reset daily counters."""
        self.trades_today = 0
        self.daily_pnl = 0
        logger.info("Daily counters reset")
    
    def _hourly_report(self):
        """Send hourly performance report."""
        try:
            current_prices = {}
            for symbol in self.symbols:
                ticker = self.data_fetcher.fetch_ticker(symbol)
                current_prices[symbol] = ticker['last']
            
            summary = self.portfolio.get_portfolio_summary(current_prices)
            
            logger.info(f"Hourly Report - Portfolio: ${summary['portfolio_value']:.2f} | "
                       f"P&L: ${summary['total_pnl']:.2f} | "
                       f"Positions: {summary['positions_count']}")
            
        except Exception as e:
            logger.error(f"Error generating hourly report: {e}")
    
    def _send_performance_report(self):
        """Send detailed performance report."""
        try:
            current_prices = {}
            for symbol in self.symbols:
                ticker = self.data_fetcher.fetch_ticker(symbol)
                current_prices[symbol] = ticker['last']
            
            metrics = self.portfolio.get_performance_metrics()
            summary = self.portfolio.get_portfolio_summary(current_prices)
            
            report = f"""
Trading Performance Report
========================
Strategy: {self.strategy.__class__.__name__}
Mode: {self.mode.value}
Runtime: {datetime.now() - self.start_time if self.start_time else 'N/A'}

Portfolio Value: ${summary['portfolio_value']:.2f}
Total P&L: ${summary['total_pnl']:.2f}
Return: {summary['return_pct']:.2f}%

Total Trades: {metrics.get('total_trades', 0)}
Win Rate: {metrics.get('win_rate', 0):.2f}%
Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}
Max Drawdown: {metrics.get('max_drawdown', 0):.2f}%

Open Positions: {summary['positions_count']}
"""
            
            self.notification_manager.send_notification(
                "Performance Report",
                report
            )
            
        except Exception as e:
            logger.error(f"Error sending performance report: {e}")