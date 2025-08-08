"""
Trading Bot - Automated Trading System

A comprehensive trading bot with multiple strategies, risk management,
and support for both backtesting and live trading.
"""

__version__ = "1.0.0"
__author__ = "Trading Bot Team"

from .trading_engine import TradingEngine, TradingMode
from .backtest.backtester import Backtester

__all__ = ['TradingEngine', 'TradingMode', 'Backtester']