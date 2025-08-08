#!/usr/bin/env python3
"""
Trading Bot Main Application

Main entry point for the automated trading bot with support for
live trading, paper trading, and backtesting modes.
"""

import argparse
import asyncio
import yaml
import logging
import os
import sys
from datetime import datetime
import signal

from trading_engine import TradingEngine, TradingMode
from strategies.momentum_strategy import MomentumStrategy
from strategies.mean_reversion_strategy import MeanReversionStrategy
from strategies.breakout_strategy import BreakoutStrategy

# Configure logging
def setup_logging(log_level: str = 'INFO'):
    """Setup logging configuration."""
    os.makedirs('logs', exist_ok=True)
    
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(log_format))
    
    # File handler
    file_handler = logging.FileHandler(
        f'logs/trading_bot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    )
    file_handler.setFormatter(logging.Formatter(log_format))
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        handlers=[console_handler, file_handler]
    )
    
    # Reduce noise from some libraries
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('ccxt').setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class TradingBotApp:
    """Main trading bot application."""
    
    def __init__(self, config_path: str):
        self.config = load_config(config_path)
        self.engine = None
        self.is_running = False
        
    async def run(self, mode: str, strategy_name: str, symbols: list):
        """Run the trading bot."""
        try:
            # Initialize trading mode
            trading_mode = TradingMode.PAPER if mode == 'paper' else TradingMode.LIVE
            
            # Initialize trading engine
            self.engine = TradingEngine(self.config, trading_mode)
            
            # Initialize strategy
            strategy_map = {
                'momentum': MomentumStrategy,
                'mean_reversion': MeanReversionStrategy,
                'breakout': BreakoutStrategy
            }
            
            if strategy_name not in strategy_map:
                raise ValueError(f"Unknown strategy: {strategy_name}")
            
            strategy = strategy_map[strategy_name](self.config)
            self.engine.set_strategy(strategy)
            
            # Set symbols
            if not symbols:
                symbols = self.config.get('trading', {}).get('symbols', ['BTC/USDT'])
            self.engine.set_symbols(symbols)
            
            # Start engine
            self.is_running = True
            logger.info(f"Starting trading bot in {mode} mode with {strategy_name} strategy")
            logger.info(f"Trading symbols: {symbols}")
            
            await self.engine.start()
            
        except KeyboardInterrupt:
            logger.info("Received keyboard interrupt")
            await self.stop()
        except Exception as e:
            logger.error(f"Error running trading bot: {e}", exc_info=True)
            await self.stop()
    
    async def stop(self):
        """Stop the trading bot."""
        logger.info("Stopping trading bot...")
        self.is_running = False
        
        if self.engine:
            await self.engine.stop()
        
        logger.info("Trading bot stopped")


def main():
    parser = argparse.ArgumentParser(description='Automated Trading Bot')
    
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['paper', 'live'],
                       help='Trading mode (paper or live)')
    parser.add_argument('--strategy', type=str, required=True,
                       choices=['momentum', 'mean_reversion', 'breakout'],
                       help='Trading strategy to use')
    parser.add_argument('--symbols', type=str, nargs='+',
                       help='Symbols to trade (overrides config)')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Check config file
    if not os.path.exists(args.config):
        # Try example config
        example_config = args.config.replace('config.yaml', 'config.example.yaml')
        if os.path.exists(example_config):
            logger.info(f"Using example config from {example_config}")
            config_path = example_config
        else:
            logger.error(f"Configuration file not found: {args.config}")
            sys.exit(1)
    else:
        config_path = args.config
    
    # Confirm live trading
    if args.mode == 'live':
        print("\n" + "="*60)
        print("WARNING: LIVE TRADING MODE")
        print("="*60)
        print("You are about to start the bot in LIVE TRADING mode.")
        print("This will execute real trades with real money.")
        print("Make sure you have:")
        print("- Tested your strategy thoroughly with backtesting")
        print("- Verified your API keys and permissions")
        print("- Set appropriate risk limits in your configuration")
        print("- Sufficient balance in your exchange account")
        print("="*60)
        
        response = input("\nAre you sure you want to continue? (yes/no): ")
        if response.lower() != 'yes':
            print("Live trading cancelled.")
            sys.exit(0)
    
    # Create and run application
    app = TradingBotApp(config_path)
    
    # Setup signal handlers
    def signal_handler(signum, frame):
        logger.info("Received signal to stop")
        asyncio.create_task(app.stop())
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run the bot
    try:
        asyncio.run(app.run(args.mode, args.strategy, args.symbols))
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()