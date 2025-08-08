#!/usr/bin/env python3
"""
Backtest Runner Script

Run backtests for different strategies with command-line interface.
"""

import argparse
import yaml
from datetime import datetime, timedelta
import logging
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest.backtester import Backtester
from strategies.momentum_strategy import MomentumStrategy
from strategies.mean_reversion_strategy import MeanReversionStrategy
from strategies.breakout_strategy import BreakoutStrategy

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Run trading strategy backtest')
    
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--strategy', type=str, required=True,
                       choices=['momentum', 'mean_reversion', 'breakout'],
                       help='Strategy to backtest')
    parser.add_argument('--symbols', type=str, nargs='+', 
                       default=['BTC/USDT', 'ETH/USDT'],
                       help='Symbols to trade')
    parser.add_argument('--start', type=str, 
                       default=(datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d'),
                       help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str,
                       default=datetime.now().strftime('%Y-%m-%d'),
                       help='End date (YYYY-MM-DD)')
    parser.add_argument('--timeframe', type=str, default='1h',
                       help='Data timeframe (1m, 5m, 15m, 30m, 1h, 4h, 1d)')
    parser.add_argument('--output', type=str, default='results/',
                       help='Output directory for results')
    parser.add_argument('--plot', action='store_true',
                       help='Generate and save result plots')
    
    args = parser.parse_args()
    
    # Load configuration
    if not os.path.exists(args.config):
        # Try example config
        example_config = args.config.replace('config.yaml', 'config.example.yaml')
        if os.path.exists(example_config):
            logger.info(f"Using example config from {example_config}")
            config = load_config(example_config)
        else:
            logger.error(f"Configuration file not found: {args.config}")
            return
    else:
        config = load_config(args.config)
    
    # Parse dates
    start_date = datetime.strptime(args.start, '%Y-%m-%d')
    end_date = datetime.strptime(args.end, '%Y-%m-%d')
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Initialize strategy
    strategy_map = {
        'momentum': MomentumStrategy,
        'mean_reversion': MeanReversionStrategy,
        'breakout': BreakoutStrategy
    }
    
    strategy_class = strategy_map[args.strategy]
    strategy = strategy_class(config)
    
    logger.info(f"Running backtest for {args.strategy} strategy")
    logger.info(f"Symbols: {args.symbols}")
    logger.info(f"Period: {start_date} to {end_date}")
    logger.info(f"Timeframe: {args.timeframe}")
    
    # Initialize backtester
    backtester = Backtester(config)
    
    # Run backtest
    try:
        results = backtester.run(
            strategy=strategy,
            symbols=args.symbols,
            start_date=start_date,
            end_date=end_date,
            timeframe=args.timeframe
        )
        
        if results:
            # Print summary
            print("\n" + "="*60)
            print("BACKTEST RESULTS SUMMARY")
            print("="*60)
            print(f"Strategy: {results['strategy']}")
            print(f"Period: {results['start_date']} to {results['end_date']}")
            print(f"Initial Capital: ${results['initial_capital']:,.2f}")
            print(f"Final Capital: ${results['final_capital']:,.2f}")
            print(f"Total Return: {results['total_return']:.2f}%")
            print(f"Annual Return: {results['annual_return']:.2f}%")
            print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
            print(f"Max Drawdown: {results['max_drawdown']:.2f}%")
            print(f"Win Rate: {results['win_rate']:.2f}%")
            print(f"Total Trades: {results['total_trades']}")
            print(f"Profit Factor: {results['profit_factor']:.2f}")
            print("="*60)
            
            # Export results
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(
                args.output, 
                f"{args.strategy}_backtest_{timestamp}.json"
            )
            backtester.export_results(output_file)
            print(f"\nDetailed results exported to: {output_file}")
            
            # Generate plots
            if args.plot:
                plot_file = os.path.join(
                    args.output,
                    f"{args.strategy}_backtest_{timestamp}.png"
                )
                backtester.plot_results(save_path=plot_file)
                print(f"Results plot saved to: {plot_file}")
        else:
            logger.error("Backtest failed - no results generated")
            
    except Exception as e:
        logger.error(f"Backtest failed: {str(e)}", exc_info=True)
        return


if __name__ == '__main__':
    main()