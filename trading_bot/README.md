# Trading Bot - Autopilot Trading Algorithm

An advanced Python-based trading bot with autopilot capabilities, featuring multiple trading strategies, risk management, and backtesting.

## Features

- **Market Data Integration**: Support for multiple exchanges via CCXT and Yahoo Finance
- **Technical Indicators**: Built-in technical analysis indicators (MA, RSI, MACD, Bollinger Bands, etc.)
- **Trading Strategies**: Multiple configurable strategies (Mean Reversion, Momentum, Breakout)
- **Risk Management**: Position sizing, stop-loss, take-profit, and portfolio management
- **Backtesting**: Historical data backtesting with performance metrics
- **Live Trading**: Real-time trading execution with paper trading mode
- **Notifications**: Telegram bot integration for trade alerts
- **Logging**: Comprehensive logging and monitoring

## Installation

1. Clone the repository:
```bash
cd /workspace/trading_bot
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure your settings:
```bash
cp config/config.example.yaml config/config.yaml
# Edit config.yaml with your API keys and preferences
```

## Usage

### Backtesting
```bash
python backtest_runner.py --strategy momentum --symbol BTC/USDT --start 2023-01-01 --end 2024-01-01
```

### Live Trading (Paper Mode)
```bash
python main.py --mode paper --strategy mean_reversion
```

### Live Trading (Real Mode)
```bash
python main.py --mode live --strategy momentum
```

## Configuration

Edit `config/config.yaml` to set:
- Exchange API credentials
- Trading pairs
- Strategy parameters
- Risk management rules
- Notification settings

## Strategies

1. **Momentum Strategy**: Trades based on price momentum and trend following
2. **Mean Reversion**: Exploits price deviations from moving averages
3. **Breakout Strategy**: Identifies and trades price breakouts
4. **Custom Strategy**: Implement your own in `strategies/custom_strategy.py`

## Risk Warning

⚠️ **IMPORTANT**: Trading cryptocurrencies and financial instruments carries significant risk. This bot is for educational purposes. Always test thoroughly with paper trading before using real funds.

## License

MIT License