# Trading Bot Quick Start Guide

## Installation

1. **Clone the repository** (or extract the files):
```bash
cd /workspace/trading_bot
```

2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Configure the bot**:
```bash
cp config/config.example.yaml config/config.yaml
# Edit config/config.yaml with your settings
```

## Configuration

### Essential Settings

1. **Exchange API Keys** (for crypto trading):
   - Sign up for an exchange account (e.g., Binance, Coinbase)
   - Create API keys with trading permissions
   - Add keys to `config/config.yaml`

2. **Risk Management**:
   - `max_risk_per_trade`: Maximum % of portfolio to risk per trade
   - `max_positions`: Maximum number of concurrent positions
   - `stop_loss`: Default stop loss percentage

3. **Notifications** (optional):
   - Telegram: Create a bot via @BotFather and get your chat ID
   - Email: Configure SMTP settings

## Usage Examples

### 1. Backtesting

Test a strategy on historical data:

```bash
# Momentum strategy on BTC/USDT for the last year
python backtest_runner.py --strategy momentum --symbols BTC/USDT --start 2023-01-01 --end 2024-01-01 --plot

# Mean reversion on multiple symbols
python backtest_runner.py --strategy mean_reversion --symbols BTC/USDT ETH/USDT BNB/USDT --timeframe 4h

# Breakout strategy with custom date range
python backtest_runner.py --strategy breakout --symbols ETH/USDT --start 2023-06-01 --end 2023-12-31
```

### 2. Paper Trading

Test strategies with simulated trades:

```bash
# Run momentum strategy in paper mode
python main.py --mode paper --strategy momentum --symbols BTC/USDT ETH/USDT

# Mean reversion with debug logging
python main.py --mode paper --strategy mean_reversion --symbols BTC/USDT --log-level DEBUG
```

### 3. Live Trading

**⚠️ WARNING**: Live trading uses real money. Test thoroughly first!

```bash
# Live trading with momentum strategy
python main.py --mode live --strategy momentum --symbols BTC/USDT

# Multiple symbols with breakout strategy
python main.py --mode live --strategy breakout --symbols BTC/USDT ETH/USDT BNB/USDT
```

## Strategy Overview

### 1. Momentum Strategy
- **Best for**: Trending markets
- **Indicators**: RSI, MACD, Moving Averages
- **Logic**: Buys when momentum is strong in upward direction

### 2. Mean Reversion Strategy
- **Best for**: Range-bound markets
- **Indicators**: Bollinger Bands, RSI, Z-score
- **Logic**: Buys oversold conditions, sells overbought

### 3. Breakout Strategy
- **Best for**: Markets with clear support/resistance
- **Indicators**: Support/Resistance levels, Volume, ATR
- **Logic**: Trades breakouts from key levels

## Common Commands

### Check Configuration
```bash
# Validate your config file
python -c "import yaml; yaml.safe_load(open('config/config.yaml'))"
```

### Monitor Logs
```bash
# Watch live logs
tail -f logs/trading_bot_*.log

# Search for errors
grep ERROR logs/trading_bot_*.log
```

### Stop the Bot
- Press `Ctrl+C` to gracefully stop
- The bot will close all positions if configured

## Troubleshooting

### Common Issues

1. **"No module named 'ccxt'"**
   - Solution: `pip install -r requirements.txt`

2. **"API key invalid"**
   - Check your API keys in config.yaml
   - Ensure keys have trading permissions

3. **"Insufficient balance"**
   - Check your exchange balance
   - Reduce `trade_amount` in config

4. **"No data available"**
   - Check internet connection
   - Verify symbol format (e.g., BTC/USDT not BTCUSDT)

### Performance Tips

1. **Start Small**: Begin with small amounts and one symbol
2. **Use Paper Trading**: Test for at least a week before live trading
3. **Monitor Closely**: Check logs and notifications regularly
4. **Set Limits**: Use stop-losses and position limits

## Next Steps

1. **Backtest Multiple Strategies**: Find what works for your market
2. **Optimize Parameters**: Adjust strategy settings based on results
3. **Create Custom Strategies**: Extend `BaseStrategy` class
4. **Add More Indicators**: Enhance the technical analysis
5. **Implement ML Models**: Add machine learning predictions

## Support

- Check logs in the `logs/` directory
- Review the README.md for detailed documentation
- Modify strategies in the `strategies/` directory
- Adjust risk settings in `config/config.yaml`

Remember: **Always start with paper trading!**