"""
Market Data Fetcher Module

Handles fetching historical and real-time market data from various sources.
Supports both cryptocurrency exchanges (via CCXT) and traditional markets (via yfinance).
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import ccxt
import yfinance as yf
from typing import Dict, List, Optional, Union
import logging
from functools import lru_cache
import time
import asyncio

logger = logging.getLogger(__name__)


class DataFetcher:
    """Unified data fetcher for multiple data sources."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.exchange = None
        self.initialize_exchange()
        
    def initialize_exchange(self):
        """Initialize the exchange connection based on configuration."""
        if self.config['exchange']['name'] != 'yfinance':
            exchange_name = self.config['exchange']['name']
            exchange_class = getattr(ccxt, exchange_name)
            
            self.exchange = exchange_class({
                'apiKey': self.config['exchange']['api_key'],
                'secret': self.config['exchange']['api_secret'],
                'enableRateLimit': True,
                'options': {
                    'defaultType': 'spot',
                }
            })
            
            if self.config['exchange']['testnet']:
                self.exchange.set_sandbox_mode(True)
                
            logger.info(f"Initialized {exchange_name} exchange connection")
    
    def fetch_ohlcv(self, symbol: str, timeframe: str = '1h', 
                    since: Optional[datetime] = None, limit: int = 500) -> pd.DataFrame:
        """
        Fetch OHLCV data for a given symbol.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC/USDT' or 'AAPL')
            timeframe: Candle timeframe (e.g., '1m', '5m', '1h', '1d')
            since: Start datetime for historical data
            limit: Maximum number of candles to fetch
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            if self._is_crypto_symbol(symbol):
                return self._fetch_crypto_ohlcv(symbol, timeframe, since, limit)
            else:
                return self._fetch_stock_ohlcv(symbol, timeframe, since, limit)
        except Exception as e:
            logger.error(f"Error fetching OHLCV data for {symbol}: {e}")
            raise
    
    def _is_crypto_symbol(self, symbol: str) -> bool:
        """Check if symbol is a cryptocurrency pair."""
        return '/' in symbol
    
    def _fetch_crypto_ohlcv(self, symbol: str, timeframe: str, 
                           since: Optional[datetime], limit: int) -> pd.DataFrame:
        """Fetch cryptocurrency OHLCV data via CCXT."""
        if not self.exchange:
            raise ValueError("No exchange configured for cryptocurrency data")
        
        # Convert since datetime to timestamp
        since_ts = None
        if since:
            since_ts = int(since.timestamp() * 1000)
        
        # Fetch data
        ohlcv = self.exchange.fetch_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            since=since_ts,
            limit=limit
        )
        
        # Convert to DataFrame
        df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def _fetch_stock_ohlcv(self, symbol: str, timeframe: str, 
                          since: Optional[datetime], limit: int) -> pd.DataFrame:
        """Fetch stock/forex OHLCV data via yfinance."""
        # Map timeframes to yfinance intervals
        interval_map = {
            '1m': '1m', '5m': '5m', '15m': '15m', '30m': '30m',
            '1h': '60m', '4h': '60m', '1d': '1d', '1w': '1wk'
        }
        
        interval = interval_map.get(timeframe, '1d')
        
        # Calculate period
        if since:
            period = None
            start = since
            end = datetime.now()
        else:
            # Map to yfinance period
            period_days = limit if timeframe == '1d' else limit // 24
            period = f"{min(period_days, 730)}d"
            start = None
            end = None
        
        # Fetch data
        ticker = yf.Ticker(symbol)
        
        if period:
            df = ticker.history(period=period, interval=interval)
        else:
            df = ticker.history(start=start, end=end, interval=interval)
        
        # Rename columns to match crypto format
        df.columns = df.columns.str.lower()
        
        return df
    
    def fetch_ticker(self, symbol: str) -> Dict:
        """
        Fetch current ticker data for a symbol.
        
        Returns:
            Dict with bid, ask, last price, etc.
        """
        try:
            if self._is_crypto_symbol(symbol):
                ticker = self.exchange.fetch_ticker(symbol)
                return {
                    'bid': ticker['bid'],
                    'ask': ticker['ask'],
                    'last': ticker['last'],
                    'volume': ticker['baseVolume'],
                    'timestamp': ticker['timestamp']
                }
            else:
                ticker = yf.Ticker(symbol)
                info = ticker.info
                return {
                    'bid': info.get('bid', 0),
                    'ask': info.get('ask', 0),
                    'last': info.get('regularMarketPrice', 0),
                    'volume': info.get('volume', 0),
                    'timestamp': int(time.time() * 1000)
                }
        except Exception as e:
            logger.error(f"Error fetching ticker for {symbol}: {e}")
            raise
    
    def fetch_order_book(self, symbol: str, limit: int = 10) -> Dict:
        """
        Fetch order book data for a symbol.
        
        Returns:
            Dict with bids and asks
        """
        if not self._is_crypto_symbol(symbol):
            raise ValueError("Order book only available for cryptocurrency pairs")
        
        try:
            order_book = self.exchange.fetch_order_book(symbol, limit)
            return {
                'bids': order_book['bids'],
                'asks': order_book['asks'],
                'timestamp': order_book['timestamp']
            }
        except Exception as e:
            logger.error(f"Error fetching order book for {symbol}: {e}")
            raise
    
    def fetch_trades(self, symbol: str, limit: int = 100) -> List[Dict]:
        """
        Fetch recent trades for a symbol.
        
        Returns:
            List of recent trades
        """
        if not self._is_crypto_symbol(symbol):
            raise ValueError("Recent trades only available for cryptocurrency pairs")
        
        try:
            trades = self.exchange.fetch_trades(symbol, limit=limit)
            return [{
                'timestamp': trade['timestamp'],
                'price': trade['price'],
                'amount': trade['amount'],
                'side': trade['side']
            } for trade in trades]
        except Exception as e:
            logger.error(f"Error fetching trades for {symbol}: {e}")
            raise
    
    @lru_cache(maxsize=128)
    def get_symbol_info(self, symbol: str) -> Dict:
        """
        Get symbol information (min trade size, precision, etc.).
        
        Returns:
            Dict with symbol information
        """
        try:
            if self._is_crypto_symbol(symbol):
                markets = self.exchange.load_markets()
                market = markets.get(symbol, {})
                return {
                    'min_amount': market.get('limits', {}).get('amount', {}).get('min', 0),
                    'min_cost': market.get('limits', {}).get('cost', {}).get('min', 0),
                    'amount_precision': market.get('precision', {}).get('amount', 8),
                    'price_precision': market.get('precision', {}).get('price', 8),
                    'base': market.get('base', ''),
                    'quote': market.get('quote', '')
                }
            else:
                ticker = yf.Ticker(symbol)
                info = ticker.info
                return {
                    'min_amount': 1,
                    'min_cost': 0,
                    'amount_precision': 0,
                    'price_precision': 2,
                    'base': symbol,
                    'quote': info.get('currency', 'USD')
                }
        except Exception as e:
            logger.error(f"Error fetching symbol info for {symbol}: {e}")
            raise
    
    def fetch_multiple_symbols(self, symbols: List[str], timeframe: str = '1h',
                             limit: int = 100) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV data for multiple symbols.
        
        Returns:
            Dict mapping symbols to DataFrames
        """
        data = {}
        for symbol in symbols:
            try:
                data[symbol] = self.fetch_ohlcv(symbol, timeframe, limit=limit)
                logger.info(f"Fetched data for {symbol}")
            except Exception as e:
                logger.error(f"Failed to fetch data for {symbol}: {e}")
                continue
        
        return data


class DataStream:
    """Real-time data streaming for live trading."""
    
    def __init__(self, data_fetcher: DataFetcher):
        self.data_fetcher = data_fetcher
        self.callbacks = {}
        
    def subscribe(self, symbol: str, callback):
        """Subscribe to real-time updates for a symbol."""
        if symbol not in self.callbacks:
            self.callbacks[symbol] = []
        self.callbacks[symbol].append(callback)
        logger.info(f"Subscribed to {symbol} data stream")
    
    def unsubscribe(self, symbol: str, callback):
        """Unsubscribe from a symbol's updates."""
        if symbol in self.callbacks:
            self.callbacks[symbol].remove(callback)
            if not self.callbacks[symbol]:
                del self.callbacks[symbol]
        logger.info(f"Unsubscribed from {symbol} data stream")
    
    async def start_streaming(self):
        """Start the data streaming process."""
        # This would typically connect to websocket streams
        # For now, we'll use polling as a simple implementation
        while True:
            for symbol in self.callbacks:
                try:
                    ticker = self.data_fetcher.fetch_ticker(symbol)
                    for callback in self.callbacks[symbol]:
                        await callback(symbol, ticker)
                except Exception as e:
                    logger.error(f"Error streaming data for {symbol}: {e}")
            
            await asyncio.sleep(1)  # Poll every second