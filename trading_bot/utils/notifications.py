"""
Notification Manager

Handles sending notifications via various channels (Telegram, Email, etc.)
"""

import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, Optional
import requests

logger = logging.getLogger(__name__)


class NotificationManager:
    """Manages notifications across different channels."""
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Telegram settings
        self.telegram_enabled = config.get('notifications', {}).get('telegram', {}).get('enabled', False)
        self.telegram_token = config.get('notifications', {}).get('telegram', {}).get('bot_token', '')
        self.telegram_chat_id = config.get('notifications', {}).get('telegram', {}).get('chat_id', '')
        
        # Email settings
        self.email_enabled = config.get('notifications', {}).get('email', {}).get('enabled', False)
        self.smtp_server = config.get('notifications', {}).get('email', {}).get('smtp_server', '')
        self.smtp_port = config.get('notifications', {}).get('email', {}).get('smtp_port', 587)
        self.email_address = config.get('notifications', {}).get('email', {}).get('email', '')
        self.email_password = config.get('notifications', {}).get('email', {}).get('password', '')
        self.email_recipient = config.get('notifications', {}).get('email', {}).get('recipient', '')
        
    def send_notification(self, title: str, message: str, priority: str = 'normal'):
        """
        Send notification through all enabled channels.
        
        Args:
            title: Notification title
            message: Notification message
            priority: Priority level (low, normal, high)
        """
        if self.telegram_enabled:
            self._send_telegram(title, message, priority)
        
        if self.email_enabled:
            self._send_email(title, message, priority)
        
        # Always log notifications
        logger.info(f"Notification - {title}: {message}")
    
    def _send_telegram(self, title: str, message: str, priority: str):
        """Send notification via Telegram."""
        try:
            # Format message
            if priority == 'high':
                formatted_message = f"🚨 *{title}*\n\n{message}"
            elif priority == 'low':
                formatted_message = f"ℹ️ {title}\n\n{message}"
            else:
                formatted_message = f"📊 *{title}*\n\n{message}"
            
            # Send to Telegram API
            url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
            data = {
                'chat_id': self.telegram_chat_id,
                'text': formatted_message,
                'parse_mode': 'Markdown'
            }
            
            response = requests.post(url, data=data)
            
            if response.status_code != 200:
                logger.error(f"Failed to send Telegram notification: {response.text}")
            
        except Exception as e:
            logger.error(f"Error sending Telegram notification: {e}")
    
    def _send_email(self, title: str, message: str, priority: str):
        """Send notification via email."""
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.email_address
            msg['To'] = self.email_recipient
            msg['Subject'] = f"[Trading Bot - {priority.upper()}] {title}"
            
            # Add priority header
            if priority == 'high':
                msg['X-Priority'] = '1'
            elif priority == 'low':
                msg['X-Priority'] = '5'
            
            # Add body
            body = f"{title}\n\n{message}\n\n---\nSent by Trading Bot"
            msg.attach(MIMEText(body, 'plain'))
            
            # Send email
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.email_address, self.email_password)
                server.send_message(msg)
            
        except Exception as e:
            logger.error(f"Error sending email notification: {e}")
    
    def send_trade_notification(self, trade_type: str, symbol: str, 
                              quantity: float, price: float, 
                              reason: Optional[str] = None):
        """Send trade-specific notification."""
        title = f"Trade Executed: {trade_type.upper()} {symbol}"
        
        message = f"""
Symbol: {symbol}
Type: {trade_type.upper()}
Quantity: {quantity:.8f}
Price: ${price:.2f}
Value: ${quantity * price:.2f}
"""
        
        if reason:
            message += f"Reason: {reason}\n"
        
        # Trade notifications are high priority
        self.send_notification(title, message, 'high')
    
    def send_error_notification(self, error_type: str, error_message: str):
        """Send error notification."""
        title = f"Error: {error_type}"
        message = f"An error occurred:\n\n{error_message}"
        
        self.send_notification(title, message, 'high')
    
    def send_daily_summary(self, summary: Dict):
        """Send daily performance summary."""
        title = "Daily Trading Summary"
        
        message = f"""
Date: {summary.get('date', 'N/A')}
        
Performance:
- Starting Balance: ${summary.get('starting_balance', 0):.2f}
- Ending Balance: ${summary.get('ending_balance', 0):.2f}
- Daily P&L: ${summary.get('daily_pnl', 0):.2f}
- Daily Return: {summary.get('daily_return', 0):.2f}%

Trading Activity:
- Total Trades: {summary.get('total_trades', 0)}
- Winning Trades: {summary.get('winning_trades', 0)}
- Losing Trades: {summary.get('losing_trades', 0)}
- Win Rate: {summary.get('win_rate', 0):.2f}%

Risk Metrics:
- Max Drawdown: {summary.get('max_drawdown', 0):.2f}%
- Sharpe Ratio: {summary.get('sharpe_ratio', 0):.2f}
"""
        
        self.send_notification(title, message, 'normal')