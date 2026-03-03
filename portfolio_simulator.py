"""
Portfolio Simulator - Backtesting and Performance Analysis
Simulates trading strategies and calculates performance metrics
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import yfinance as yf
from datetime import datetime


@dataclass
class Trade:
    """Represents a single trade"""
    date: datetime
    ticker: str
    action: str  # 'BUY' or 'SELL'
    shares: int
    price: float
    value: float
    reason: str


@dataclass
class PortfolioState:
    """Current state of the portfolio"""
    cash: float
    positions: Dict[str, int]  # ticker -> shares
    total_value: float


class PortfolioSimulator:
    """
    Simulates trading strategies with virtual capital
    
    Features:
    - Multi-asset portfolio management
    - Transaction cost modeling
    - Performance metrics calculation
    - Benchmark comparison
    """
    
    def __init__(self, initial_capital: float = 100000.0, 
                 transaction_cost: float = 0.001,
                 slippage: float = 0.0005):
        """
        Initialize portfolio simulator
        
        Args:
            initial_capital: Starting cash amount
            transaction_cost: Cost per trade as fraction (default 0.1%)
            slippage: Expected slippage per trade (default 0.05%)
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        
        self.reset()
    
    def reset(self):
        """Reset portfolio to initial state"""
        self.cash = self.initial_capital
        self.positions = {}  # ticker -> shares
        self.trades = []
        self.portfolio_history = []
        self.daily_returns = []
    
    def execute_signal(self, ticker: str, signal: str, date: datetime,
                       current_price: float, position_size: float = 0.1,
                       reason: str = "") -> Optional[Trade]:
        """
        Execute a trading signal
        
        Args:
            ticker: Stock ticker
            signal: 'STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL'
            date: Trade date
            current_price: Current stock price
            position_size: Fraction of portfolio to allocate (default 10%)
            reason: Reason for the trade
            
        Returns:
            Trade object if executed, None otherwise
        """
        # Convert signal to action
        if signal in ['STRONG_BUY', 'BUY']:
            action = 'BUY'
        elif signal in ['STRONG_SELL', 'SELL']:
            action = 'SELL'
        else:
            return None  # HOLD - no action
        
        # Calculate shares to trade
        current_value = self.get_portfolio_value({ticker: current_price})
        
        if action == 'BUY':
            # Calculate how many shares to buy
            target_value = current_value * position_size
            current_position = self.positions.get(ticker, 0)
            current_position_value = current_position * current_price
            
            if target_value <= current_position_value:
                return None  # Already at or above target
            
            additional_value = target_value - current_position_value
            effective_price = current_price * (1 + self.slippage)
            shares = int(additional_value / effective_price)
            
            if shares <= 0:
                return None
            
            # Check if we have enough cash
            cost = shares * effective_price * (1 + self.transaction_cost)
            if cost > self.cash:
                shares = int(self.cash / (effective_price * (1 + self.transaction_cost)))
                if shares <= 0:
                    return None
            
            # Execute buy
            self.cash -= shares * effective_price * (1 + self.transaction_cost)
            self.positions[ticker] = self.positions.get(ticker, 0) + shares
            
            trade = Trade(
                date=date,
                ticker=ticker,
                action=action,
                shares=shares,
                price=effective_price,
                value=shares * effective_price,
                reason=reason
            )
            
        else:  # SELL
            current_position = self.positions.get(ticker, 0)
            if current_position <= 0:
                return None  # No position to sell
            
            # Sell all or portion based on signal strength
            if signal == 'STRONG_SELL':
                shares_to_sell = current_position
            else:
                shares_to_sell = int(current_position * 0.5)  # Sell half
            
            if shares_to_sell <= 0:
                return None
            
            effective_price = current_price * (1 - self.slippage)
            proceeds = shares_to_sell * effective_price * (1 - self.transaction_cost)
            
            # Execute sell
            self.cash += proceeds
            self.positions[ticker] = current_position - shares_to_sell
            
            trade = Trade(
                date=date,
                ticker=ticker,
                action=action,
                shares=shares_to_sell,
                price=effective_price,
                value=shares_to_sell * effective_price,
                reason=reason
            )
        
        self.trades.append(trade)
        return trade
    
    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """
        Calculate total portfolio value
        
        Args:
            current_prices: Dictionary of current prices by ticker
            
        Returns:
            Total portfolio value
        """
        position_value = sum(
            shares * current_prices.get(ticker, 0)
            for ticker, shares in self.positions.items()
        )
        return self.cash + position_value
    
    def get_portfolio_state(self, current_prices: Dict[str, float]) -> PortfolioState:
        """Get current portfolio state"""
        total_value = self.get_portfolio_value(current_prices)
        return PortfolioState(
            cash=self.cash,
            positions=self.positions.copy(),
            total_value=total_value
        )
    
    def run_backtest(self, signals: pd.DataFrame, price_data: Dict[str, pd.DataFrame],
                     position_size: float = 0.1) -> Dict[str, Any]:
        """
        Run backtest on historical signals
        
        Args:
            signals: DataFrame with columns: date, ticker, signal
            price_data: Dictionary of ticker -> price DataFrame
            position_size: Fraction of portfolio per position
            
        Returns:
            Dictionary with backtest results
        """
        self.reset()
        
        # Sort signals by date
        signals = signals.sort_values('date')
        
        portfolio_values = [self.initial_capital]
        dates = [signals['date'].iloc[0]] if len(signals) > 0 else []
        
        # Group signals by date
        for date in signals['date'].unique():
            date_signals = signals[signals['date'] == date]
            
            # Get current prices
            current_prices = {}
            for ticker in date_signals['ticker'].unique():
                if ticker in price_data:
                    price_df = price_data[ticker]
                    price_row = price_df[price_df.index <= date].tail(1)
                    if len(price_row) > 0:
                        current_prices[ticker] = price_row['Close'].iloc[0]
            
            # Execute signals
            for _, row in date_signals.iterrows():
                ticker = row['ticker']
                signal = row['signal']
                price = current_prices.get(ticker, 0)
                
                if price > 0:
                    self.execute_signal(
                        ticker=ticker,
                        signal=signal,
                        date=date,
                        current_price=price,
                        position_size=position_size,
                        reason=f"Signal: {signal}"
                    )
            
            # Record portfolio value
            total_value = self.get_portfolio_value(current_prices)
            portfolio_values.append(total_value)
            dates.append(date)
        
        # Calculate performance metrics
        returns = self._calculate_returns(portfolio_values)
        metrics = self._calculate_metrics(returns, portfolio_values)
        
        return {
            'portfolio_values': portfolio_values,
            'dates': dates,
            'returns': returns,
            'metrics': metrics,
            'trades': self.trades,
            'final_value': portfolio_values[-1] if portfolio_values else self.initial_capital,
            'total_return': (portfolio_values[-1] - self.initial_capital) / self.initial_capital if portfolio_values else 0
        }
    
    def _calculate_returns(self, values: List[float]) -> List[float]:
        """Calculate daily returns"""
        if len(values) < 2:
            return []
        
        returns = []
        for i in range(1, len(values)):
            ret = (values[i] - values[i-1]) / values[i-1]
            returns.append(ret)
        
        return returns
    
    def _calculate_metrics(self, returns: List[float], values: List[float]) -> Dict[str, float]:
        """Calculate performance metrics"""
        if not returns:
            return {
                'total_return': 0,
                'annualized_return': 0,
                'volatility': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'win_rate': 0,
                'profit_factor': 0
            }
        
        returns_array = np.array(returns)
        
        # Total return
        total_return = (values[-1] - values[0]) / values[0]
        
        # Annualized return (assuming 252 trading days)
        n_days = len(returns)
        if n_days > 0:
            annualized_return = (1 + total_return) ** (252 / n_days) - 1
        else:
            annualized_return = 0
        
        # Volatility
        volatility = returns_array.std() * np.sqrt(252)
        
        # Sharpe ratio (assuming 2% risk-free rate)
        risk_free = 0.02
        if volatility > 0:
            sharpe_ratio = (annualized_return - risk_free) / volatility
        else:
            sharpe_ratio = 0
        
        # Maximum drawdown
        cumulative = np.cumprod(1 + returns_array)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - running_max) / running_max
        max_drawdown = drawdowns.min()
        
        # Win rate
        winning_trades = sum(1 for r in returns_array if r > 0)
        win_rate = winning_trades / len(returns_array) if len(returns_array) > 0 else 0
        
        # Profit factor
        gains = returns_array[returns_array > 0].sum()
        losses = abs(returns_array[returns_array < 0].sum())
        profit_factor = gains / losses if losses > 0 else float('inf')
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(self.trades),
            'final_value': values[-1]
        }
    
    def compare_strategies(self, strategy_results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare multiple strategy results
        
        Args:
            strategy_results: Dictionary of strategy_name -> result dict
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison_data = []
        
        for name, result in strategy_results.items():
            metrics = result.get('metrics', {})
            comparison_data.append({
                'Strategy': name,
                'Total Return': metrics.get('total_return', 0) * 100,
                'Annualized Return': metrics.get('annualized_return', 0) * 100,
                'Volatility': metrics.get('volatility', 0) * 100,
                'Sharpe Ratio': metrics.get('sharpe_ratio', 0),
                'Max Drawdown': metrics.get('max_drawdown', 0) * 100,
                'Win Rate': metrics.get('win_rate', 0) * 100,
                'Total Trades': metrics.get('total_trades', 0)
            })
        
        return pd.DataFrame(comparison_data)
    
    def get_trade_log(self) -> pd.DataFrame:
        """Get trade log as DataFrame"""
        if not self.trades:
            return pd.DataFrame()
        
        data = []
        for trade in self.trades:
            data.append({
                'Date': trade.date,
                'Ticker': trade.ticker,
                'Action': trade.action,
                'Shares': trade.shares,
                'Price': trade.price,
                'Value': trade.value,
                'Reason': trade.reason
            })
        
        return pd.DataFrame(data)
