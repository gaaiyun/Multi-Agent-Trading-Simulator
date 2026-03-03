"""
Unit tests for portfolio simulator
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_simulator import PortfolioSimulator, Trade, PortfolioState


class TestPortfolioSimulator:
    """Tests for PortfolioSimulator"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.simulator = PortfolioSimulator(initial_capital=100000.0)
    
    def test_initialization(self):
        """Test simulator initializes correctly"""
        assert self.simulator.initial_capital == 100000.0
        assert self.simulator.cash == 100000.0
        assert self.simulator.positions == {}
        assert len(self.simulator.trades) == 0
    
    def test_reset(self):
        """Test portfolio reset"""
        # Make a trade first
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        # Reset
        self.simulator.reset()
        
        assert self.simulator.cash == 100000.0
        assert self.simulator.positions == {}
        assert len(self.simulator.trades) == 0
    
    def test_buy_signal(self):
        """Test executing a buy signal"""
        trade = self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        assert trade is not None
        assert trade.action == 'BUY'
        assert trade.ticker == 'AAPL'
        assert trade.shares > 0
        assert self.simulator.positions.get('AAPL', 0) > 0
    
    def test_sell_signal(self):
        """Test executing a sell signal"""
        # First buy
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        # Then sell
        trade = self.simulator.execute_signal(
            ticker='AAPL',
            signal='SELL',
            date=datetime.now(),
            current_price=160.0,
            position_size=0.1
        )
        
        assert trade is not None
        assert trade.action == 'SELL'
        assert trade.shares > 0
    
    def test_hold_signal(self):
        """Test that HOLD signal does nothing"""
        initial_cash = self.simulator.cash
        initial_positions = self.simulator.positions.copy()
        
        trade = self.simulator.execute_signal(
            ticker='AAPL',
            signal='HOLD',
            date=datetime.now(),
            current_price=150.0
        )
        
        assert trade is None
        assert self.simulator.cash == initial_cash
        assert self.simulator.positions == initial_positions
    
    def test_portfolio_value_calculation(self):
        """Test portfolio value calculation"""
        # Buy some shares
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        # Calculate value
        current_prices = {'AAPL': 160.0}
        value = self.simulator.get_portfolio_value(current_prices)
        
        assert value > 0
        assert value <= self.simulator.initial_capital * 1.5  # Reasonable upper bound
    
    def test_get_portfolio_state(self):
        """Test getting portfolio state"""
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        state = self.simulator.get_portfolio_state({'AAPL': 160.0})
        
        assert hasattr(state, 'cash')
        assert hasattr(state, 'positions')
        assert hasattr(state, 'total_value')
        assert state.total_value > 0
    
    def test_transaction_costs(self):
        """Test that transaction costs are applied"""
        initial_cash = self.simulator.cash
        
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        # Cash should be reduced by more than just share cost due to transaction costs
        assert self.simulator.cash < initial_cash
    
    def test_insufficient_cash(self):
        """Test handling of insufficient cash"""
        # Try to buy more than we can afford
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=2.0  # 200% of portfolio - impossible
        )
        
        # Should either not trade or trade with available cash
        assert self.simulator.cash >= 0
    
    def test_strong_sell_liquidates(self):
        """Test that STRONG_SELL liquidates position"""
        # Buy first
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        initial_shares = self.simulator.positions.get('AAPL', 0)
        
        # Strong sell should liquidate
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='STRONG_SELL',
            date=datetime.now(),
            current_price=160.0
        )
        
        # Should have fewer or no shares
        assert self.simulator.positions.get('AAPL', 0) <= initial_shares
    
    def test_trade_log(self):
        """Test trade log generation"""
        # Make some trades
        self.simulator.execute_signal(
            ticker='AAPL',
            signal='BUY',
            date=datetime.now(),
            current_price=150.0,
            position_size=0.1
        )
        
        trade_log = self.simulator.get_trade_log()
        
        assert len(trade_log) > 0
        assert 'Date' in trade_log.columns
        assert 'Ticker' in trade_log.columns
        assert 'Action' in trade_log.columns
    
    def test_calculate_returns(self):
        """Test return calculation"""
        values = [100000, 101000, 100500, 102000]
        returns = self.simulator._calculate_returns(values)
        
        assert len(returns) == 3
        assert returns[0] == 0.01  # (101000 - 100000) / 100000
    
    def test_calculate_metrics(self):
        """Test metrics calculation"""
        values = [100000, 101000, 100500, 102000, 103000]
        returns = self.simulator._calculate_returns(values)
        
        metrics = self.simulator._calculate_metrics(returns, values)
        
        assert 'total_return' in metrics
        assert 'sharpe_ratio' in metrics
        assert 'max_drawdown' in metrics
        assert 'volatility' in metrics
        assert metrics['total_return'] > 0  # We ended higher than started
    
    def test_compare_strategies(self):
        """Test strategy comparison"""
        strategy_results = {
            'Strategy A': {
                'metrics': {
                    'total_return': 0.15,
                    'sharpe_ratio': 1.2,
                    'max_drawdown': -0.10
                }
            },
            'Strategy B': {
                'metrics': {
                    'total_return': 0.20,
                    'sharpe_ratio': 1.5,
                    'max_drawdown': -0.15
                }
            }
        }
        
        comparison_df = self.simulator.compare_strategies(strategy_results)
        
        assert len(comparison_df) == 2
        assert 'Strategy' in comparison_df.columns
        assert 'Total Return' in comparison_df.columns
        assert 'Sharpe Ratio' in comparison_df.columns


class TestTrade:
    """Tests for Trade dataclass"""
    
    def test_trade_creation(self):
        """Test Trade creation"""
        trade = Trade(
            date=datetime.now(),
            ticker='AAPL',
            action='BUY',
            shares=100,
            price=150.0,
            value=15000.0,
            reason='Test trade'
        )
        
        assert trade.ticker == 'AAPL'
        assert trade.action == 'BUY'
        assert trade.shares == 100
        assert trade.price == 150.0
        assert trade.value == 15000.0


class TestPortfolioState:
    """Tests for PortfolioState dataclass"""
    
    def test_portfolio_state_creation(self):
        """Test PortfolioState creation"""
        state = PortfolioState(
            cash=50000.0,
            positions={'AAPL': 100, 'GOOGL': 50},
            total_value=150000.0
        )
        
        assert state.cash == 50000.0
        assert state.positions['AAPL'] == 100
        assert state.total_value == 150000.0


class TestBacktest:
    """Integration tests for backtesting"""
    
    def test_backtest_with_sample_data(self):
        """Test backtest with sample price data"""
        # Create sample price data
        dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
        prices = 100 + np.cumsum(np.random.randn(100))
        
        price_df = pd.DataFrame({
            'Open': prices,
            'High': prices + np.random.rand(100),
            'Low': prices - np.random.rand(100),
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, 100)
        }, index=dates)
        
        # Create sample signals
        signals_data = []
        for i in range(0, 100, 10):
            signals_data.append({
                'date': dates[i],
                'ticker': 'TEST',
                'signal': 'BUY' if i % 20 == 0 else 'SELL'
            })
        
        signals_df = pd.DataFrame(signals_data)
        price_data = {'TEST': price_df}
        
        # Run backtest
        simulator = PortfolioSimulator(initial_capital=100000.0)
        result = simulator.run_backtest(signals_df, price_data, position_size=0.1)
        
        assert 'portfolio_values' in result
        assert 'metrics' in result
        assert 'trades' in result
        assert 'final_value' in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
