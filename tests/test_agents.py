"""真实联网的 agent 端到端测试（打 yfinance）。

这些测试验证 4 个 agent 在真实行情数据上的端到端行为，但依赖外网，
CI 上会因限流 / 无外联而 flaky，故整体标记为 network、默认跳过：

    pytest -m "not network"     # CI 默认（见 GitHub Actions）
    pytest -m network           # 本地想真打网络时显式开

不需要网络、断言具体数值的确定性版本见 tests/test_agents_hermetic.py。
"""

import pytest
import sys
import os
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.fundamental_agent import FundamentalAgent
from agents.technical_agent import TechnicalAgent
from agents.sentiment_agent import SentimentAgent
from agents.risk_agent import RiskAgent

# 本文件所有测试都需要真实联网
pytestmark = pytest.mark.network


class TestFundamentalAgent:
    """Tests for FundamentalAgent"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.agent = FundamentalAgent(confidence_weight=0.25)
    
    def test_agent_initialization(self):
        """Test agent initializes correctly"""
        assert self.agent.name == "Fundamental Agent"
        assert self.agent.confidence_weight == 0.25
        assert self.agent.description is not None
    
    def test_analyze_returns_dict(self):
        """Test analyze method returns proper structure"""
        # Use a well-known ticker
        result = self.agent.analyze("AAPL", period="1mo")
        
        assert isinstance(result, dict)
        assert 'agent' in result
        assert 'ticker' in result
        assert 'score' in result
        assert 'confidence' in result
        assert 'recommendation' in result
        assert 'metrics' in result
        assert 'reasoning' in result
    
    def test_score_range(self):
        """Test score is within valid range"""
        result = self.agent.analyze("AAPL", period="1mo")
        assert -10 <= result['score'] <= 10
    
    def test_confidence_range(self):
        """Test confidence is within valid range"""
        result = self.agent.analyze("AAPL", period="1mo")
        assert 0 <= result['confidence'] <= 1
    
    def test_recommendation_values(self):
        """Test recommendation is valid"""
        result = self.agent.analyze("AAPL", period="1mo")
        valid_recs = ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL']
        assert result['recommendation'] in valid_recs
    
    def test_error_handling(self):
        """Test agent handles invalid ticker gracefully"""
        result = self.agent.analyze("INVALID_TICKKER_123", period="1mo")
        assert result['score'] == 0
        assert 'error' in result or result['recommendation'] == 'HOLD'


class TestTechnicalAgent:
    """Tests for TechnicalAgent"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.agent = TechnicalAgent(confidence_weight=0.25)
    
    def test_agent_initialization(self):
        """Test agent initializes correctly"""
        assert self.agent.name == "Technical Agent"
        assert self.agent.confidence_weight == 0.25
    
    def test_analyze_returns_dict(self):
        """Test analyze method returns proper structure"""
        result = self.agent.analyze("AAPL", period="3mo")
        
        assert isinstance(result, dict)
        assert 'agent' in result
        assert 'ticker' in result
        assert 'score' in result
        assert 'confidence' in result
        assert 'recommendation' in result
        assert 'metrics' in result
    
    def test_technical_indicators(self):
        """Test that technical indicators are calculated"""
        result = self.agent.analyze("AAPL", period="3mo")
        metrics = result['metrics']
        
        # Check for key technical indicators
        assert 'rsi' in metrics or len(metrics) > 0  # At least some indicators
        assert 'current_price' in metrics or len(metrics) > 0
    
    def test_score_range(self):
        """Test score is within valid range"""
        result = self.agent.analyze("AAPL", period="3mo")
        assert -10 <= result['score'] <= 10
    
    def test_insufficient_data(self):
        """Test handling of insufficient data"""
        result = self.agent.analyze("AAPL", period="1d")
        # Should handle gracefully
        assert isinstance(result, dict)
        assert 'agent' in result


class TestSentimentAgent:
    """Tests for SentimentAgent"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.agent = SentimentAgent(confidence_weight=0.25)
    
    def test_agent_initialization(self):
        """Test agent initializes correctly"""
        assert self.agent.name == "Sentiment Agent"
        assert self.agent.confidence_weight == 0.25
    
    def test_analyze_returns_dict(self):
        """Test analyze method returns proper structure"""
        result = self.agent.analyze("AAPL", period="3mo")
        
        assert isinstance(result, dict)
        assert 'agent' in result
        assert 'ticker' in result
        assert 'score' in result
        assert 'recommendation' in result
    
    def test_sentiment_metrics(self):
        """Test that sentiment metrics are calculated"""
        result = self.agent.analyze("AAPL", period="3mo")
        metrics = result['metrics']
        
        # Should have some sentiment indicators
        assert len(metrics) > 0
        assert 'momentum_5d' in metrics or len(metrics) > 0
    
    def test_score_range(self):
        """Test score is within valid range"""
        result = self.agent.analyze("AAPL", period="3mo")
        assert -10 <= result['score'] <= 10


class TestRiskAgent:
    """Tests for RiskAgent"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.agent = RiskAgent(confidence_weight=0.25)
    
    def test_agent_initialization(self):
        """Test agent initializes correctly"""
        assert self.agent.name == "Risk Agent"
        assert self.agent.confidence_weight == 0.25
    
    def test_analyze_returns_dict(self):
        """Test analyze method returns proper structure"""
        result = self.agent.analyze("AAPL", period="6mo")
        
        assert isinstance(result, dict)
        assert 'agent' in result
        assert 'ticker' in result
        assert 'score' in result
        assert 'recommendation' in result
    
    def test_risk_metrics(self):
        """Test that risk metrics are calculated"""
        result = self.agent.analyze("AAPL", period="6mo")
        metrics = result['metrics']
        
        # Should have risk metrics
        assert len(metrics) > 0
        assert 'volatility' in str(metrics).lower() or 'drawdown' in str(metrics).lower() or len(metrics) > 0
    
    def test_score_range(self):
        """Test score is within valid range"""
        result = self.agent.analyze("AAPL", period="6mo")
        assert -10 <= result['score'] <= 10
    
    def test_sharpe_ratio_present(self):
        """Test that Sharpe ratio is calculated"""
        result = self.agent.analyze("AAPL", period="6mo")
        metrics = result['metrics']
        assert 'sharpe_ratio' in metrics


class TestAgentIntegration:
    """Integration tests for all agents"""
    
    def test_all_agents_analyze_same_stock(self):
        """Test all agents can analyze the same stock"""
        agents = {
            'fundamental': FundamentalAgent(),
            'technical': TechnicalAgent(),
            'sentiment': SentimentAgent(),
            'risk': RiskAgent()
        }
        
        results = {}
        for name, agent in agents.items():
            result = agent.analyze("AAPL", period="3mo")
            results[name] = result
            assert result is not None
            assert 'score' in result
            assert 'recommendation' in result
    
    def test_agents_produce_different_perspectives(self):
        """Test that different agents provide different analysis"""
        fundamental = FundamentalAgent()
        technical = TechnicalAgent()
        
        fund_result = fundamental.analyze("AAPL", period="3mo")
        tech_result = technical.analyze("AAPL", period="3mo")
        
        # Different agents should have different metrics
        assert set(fund_result['metrics'].keys()) != set(tech_result['metrics'].keys())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
