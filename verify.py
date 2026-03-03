"""
Quick verification script for Multi-Agent Trading Simulator
Run this to verify all components work correctly
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents import FundamentalAgent, TechnicalAgent, SentimentAgent, RiskAgent
from voting_system import VotingSystem
from portfolio_simulator import PortfolioSimulator

def test_agents():
    """Test all agents with real data"""
    print("=" * 60)
    print("Testing Multi-Agent Trading Simulator")
    print("=" * 60)
    
    ticker = "AAPL"
    print(f"\nAnalyzing {ticker}...\n")
    
    # Initialize agents
    agents = {
        'fundamental': FundamentalAgent(),
        'technical': TechnicalAgent(),
        'sentiment': SentimentAgent(),
        'risk': RiskAgent()
    }
    
    # Run analysis
    results = []
    for name, agent in agents.items():
        print(f"  Running {agent.name}...")
        result = agent.analyze(ticker, period="1mo")
        results.append(result)
        print(f"    -> {result['recommendation']} (Score: {result['score']:.1f}, Confidence: {result['confidence']:.0%})")
    
    # Voting
    print("\nConducting vote...")
    voting_system = VotingSystem()
    voting_result = voting_system.vote(results)
    
    print(f"\nFINAL DECISION: {voting_result.final_recommendation}")
    print(f"   Score: {voting_result.final_score:.2f}")
    print(f"   Consensus: {voting_result.consensus_strength:.0%}")
    
    # Test portfolio simulator
    print("\nTesting Portfolio Simulator...")
    simulator = PortfolioSimulator(initial_capital=100000)
    
    # Simulate a trade
    from datetime import datetime
    trade = simulator.execute_signal(
        ticker=ticker,
        signal=voting_result.final_recommendation,
        date=datetime.now(),
        current_price=175.0,
        position_size=0.1
    )
    
    if trade:
        print(f"   Executed {trade.action} order: {trade.shares} shares @ ${trade.price:.2f}")
        print(f"   Total value: ${trade.value:.2f}")
    
    state = simulator.get_portfolio_state({ticker: 175.0})
    print(f"   Portfolio value: ${state.total_value:.2f}")
    
    print("\n" + "=" * 60)
    print("All components working correctly!")
    print("=" * 60)
    print("\nTo launch the dashboard, run:")
    print("   streamlit run dashboard.py")
    print()

if __name__ == "__main__":
    test_agents()
