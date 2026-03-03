"""
Multi-Agent Trading Simulator - Main Dashboard
Streamlit application for multi-agent trading decision simulation
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import yfinance as yf
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents import FundamentalAgent, TechnicalAgent, SentimentAgent, RiskAgent
from voting_system import VotingSystem
from portfolio_simulator import PortfolioSimulator


# Page configuration
st.set_page_config(
    page_title="Multi-Agent Trading Simulator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .agent-box {
        border: 2px solid #ddd;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
    .buy-signal {
        background-color: #d4edda;
        border-left: 5px solid #28a745;
    }
    .sell-signal {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
    }
    .hold-signal {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)


def initialize_agents():
    """Initialize all trading agents"""
    return {
        'fundamental': FundamentalAgent(confidence_weight=0.25),
        'technical': TechnicalAgent(confidence_weight=0.25),
        'sentiment': SentimentAgent(confidence_weight=0.25),
        'risk': RiskAgent(confidence_weight=0.25)
    }


def get_signal_class(recommendation: str) -> str:
    """Get CSS class based on recommendation"""
    if recommendation in ['BUY', 'STRONG_BUY']:
        return 'buy-signal'
    elif recommendation in ['SELL', 'STRONG_SELL']:
        return 'sell-signal'
    else:
        return 'hold-signal'


def plot_price_chart(ticker: str, period: str = "1y") -> go.Figure:
    """Plot interactive price chart"""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ))
        
        # Add moving averages
        df['SMA20'] = df['Close'].rolling(window=20).mean()
        df['SMA50'] = df['Close'].rolling(window=50).mean()
        
        fig.add_trace(go.Scatter(
            x=df.index, y=df['SMA20'],
            mode='lines', name='SMA 20',
            line=dict(color='blue', width=1)
        ))
        
        fig.add_trace(go.Scatter(
            x=df.index, y=df['SMA50'],
            mode='lines', name='SMA 50',
            line=dict(color='orange', width=1)
        ))
        
        fig.update_layout(
            title=f'{ticker} Price Chart',
            yaxis_title='Price ($)',
            xaxis_title='Date',
            height=400,
            template='plotly_white',
            showlegend=True
        )
        
        return fig
    except Exception as e:
        st.error(f"Error loading chart: {str(e)}")
        return go.Figure()


def plot_agent_scores(agent_results: list) -> go.Figure:
    """Plot agent scores as bar chart"""
    agents = [r['agent'] for r in agent_results]
    scores = [r['score'] for r in agent_results]
    confidences = [r['confidence'] for r in agent_results]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Score',
        x=agents,
        y=scores,
        marker_color=['green' if s > 0 else 'red' if s < 0 else 'gray' for s in scores],
        text=[f'{s:.1f}' for s in scores],
        textposition='auto'
    ))
    
    fig.update_layout(
        title='Agent Analysis Scores',
        yaxis_title='Score (-10 to +10)',
        xaxis_title='Agent',
        height=400,
        template='plotly_white',
        showlegend=False
    )
    
    return fig


def plot_portfolio_performance(portfolio_values: list, dates: list) -> go.Figure:
    """Plot portfolio performance over time"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=portfolio_values,
        mode='lines+markers',
        name='Portfolio Value',
        line=dict(color='blue', width=2)
    ))
    
    fig.update_layout(
        title='Portfolio Performance',
        yaxis_title='Value ($)',
        xaxis_title='Date',
        height=400,
        template='plotly_white',
        showlegend=False
    )
    
    return fig


def main():
    """Main application"""
    st.title("📊 Multi-Agent Trading Simulator")
    st.markdown("""
    **AI-powered trading decision system** using multiple specialized agents with weighted voting mechanism.
    """)
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Ticker input
    default_tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'NVDA', 'META', 'SPY']
    ticker = st.sidebar.text_input("Stock Ticker", value="AAPL").upper()
    
    # Analysis period
    period = st.sidebar.selectbox(
        "Analysis Period",
        options=['1mo', '3mo', '6mo', '1y', '2y'],
        index=3
    )
    
    # Initial capital
    initial_capital = st.sidebar.number_input(
        "Initial Capital ($)",
        min_value=1000,
        max_value=10000000,
        value=100000,
        step=1000
    )
    
    # Position size
    position_size = st.sidebar.slider(
        "Position Size (%)",
        min_value=5,
        max_value=50,
        value=10
    ) / 100.0
    
    # Agent weights
    st.sidebar.subheader("Agent Weights")
    fundamental_weight = st.sidebar.slider("Fundamental", 0.0, 1.0, 0.25, 0.05)
    technical_weight = st.sidebar.slider("Technical", 0.0, 1.0, 0.25, 0.05)
    sentiment_weight = st.sidebar.slider("Sentiment", 0.0, 1.0, 0.25, 0.05)
    risk_weight = st.sidebar.slider("Risk", 0.0, 1.0, 0.25, 0.05)
    
    # Normalize weights
    total_weight = fundamental_weight + technical_weight + sentiment_weight + risk_weight
    if total_weight > 0:
        weights = {
            'Fundamental Agent': fundamental_weight / total_weight,
            'Technical Agent': technical_weight / total_weight,
            'Sentiment Agent': sentiment_weight / total_weight,
            'Risk Agent': risk_weight / total_weight
        }
    else:
        weights = {
            'Fundamental Agent': 0.25,
            'Technical Agent': 0.25,
            'Sentiment Agent': 0.25,
            'Risk Agent': 0.25
        }
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Analysis", "📈 Backtest", "💼 Portfolio", "📚 About"])
    
    with tab1:
        st.header("Real-Time Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Price chart
            if st.button("🔄 Run Analysis", type="primary"):
                with st.spinner("Analyzing..."):
                    # Initialize agents
                    agents = initialize_agents()
                    voting_system = VotingSystem(default_weights=weights)
                    
                    # Run analysis
                    agent_results = []
                    
                    # Fundamental analysis
                    if 'fundamental' in agents:
                        result = agents['fundamental'].analyze(ticker, period)
                        agent_results.append(result)
                    
                    # Technical analysis
                    if 'technical' in agents:
                        result = agents['technical'].analyze(ticker, period)
                        agent_results.append(result)
                    
                    # Sentiment analysis
                    if 'sentiment' in agents:
                        result = agents['sentiment'].analyze(ticker, period)
                        agent_results.append(result)
                    
                    # Risk analysis
                    if 'risk' in agents:
                        result = agents['risk'].analyze(ticker, period)
                        agent_results.append(result)
                    
                    # Voting
                    voting_result = voting_system.vote(agent_results, custom_weights=weights)
                    
                    # Store in session state
                    st.session_state['agent_results'] = agent_results
                    st.session_state['voting_result'] = voting_result
                    st.session_state['ticker'] = ticker
            
            # Display chart
            if ticker:
                fig = plot_price_chart(ticker, period)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Final decision card
            if 'voting_result' in st.session_state:
                vr = st.session_state['voting_result']
                
                signal_class = get_signal_class(vr.final_recommendation)
                
                st.markdown(f"""
                <div class="metric-card {signal_class}">
                    <h3>Final Decision</h3>
                    <h1 style="font-size: 48px;">{vr.final_recommendation}</h1>
                    <p><strong>Score:</strong> {vr.final_score:.2f}</p>
                    <p><strong>Consensus:</strong> {vr.consensus_strength*100:.0f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Agent breakdown
                st.subheader("Agent Votes")
                for vote in vr.agent_votes:
                    vote_class = get_signal_class(vote.recommendation)
                    st.markdown(f"""
                    <div class="agent-box {vote_class}">
                        <strong>{vote.agent_name}</strong><br>
                        {vote.recommendation} (Score: {vote.score:.1f})<br>
                        <small>Confidence: {vote.confidence*100:.0f}%</small>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("Click 'Run Analysis' to see results")
        
        # Detailed agent analysis
        if 'agent_results' in st.session_state:
            st.subheader("📋 Detailed Agent Analysis")
            
            for result in st.session_state['agent_results']:
                with st.expander(f"{result['agent']} - {result['recommendation']}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Key Metrics:**")
                        metrics = result.get('metrics', {})
                        for key, value in list(metrics.items())[:5]:
                            if value is not None:
                                if isinstance(value, float):
                                    st.write(f"- {key}: {value:.2f}")
                                else:
                                    st.write(f"- {key}: {value}")
                    
                    with col2:
                        st.write("**Reasoning:**")
                        st.write(result.get('reasoning', 'No reasoning available'))
            
            # Voting breakdown
            if 'voting_result' in st.session_state:
                st.subheader("🗳️ Voting Breakdown")
                vr = st.session_state['voting_result']
                
                breakdown_df = voting_system.get_vote_breakdown(vr)
                st.dataframe(breakdown_df, use_container_width=True)
                
                # Check for disagreement
                has_disagreement, explanation = voting_system.detect_disagreement(vr)
                if has_disagreement:
                    st.warning(f"⚠️ {explanation}")
                else:
                    st.success("✅ Agents show reasonable agreement")
    
    with tab2:
        st.header("📈 Strategy Backtest")
        
        if st.button("🚀 Run Backtest", type="primary"):
            with st.spinner("Running backtest..."):
                try:
                    # Get historical data
                    stock = yf.Ticker(ticker)
                    df = stock.history(period="2y")
                    
                    if len(df) < 100:
                        st.error("Insufficient historical data")
                    else:
                        # Initialize simulator
                        simulator = PortfolioSimulator(
                            initial_capital=initial_capital,
                            transaction_cost=0.001,
                            slippage=0.0005
                        )
                        
                        # Generate signals using agents
                        agents = initialize_agents()
                        voting_system = VotingSystem(default_weights=weights)
                        
                        signals_data = []
                        
                        # Sample every 5 days for backtest
                        dates = df.index[::5]
                        
                        for date in dates:
                            # Get price data up to this date
                            hist_df = df[df.index <= date]
                            
                            if len(hist_df) < 50:
                                continue
                            
                            # Run agent analysis (simplified for backtest)
                            agent_results = []
                            
                            # Technical analysis
                            tech_result = agents['technical'].analyze(ticker, period)
                            agent_results.append(tech_result)
                            
                            # Sentiment analysis
                            sent_result = agents['sentiment'].analyze(ticker, period)
                            agent_results.append(sent_result)
                            
                            # Risk analysis
                            risk_result = agents['risk'].analyze(ticker, period)
                            agent_results.append(risk_result)
                            
                            # Vote
                            voting_result = voting_system.vote(agent_results, custom_weights=weights)
                            
                            signals_data.append({
                                'date': date,
                                'ticker': ticker,
                                'signal': voting_result.final_recommendation
                            })
                        
                        if signals_data:
                            signals_df = pd.DataFrame(signals_data)
                            price_data = {ticker: df}
                            
                            # Run backtest
                            backtest_result = simulator.run_backtest(
                                signals_df,
                                price_data,
                                position_size=position_size
                            )
                            
                            st.session_state['backtest_result'] = backtest_result
                            
                            # Display results
                            col1, col2, col3, col4 = st.columns(4)
                            
                            metrics = backtest_result['metrics']
                            
                            col1.metric(
                                "Total Return",
                                f"{metrics['total_return']*100:.1f}%",
                                delta=f"${backtest_result['final_value'] - initial_capital:,.0f}"
                            )
                            
                            col2.metric(
                                "Sharpe Ratio",
                                f"{metrics['sharpe_ratio']:.2f}"
                            )
                            
                            col3.metric(
                                "Max Drawdown",
                                f"{metrics['max_drawdown']*100:.1f}%"
                            )
                            
                            col4.metric(
                                "Total Trades",
                                metrics['total_trades']
                            )
                            
                            # Performance chart
                            if backtest_result['dates']:
                                fig = plot_portfolio_performance(
                                    backtest_result['portfolio_values'],
                                    backtest_result['dates']
                                )
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Trade log
                            st.subheader("Trade Log")
                            trade_log = simulator.get_trade_log()
                            if len(trade_log) > 0:
                                st.dataframe(trade_log, use_container_width=True)
                            else:
                                st.info("No trades executed")
                        
                except Exception as e:
                    st.error(f"Backtest error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # Display backtest results if available
        if 'backtest_result' in st.session_state:
            result = st.session_state['backtest_result']
            
            with st.expander("📊 Performance Metrics"):
                metrics = result['metrics']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Returns:**")
                    st.write(f"- Total Return: {metrics['total_return']*100:.2f}%")
                    st.write(f"- Annualized Return: {metrics['annualized_return']*100:.2f}%")
                    st.write(f"- Win Rate: {metrics['win_rate']*100:.1f}%")
                
                with col2:
                    st.write("**Risk Metrics:**")
                    st.write(f"- Volatility: {metrics['volatility']*100:.2f}%")
                    st.write(f"- Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
                    st.write(f"- Profit Factor: {metrics['profit_factor']:.2f}")
    
    with tab3:
        st.header("💼 Portfolio Management")
        
        st.info("Portfolio management features coming soon!")
        
        st.markdown("""
        ### Features:
        - Multi-asset portfolio tracking
        - Position sizing optimization
        - Risk monitoring and alerts
        - Rebalancing recommendations
        - Performance attribution
        """)
    
    with tab4:
        st.header("📚 About Multi-Agent Trading Simulator")
        
        st.markdown("""
        ### Overview
        
        This system uses multiple specialized AI agents to analyze stocks and make trading decisions through a weighted voting mechanism.
        
        ### Agents
        
        1. **Fundamental Agent** 📊
           - Analyzes company financials
           - Evaluates valuation metrics (P/E, P/B, etc.)
           - Assesses profitability and growth
           - Reviews financial health
        
        2. **Technical Agent** 📈
           - Analyzes price patterns and trends
           - Calculates technical indicators (RSI, MACD, Moving Averages)
           - Identifies support/resistance levels
           - Evaluates momentum
        
        3. **Sentiment Agent** 😊
           - Analyzes market sentiment
           - Evaluates momentum and volume trends
           - Assesses investor psychology
           - Reviews analyst recommendations
        
        4. **Risk Agent** 🛡️
           - Calculates risk metrics (volatility, beta, VaR)
           - Evaluates risk-adjusted returns
           - Assesses maximum drawdown
           - Reviews liquidity risk
        
        ### Voting Mechanism
        
        Each agent provides:
        - A recommendation (STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL)
        - A confidence score (0-1)
        - Detailed reasoning
        
        Final decision is calculated using:
        - Weighted voting based on agent importance
        - Confidence adjustment
        - Consensus detection
        
        ### Technology Stack
        
        - **Frontend**: Streamlit
        - **Data**: Yahoo Finance
        - **Analysis**: Pandas, NumPy
        - **Visualization**: Plotly
        
        ### Disclaimer
        
        ⚠️ **This is for educational and research purposes only.**
        
        This system does not constitute financial advice. Always do your own research and consult with a qualified financial advisor before making investment decisions.
        """)
        
        st.markdown("---")
        st.markdown("**Version:** 1.0.0 | **Built with:** Streamlit + Python")


if __name__ == "__main__":
    main()
