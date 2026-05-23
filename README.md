> **维护状态说明**：本仓库当前是 AI 辅助生成的初始脚手架，未在生产环境持续打磨。代码可作为参考与起点，使用前请自行核对接口、依赖与边界条件。如果你打算接手维护、把它合并到其他项目，或者发现 bug，欢迎开 issue 或 PR。
# Multi-Agent Trading Simulator 📊

An AI-powered trading decision system using multiple specialized agents with weighted voting mechanism.

## 🌟 Features

### Multi-Agent Architecture
- **Fundamental Agent** 📊 - Analyzes company financials, valuation metrics, profitability, and growth
- **Technical Agent** 📈 - Analyzes price patterns, trends, technical indicators (RSI, MACD, Moving Averages)
- **Sentiment Agent** 😊 - Analyzes market sentiment, momentum, volume trends, investor psychology
- **Risk Agent** 🛡️ - Calculates risk metrics (volatility, beta, VaR, Sharpe ratio, max drawdown)

### Voting Decision Mechanism
- Confidence-weighted voting
- Customizable agent weights
- Consensus detection and disagreement flagging
- Transparent reasoning aggregation

### Real-Time Analysis
- Live market data via Yahoo Finance
- Interactive price charts with technical indicators
- Detailed agent analysis breakdown
- Visual decision process visualization

### Strategy Backtesting
- Historical performance simulation
- Transaction cost and slippage modeling
- Comprehensive performance metrics:
  - Total return & annualized return
  - Sharpe ratio & Sortino ratio
  - Maximum drawdown
  - Win rate & profit factor
- Trade log and analysis

### Portfolio Simulation
- Virtual capital management
- Position sizing optimization
- Multi-asset support
- Performance tracking

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone or download the project**
```bash
cd multi-agent-trading-simulator
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the dashboard**
```bash
streamlit run dashboard.py
```

4. **Open your browser**
Navigate to `http://localhost:8501`

## 📖 Usage

### Running Analysis

1. Enter a stock ticker (e.g., AAPL, GOOGL, TSLA)
2. Select analysis period (1mo, 3mo, 6mo, 1y, 2y)
3. Adjust agent weights in the sidebar
4. Click "Run Analysis" to see:
   - Price chart with moving averages
   - Final trading decision
   - Individual agent votes and reasoning
   - Voting breakdown

### Running Backtest

1. Configure initial capital and position size
2. Click "Run Backtest"
3. Review performance metrics:
   - Total return
   - Sharpe ratio
   - Maximum drawdown
   - Trade log

### Customizing Agent Weights

Adjust the importance of each agent in the sidebar:
- **Fundamental**: Weight for fundamental analysis
- **Technical**: Weight for technical analysis
- **Sentiment**: Weight for market sentiment
- **Risk**: Weight for risk assessment

Weights are automatically normalized to sum to 1.0.

## 📁 Project Structure

```
multi-agent-trading-simulator/
├── dashboard.py              # Main Streamlit application
├── voting_system.py          # Weighted voting mechanism
├── portfolio_simulator.py    # Backtesting engine
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── tests/                    # Unit tests
│   ├── test_agents.py
│   ├── test_voting.py
│   └── test_portfolio.py
└── agents/                   # Agent modules
    ├── __init__.py
    ├── fundamental_agent.py  # Fundamental analysis
    ├── technical_agent.py    # Technical analysis
    ├── sentiment_agent.py    # Sentiment analysis
    └── risk_agent.py         # Risk analysis
```

## 🧪 Running Tests

```bash
# Install test dependencies
pip install pytest pytest-cov

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=. --cov-report=html
```

## 📊 Example Output

### Analysis Tab
- Interactive candlestick chart
- Agent scores visualization
- Final recommendation with confidence
- Detailed reasoning from each agent

### Backtest Tab
- Portfolio performance over time
- Key metrics (Sharpe, drawdown, win rate)
- Complete trade log
- Strategy comparison

## 🔧 Configuration

### Agent Parameters

Each agent can be customized:

```python
# Example: Custom agent initialization
fundamental_agent = FundamentalAgent(confidence_weight=0.3)
technical_agent = TechnicalAgent(confidence_weight=0.25)
sentiment_agent = SentimentAgent(confidence_weight=0.25)
risk_agent = RiskAgent(confidence_weight=0.2)
```

### Voting System

```python
# Custom weights
weights = {
    'Fundamental Agent': 0.3,
    'Technical Agent': 0.3,
    'Sentiment Agent': 0.2,
    'Risk Agent': 0.2
}

voting_system = VotingSystem(default_weights=weights)
result = voting_system.vote(agent_results)
```

### Portfolio Simulator

```python
# Custom simulation parameters
simulator = PortfolioSimulator(
    initial_capital=100000,
    transaction_cost=0.001,  # 0.1%
    slippage=0.0005  # 0.05%
)
```

## 📈 Performance Metrics Explained

| Metric | Description | Good Value |
|--------|-------------|------------|
| **Total Return** | Overall profit/loss percentage | > 0% |
| **Annualized Return** | Yearly return rate | > 10% |
| **Sharpe Ratio** | Risk-adjusted return | > 1.0 |
| **Max Drawdown** | Largest peak-to-trough decline | < -20% |
| **Win Rate** | Percentage of profitable trades | > 50% |
| **Profit Factor** | Gross profits / Gross losses | > 1.5 |
| **Volatility** | Annualized standard deviation | < 30% |

## ⚠️ Disclaimer

**This software is for educational and research purposes only.**

- Not financial advice
- Past performance does not guarantee future results
- Always do your own research
- Consult with a qualified financial advisor before making investment decisions
- Use at your own risk

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly
- **Market Data**: Yahoo Finance (yfinance)
- **Testing**: pytest, pytest-cov

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Yahoo Finance for market data
- Streamlit for the amazing framework
- The open-source community

## 📞 Support

For issues and questions:
- Open an issue on GitHub
- Check the documentation
- Review example code in tests/

---

**Built with ❤️ by the Multi-Agent Trading Simulator Team**

*Version 1.0.0*
