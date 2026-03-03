"""Quick verification script for Multi-Agent Trading Simulator"""
from agents import FundamentalAgent, TechnicalAgent, SentimentAgent, RiskAgent
from voting_system import VotingSystem
import yfinance as yf

print("🚀 开始验证多智能体交易系统...\n")

# 下载真实股票数据
ticker = "AAPL"
print(f"📊 获取 {ticker} 实时数据...")
data = yf.download(ticker, period="1mo", progress=False)
print(f"✅ 获取到 {len(data)} 天的数据\n")

# 初始化 Agent
print("🤖 初始化 4 个 Agent...")
agents = {
    'fundamental': FundamentalAgent(confidence_weight=0.25),
    'technical': TechnicalAgent(confidence_weight=0.25),
    'sentiment': SentimentAgent(confidence_weight=0.25),
    'risk': RiskAgent(confidence_weight=0.25)
}
print("✅ Agent 初始化完成\n")

# 各 Agent 独立分析
print("📈 各 Agent 独立分析...")
results_list = []
for name, agent in agents.items():
    # 使用 analyze 方法（直接获取数据）
    result = agent.analyze(ticker)
    results_list.append(result)
    print(f"  • {result['agent']}: {result['recommendation']} (置信度：{result['confidence']:.2f})")

# 投票决策
print("\n🗳️ 投票决策...")
voting = VotingSystem()
vote_result = voting.vote(results_list)
print(f"  最终信号：{vote_result.final_recommendation}")
print(f"  综合得分：{vote_result.final_score:.2f}")
print(f"  共识强度：{vote_result.consensus_strength:.2f}")

print("\n✅ 验证完成！系统运行正常！")
