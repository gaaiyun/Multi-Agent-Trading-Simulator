"""Multi-Agent Trading Simulator - Agent modules.

四个规则 agent 各自给出独立分析；ManagerAgent 在它们之上用 LLM 综合判断
（LLM 不可用时回退到 voting_system 的加权投票）。
"""

from .fundamental_agent import FundamentalAgent
from .technical_agent import TechnicalAgent
from .sentiment_agent import SentimentAgent
from .risk_agent import RiskAgent
from .manager_agent import ManagerAgent, ManagerDecision, LLMClient

__all__ = [
    "FundamentalAgent",
    "TechnicalAgent",
    "SentimentAgent",
    "RiskAgent",
    "ManagerAgent",
    "ManagerDecision",
    "LLMClient",
]
