# Multi-Agent Trading Simulator

一个把"多 agent 分头分析 + 综合判断"思路落到可跑代码的交易决策模拟器。给单只股票同时跑 4 个独立 agent（基本面 / 技术 / 情绪 / 风险），再用一个 LLM Manager Agent 综合给出最终建议；当 LLM 不可用时优雅回退到加权投票。

## 一、它解决什么问题

写量化研究脚本时常见的两类痛点：

1. 多维度分析散落在不同 notebook 里，最后做决策要在头脑里融合，依赖直觉
2. 用单一 LLM agent 做决策容易"一锤定音"，无视基本面与技术面的天然冲突

本项目让 4 个规则 agent 用各自的方法学独立给出分数与建议，再交给 Manager Agent 在它们之上做综合判断。规则 agent 透明可审计，Manager 用 LLM 处理"四份报告互相矛盾时该信谁"这种判断题。

## 二、架构

```
                yfinance / Alpha Vantage 数据
                          │
        ┌────────┬────────┼────────┬────────┐
        ▼        ▼        ▼        ▼        
   Fundamental Technical Sentiment Risk   (4 个规则 agent，纯 Python 实现，可审计)
    Agent      Agent     Agent     Agent  
        │        │        │        │
        └────────┴───┬────┴────────┘
                     ▼
              4 份独立报告
                     │
        ┌────────────┼────────────┐
        ▼                         ▼
  VotingSystem              ManagerAgent
  (加权投票，规则版)         (LLM 综合判断)
        │                         │
        └────────┬────────────────┘
                 ▼
          最终决策 + 推理 + 风险注记
```

每个规则 agent 的方法学：

| Agent | 输入 | 评分逻辑 |
|---|---|---|
| Fundamental | yfinance `info` 拿到的 17 个财务指标 | PE / PB / ROE / 利润率 / 增长率分位数评分（-10 到 +10） |
| Technical | 历史日 K 线 | SMA20/50/200 趋势、RSI、MACD、布林带位置、近期高低点 |
| Sentiment | 价格 + 成交量序列 | 量价背离、动量、波动率突变隐含的情绪信号（不依赖外部新闻 API） |
| Risk | 日收益序列 | 年化波动率、Beta（vs S&P500）、95% VaR、最大回撤、Sharpe |

Manager Agent 通过 ``LLMClient`` 抽象支持三种 backend：

| Backend | 默认模型 | 环境变量 |
|---|---|---|
| openai | gpt-4o-mini | OPENAI_API_KEY |
| anthropic | claude-3-5-haiku-20241022 | ANTHROPIC_API_KEY |
| deepseek | deepseek-chat | DEEPSEEK_API_KEY |

任一 backend 缺 key 或调用失败时自动回退到 ``VotingSystem`` 的加权投票，整个 pipeline 不会因为没 LLM 而中断。

## 三、快速开始

### 安装

```bash
pip install -r requirements.txt
```

核心依赖只有 4 个：``pandas`` / ``numpy`` / ``scipy`` / ``yfinance``，外加跑看板用的
``streamlit`` / ``plotly``。

LLM Manager 是可选的。缺 SDK 或缺 key 时会自动回退到规则版投票；要用它的 LLM 综合判断，
再额外装：

```bash
pip install -r requirements-llm.txt
```

### CLI

```bash
# 单股票综合分析
python -m mts analyze AAPL

# 跳过 LLM Manager，只看规则版投票（不消耗 LLM 调用配额）
python -m mts analyze AAPL --no-llm

# 切换 LLM backend
python -m mts analyze AAPL --backend openai
python -m mts analyze AAPL --backend deepseek

# 看支持的模型
python -m mts list-models

# 区间回测：按月信号
python -m mts backtest AAPL --start 2023-01-01 --end 2024-12-31 --capital 100000
```

`analyze` 输出 JSON，含每个 agent 的报告、规则版投票、Manager 的最终决策与风险注记。

### 库调用

```python
from agents import (
    FundamentalAgent, TechnicalAgent, SentimentAgent, RiskAgent,
    ManagerAgent, LLMClient,
)
from voting_system import VotingSystem

ticker = "AAPL"
reports = [
    FundamentalAgent().analyze(ticker),
    TechnicalAgent().analyze(ticker),
    SentimentAgent().analyze(ticker),
    RiskAgent().analyze(ticker),
]

# 规则版投票
result = VotingSystem().vote(reports)
print(result.final_recommendation, result.consensus_strength)

# LLM 综合（需配 LLM key）
manager = ManagerAgent(llm_client=LLMClient(backend="deepseek"))
decision = manager.decide(reports, ticker)
print(decision.recommendation, decision.confidence, decision.risk_notes)
```

### Streamlit Dashboard

```bash
streamlit run dashboard.py
```

提供图形化界面：股票输入 → 各 agent 卡片 → 决策面板。

## 四、设计取舍

**为什么规则 agent + LLM Manager，而不是直接让一个 LLM 看 4 份报告？**

- 规则 agent 的产出是结构化的指标 + 评分，能被回测验证；纯 LLM agent 在长时间序列回测时输出不稳定
- 规则 agent 不消耗 token，Manager 只在最后一步用 LLM，cost 可控
- LLM 不可用时（家里断网、企业内网无外联）规则版仍能跑

**为什么 Manager 用 LLM 而不是用更复杂的规则？**

- 4 个 agent 互相矛盾时的取舍是高度依赖上下文的判断题（"基本面好但短期超买"在不同市况下结论不同），用规则容易 over-fitting
- LLM 在这里做的是"研究主管"角色——综合多份报告做定性判断，而不是发明新事实

**为什么投票分配是等权 0.25？**

- 默认等权，但 ``VotingSystem`` 接受 ``custom_weights`` 参数；可按个股 / 板块定制
- ``confidence_weight`` 会让某 agent 信心低时自动减权

## 五、目录结构

```
.
├── agents/
│   ├── fundamental_agent.py    yfinance + 财务比率打分
│   ├── technical_agent.py      技术指标
│   ├── sentiment_agent.py      量价情绪
│   ├── risk_agent.py           波动率 / VaR / Sharpe
│   └── manager_agent.py        LLM 综合判断（可降级到 voting）
├── voting_system.py            加权投票、共识度、分歧检测
├── portfolio_simulator.py      回测引擎、交易成本、滑点
├── __main__.py                 CLI 实现（analyze / backtest / list-models）
├── mts/                        python -m mts 入口包（委托到 __main__，并强制 UTF-8 输出）
├── dashboard.py                Streamlit 可视化
├── tests/
│   ├── test_agents.py          4 个 agent 的真实联网端到端测试（标记 network）
│   ├── test_agents_hermetic.py 同样 4 个 agent 的确定性测试（不打网络）
│   ├── test_cli.py             CLI 入口 + UTF-8 输出
│   ├── test_voting.py
│   ├── test_portfolio.py
│   ├── test_manager_agent.py   LLM 适配 + fallback + JSON 解析
│   └── conftest.py             确定性 OHLCV / .info 假数据 + yfinance 打桩
├── requirements.txt            核心运行依赖
├── requirements-llm.txt        可选：LLM Manager 的 SDK
├── requirements-test.txt       CI / 测试最小集
└── requirements-dev.txt        本地开发（= 核心 + pytest）
```

## 六、测试

```bash
# 默认（CI 也是这条）：只跑不打网络的确定性测试
pytest -m "not network"

# 想真打 yfinance 跑端到端：
pytest -m network
```

测试分两层：``test_agents_hermetic.py`` 用 ``conftest.py`` 注入确定性假数据，断言落在
具体数值上，稳定可复现；``test_agents.py`` 打真实 yfinance，标记为 ``network``、CI 默认跳过
（外网在 CI 上限流、不稳）。所有 LLM 测试都用 ``unittest.mock`` 注入假 client，不打真实网络，
CI 上不需要任何 API key。

GitHub Actions（``.github/workflows/ci.yml``）在 Python 3.10 / 3.11 / 3.12 上跑
``pytest -m "not network"`` 加 CLI 冒烟。

## 七、参考

- TradingAgents (arXiv 2412.20138) — 多 agent 交易框架的学术参考
- yfinance — 美股数据
- openai / anthropic SDK — Manager Agent 的 LLM 调用（可选）

## License

MIT
