"""4 个规则 agent 的确定性测试——不打网络，断言真实算法产出。

用 conftest 的 patch_yfinance 夹具把 yf.Ticker 换成确定性假数据，
所以这些测试在 CI 上稳定可复现，且断言落在具体数值 / 区间上，
验证的是 agent 的真实计算逻辑而非 mock 本身。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents import FundamentalAgent, TechnicalAgent, SentimentAgent, RiskAgent

VALID_RECS = {"STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"}


# ---------------------------------------------------------------------------
# 通用契约：4 个 agent 都应返回统一 schema、分数有界、信号合法
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "agent_cls", [FundamentalAgent, TechnicalAgent, SentimentAgent, RiskAgent]
)
def test_agent_report_schema_and_bounds(agent_cls, patch_yfinance):
    report = agent_cls().analyze("FAKE", period="1y")

    assert report["agent"] == agent_cls().name
    assert report["ticker"] == "FAKE"
    assert -10 <= report["score"] <= 10
    assert 0.0 <= report["confidence"] <= 1.0
    assert report["recommendation"] in VALID_RECS
    assert isinstance(report["metrics"], dict)
    assert isinstance(report["reasoning"], str) and report["reasoning"]


@pytest.mark.parametrize(
    "agent_cls", [FundamentalAgent, TechnicalAgent, SentimentAgent, RiskAgent]
)
def test_agent_is_deterministic(agent_cls, patch_yfinance):
    """同样的输入跑两次，分数必须一致（确定性，便于回归）。"""
    r1 = agent_cls().analyze("FAKE", period="1y")
    r2 = agent_cls().analyze("FAKE", period="1y")
    assert r1["score"] == r2["score"]
    assert r1["recommendation"] == r2["recommendation"]


# ---------------------------------------------------------------------------
# 具体算法断言（不是测 mock，是测真实公式）
# ---------------------------------------------------------------------------


def test_technical_rsi_high_on_uptrend(patch_yfinance):
    """严格单调上涨序列的 RSI 必须接近 100（验证 RSI 公式真的对）。"""
    up = pd.Series(np.linspace(100, 200, 60))
    rsi = TechnicalAgent()._calculate_rsi(up, period=14)
    assert rsi > 95


def test_technical_rsi_low_on_downtrend(patch_yfinance):
    down = pd.Series(np.linspace(200, 100, 60))
    rsi = TechnicalAgent()._calculate_rsi(down, period=14)
    assert rsi < 5


def test_risk_agent_computes_real_sharpe_and_var(patch_yfinance):
    report = RiskAgent().analyze("FAKE", period="1y")
    m = report["metrics"]
    # 这些键来自真实风险计算
    assert "sharpe_ratio" in m
    assert "var_95" in m
    assert "max_drawdown" in m
    assert "annualized_volatility" in m
    # 年化波动率应为正、回撤应 <= 0
    assert m["annualized_volatility"] > 0
    assert m["max_drawdown"] <= 0
    assert np.isfinite(m["sharpe_ratio"])


def test_fundamental_uses_info_fields(patch_yfinance):
    """基本面 agent 应真的读取 .info 的财务字段并填进 metrics。"""
    report = FundamentalAgent().analyze("FAKE", period="1y")
    m = report["metrics"]
    assert m["pe_ratio"] == pytest.approx(28.5)
    assert m["roe"] == pytest.approx(1.2)
    assert m["revenue_growth"] == pytest.approx(0.12)


def test_high_pe_penalizes_fundamental_score(patch_yfinance):
    """同一组数据，把 PE 从合理调到极高，分数应下降（验证打分方向）。"""
    base = FundamentalAgent().analyze("FAKE", period="1y")["score"]

    patch_yfinance["info"] = {**patch_yfinance["info"], "trailingPE": 80.0}
    worse = FundamentalAgent().analyze("FAKE", period="1y")["score"]

    assert worse < base


def test_insufficient_data_is_handled(patch_yfinance):
    """数据不足（<50 天）时技术 / 风险 agent 应安全返回 HOLD 而非崩溃。"""
    for cls in (TechnicalAgent, RiskAgent):
        report = cls().analyze("FAKE", period="1mo")  # 22 天 < 50
        assert report["recommendation"] == "HOLD"
        assert report["score"] == 0


def test_agents_produce_distinct_metrics(patch_yfinance):
    """不同 agent 看的是不同维度，metrics 键集合应当不同。"""
    fund = FundamentalAgent().analyze("FAKE", period="1y")
    tech = TechnicalAgent().analyze("FAKE", period="1y")
    assert set(fund["metrics"]) != set(tech["metrics"])
