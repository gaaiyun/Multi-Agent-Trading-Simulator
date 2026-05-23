"""ManagerAgent 测试：LLM 适配器 + fallback 行为 + 决策 schema。

不打真实 LLM 网络。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.manager_agent import LLMClient, ManagerAgent, ManagerDecision


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------


def test_llm_client_default_backend_is_deepseek():
    c = LLMClient()
    assert c.backend == "deepseek"
    assert c.model == "deepseek-chat"
    assert c.base_url == "https://api.deepseek.com/v1"


def test_llm_client_openai_defaults():
    c = LLMClient(backend="openai")
    assert c.model == "gpt-4o-mini"
    assert c.base_url is None


def test_llm_client_anthropic_defaults():
    c = LLMClient(backend="anthropic")
    assert c.model.startswith("claude")


def test_llm_client_is_available_reads_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    c = LLMClient(backend="deepseek")
    assert c.is_available() is False

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    c = LLMClient(backend="deepseek")
    assert c.is_available() is True


def test_llm_client_explicit_api_key_overrides_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    c = LLMClient(backend="openai", api_key="sk-explicit")
    assert c.is_available() is True


def test_llm_client_chat_raises_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    c = LLMClient(backend="openai")
    with pytest.raises(RuntimeError, match="缺 API key"):
        c.chat("sys", "user")


# ---------------------------------------------------------------------------
# ManagerAgent fallback path
# ---------------------------------------------------------------------------


def _sample_agent_reports():
    return [
        {
            "agent": "Fundamental Agent", "score": 3.0, "confidence": 0.7,
            "recommendation": "BUY", "metrics": {"pe": 15.2, "roe": 0.18},
            "reasoning": "估值合理，盈利能力良好",
        },
        {
            "agent": "Technical Agent", "score": -1.0, "confidence": 0.6,
            "recommendation": "SELL", "metrics": {"rsi": 72, "macd": -0.3},
            "reasoning": "RSI 超买，MACD 转弱",
        },
        {
            "agent": "Sentiment Agent", "score": 1.5, "confidence": 0.5,
            "recommendation": "BUY", "metrics": {"volume_ratio": 1.3},
            "reasoning": "成交量放大",
        },
        {
            "agent": "Risk Agent", "score": -0.5, "confidence": 0.8,
            "recommendation": "HOLD", "metrics": {"volatility": 0.32, "var_5pct": -0.04},
            "reasoning": "波动率偏高",
        },
    ]


def test_manager_fallback_when_llm_not_available(monkeypatch):
    """LLM 不可用时应优雅回退到规则版投票，并标记 used_fallback=True。"""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    manager = ManagerAgent(backend="deepseek")
    decision = manager.decide(_sample_agent_reports(), "AAPL")

    assert isinstance(decision, ManagerDecision)
    assert decision.used_fallback is True
    assert decision.recommendation in ("STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL")
    assert 0.0 <= decision.confidence <= 1.0
    assert "规则版回退" in decision.reasoning


def test_manager_fallback_uses_voting_system():
    """fallback 路径应当真的调用 VotingSystem，输出和 VotingSystem 一致。"""
    from voting_system import VotingSystem

    reports = _sample_agent_reports()

    # 用空 client 强制 fallback
    fake_client = MagicMock(spec=LLMClient)
    fake_client.is_available.return_value = False
    manager = ManagerAgent(llm_client=fake_client)
    decision = manager.decide(reports, "AAPL")

    expected = VotingSystem().vote(reports)
    assert decision.recommendation == expected.final_recommendation


def test_manager_decision_to_dict_shape():
    fake_client = MagicMock(spec=LLMClient)
    fake_client.is_available.return_value = False
    manager = ManagerAgent(llm_client=fake_client)
    decision = manager.decide(_sample_agent_reports(), "AAPL")

    d = decision.to_dict()
    expected_keys = {
        "recommendation", "confidence", "reasoning",
        "risk_notes", "execution_notes", "agent_alignment", "used_fallback",
    }
    assert expected_keys <= set(d.keys())


# ---------------------------------------------------------------------------
# ManagerAgent LLM-success path（mock LLM 输出）
# ---------------------------------------------------------------------------


def test_manager_parses_llm_json_response():
    """LLM 返回合法 JSON 时应当被正确解析。"""
    fake_client = MagicMock(spec=LLMClient)
    fake_client.is_available.return_value = True
    fake_client.chat.return_value = json.dumps({
        "recommendation": "BUY",
        "confidence": 0.78,
        "reasoning": "基本面 + 情绪 偏多，技术面短期超买但不改中期趋势",
        "risk_notes": "RSI=72 短期可能回调；建议分批建仓",
        "execution_notes": "建议仓位 5-8%，止损 -8%",
        "agent_alignment": "medium",
    })

    manager = ManagerAgent(llm_client=fake_client)
    decision = manager.decide(_sample_agent_reports(), "AAPL")

    assert decision.used_fallback is False
    assert decision.recommendation == "BUY"
    assert decision.confidence == pytest.approx(0.78)
    assert "分批建仓" in decision.risk_notes
    assert decision.agent_alignment == "medium"
    assert decision.raw_llm_response is not None


def test_manager_falls_back_on_invalid_llm_json():
    """LLM 返回非 JSON 时应回退到规则版，而不是 crash。"""
    fake_client = MagicMock(spec=LLMClient)
    fake_client.is_available.return_value = True
    fake_client.chat.return_value = "Sorry I cannot output JSON"

    manager = ManagerAgent(llm_client=fake_client)
    decision = manager.decide(_sample_agent_reports(), "AAPL")

    assert decision.used_fallback is True
    assert "LLM 调用失败" in decision.reasoning


def test_manager_falls_back_on_llm_exception():
    """LLM client raise 异常时应回退。"""
    fake_client = MagicMock(spec=LLMClient)
    fake_client.is_available.return_value = True
    fake_client.chat.side_effect = RuntimeError("network down")

    manager = ManagerAgent(llm_client=fake_client)
    decision = manager.decide(_sample_agent_reports(), "AAPL")

    assert decision.used_fallback is True
    assert "network down" in decision.reasoning


# ---------------------------------------------------------------------------
# Prompt 构造
# ---------------------------------------------------------------------------


def test_user_prompt_contains_all_agent_names():
    prompt = ManagerAgent._build_user_prompt(_sample_agent_reports(), "AAPL")
    for agent_name in ["Fundamental Agent", "Technical Agent", "Sentiment Agent", "Risk Agent"]:
        assert agent_name in prompt
    assert "AAPL" in prompt
