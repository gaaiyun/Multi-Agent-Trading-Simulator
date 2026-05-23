"""
Manager Agent —— 用 LLM 综合 4 个规则 agent 的分析，给出最终决策。

设计参考 TradingAgents 论文（arXiv 2412.20138）的 "manager-debater" 范式：
- 4 个规则 agent（Fundamental / Technical / Sentiment / Risk）各自给出独立报告
- Manager 接收所有报告，模拟一个研究主管的视角综合
- 在 LLM 不可用时（缺 API key、网络不通），优雅回退到 VotingSystem 的加权投票

LLM 适配器
-----------
Manager 通过 ``LLMClient`` 抽象支持三种 backend：

- ``openai``: 用 openai SDK（gpt-4o / gpt-4o-mini / o1-mini）
- ``anthropic``: 用 anthropic SDK（claude-sonnet / claude-haiku）
- ``deepseek``: 用 openai SDK + DeepSeek base_url（性价比高，中文友好）

任何一个 backend 不可用时（缺 key / 缺 SDK / 调用失败），自动回退到规则版。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional


SYSTEM_PROMPT = """你是一名严谨的投资研究主管。你的助理团队由 4 个 agent 组成：

- Fundamental Agent: 看基本面（PE / PB / ROE / 利润率 / 现金流）
- Technical Agent: 看技术面（趋势 / 动量 / RSI / MACD / 支撑阻力）
- Sentiment Agent: 看情绪（成交量异常 / 价格波动 / 隐含情绪信号）
- Risk Agent: 看风险（波动率 / Beta / VaR / 最大回撤 / 夏普）

你的任务：综合这 4 份报告，输出**一个**最终的投资判断。

判断要求：
1. 严格基于 4 份报告里的事实，不要凭空发挥
2. 当 4 个 agent 出现明显分歧时，必须明确指出谁更可信，并说明理由
3. 必须给出明确的执行建议：STRONG_BUY / BUY / HOLD / SELL / STRONG_SELL
4. 必须给出风险注记 risk_notes（即使是 BUY 决策也要说有哪些下行风险）
5. 必须给出执行细节 execution_notes（如建议仓位、止损位、持有期限）

输出格式：严格 JSON，键固定为：
{
  "recommendation": "BUY",         // 五选一
  "confidence": 0.75,              // 0~1，最终判断的信心
  "reasoning": "150 字以内综合理由",
  "risk_notes": "50-100 字风险点",
  "execution_notes": "50-100 字执行建议",
  "agent_alignment": "high|medium|low"   // 4 个 agent 之间的一致性
}

只输出 JSON，不要任何前后缀文字。
"""


@dataclass
class ManagerDecision:
    """LLM Manager 的最终决策。"""

    recommendation: str
    confidence: float
    reasoning: str
    risk_notes: str
    execution_notes: str
    agent_alignment: str
    raw_llm_response: Optional[str] = None
    used_fallback: bool = False

    def to_dict(self) -> dict:
        return {
            "recommendation": self.recommendation,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "risk_notes": self.risk_notes,
            "execution_notes": self.execution_notes,
            "agent_alignment": self.agent_alignment,
            "used_fallback": self.used_fallback,
        }


LLMBackend = Literal["openai", "anthropic", "deepseek"]


class LLMClient:
    """三种 backend 的统一调用接口。"""

    def __init__(
        self,
        backend: LLMBackend = "deepseek",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.backend = backend
        self.timeout = timeout
        self.api_key = api_key or self._default_api_key(backend)
        self.base_url = base_url or self._default_base_url(backend)
        self.model = model or self._default_model(backend)

    @staticmethod
    def _default_api_key(backend: LLMBackend) -> Optional[str]:
        return {
            "openai": os.getenv("OPENAI_API_KEY"),
            "anthropic": os.getenv("ANTHROPIC_API_KEY"),
            "deepseek": os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY"),
        }.get(backend)

    @staticmethod
    def _default_base_url(backend: LLMBackend) -> Optional[str]:
        return {
            "openai": None,
            "anthropic": None,
            "deepseek": "https://api.deepseek.com/v1",
        }.get(backend)

    @staticmethod
    def _default_model(backend: LLMBackend) -> str:
        return {
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-haiku-20241022",
            "deepseek": "deepseek-chat",
        }.get(backend, "gpt-4o-mini")

    def is_available(self) -> bool:
        return bool(self.api_key)

    def chat(self, system: str, user: str) -> str:
        """返回 LLM 文本输出；失败时 raise。"""
        if not self.is_available():
            raise RuntimeError(
                f"{self.backend} backend 缺 API key。"
                f"设置环境变量 {self.backend.upper()}_API_KEY 后重试"
            )

        if self.backend == "anthropic":
            return self._call_anthropic(system, user)
        # openai / deepseek 走同一个 SDK，只是 base_url 不同
        return self._call_openai_compatible(system, user)

    def _call_openai_compatible(self, system: str, user: str) -> str:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "缺 openai SDK：pip install openai"
            ) from e

        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""

    def _call_anthropic(self, system: str, user: str) -> str:
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise RuntimeError(
                "缺 anthropic SDK：pip install anthropic"
            ) from e

        client = Anthropic(api_key=self.api_key, timeout=self.timeout)
        resp = client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=0.3,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text if resp.content else ""


class ManagerAgent:
    """第 5 个 agent：综合判断者。"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        backend: LLMBackend = "deepseek",
    ):
        """
        Parameters
        ----------
        llm_client : 自定义 LLM client（便于测试 monkeypatch）；不传时按 backend 自动构建。
        backend : 默认 backend，仅当 llm_client 不传时生效。
        """
        self.llm_client = llm_client or LLMClient(backend=backend)
        self.name = "Manager Agent"

    def decide(self, agent_reports: List[Dict[str, Any]], ticker: str) -> ManagerDecision:
        """对一只股票综合 4 个 agent 报告。LLM 失败时优雅回退到规则版。"""
        user_prompt = self._build_user_prompt(agent_reports, ticker)

        if not self.llm_client.is_available():
            return self._fallback_decision(agent_reports, ticker,
                                            reason="LLM API key 未配置，走规则版回退")

        try:
            raw = self.llm_client.chat(SYSTEM_PROMPT, user_prompt)
            parsed = json.loads(raw)
            return ManagerDecision(
                recommendation=parsed.get("recommendation", "HOLD"),
                confidence=float(parsed.get("confidence", 0.5)),
                reasoning=parsed.get("reasoning", ""),
                risk_notes=parsed.get("risk_notes", ""),
                execution_notes=parsed.get("execution_notes", ""),
                agent_alignment=parsed.get("agent_alignment", "medium"),
                raw_llm_response=raw,
                used_fallback=False,
            )
        except Exception as e:
            return self._fallback_decision(
                agent_reports, ticker,
                reason=f"LLM 调用失败：{type(e).__name__}: {e}",
            )

    @staticmethod
    def _build_user_prompt(agent_reports: List[Dict[str, Any]], ticker: str) -> str:
        lines = [f"分析标的：{ticker}", "", "=== 4 个 agent 的独立报告 ===", ""]
        for r in agent_reports:
            agent = r.get("agent", "Unknown")
            lines.append(f"## {agent}")
            lines.append(f"- 评分: {r.get('score', 'N/A')}")
            lines.append(f"- 信心: {r.get('confidence', 'N/A')}")
            lines.append(f"- 建议: {r.get('recommendation', 'HOLD')}")
            lines.append(f"- 关键指标: {json.dumps(r.get('metrics', {}), ensure_ascii=False, default=str)[:600]}")
            lines.append(f"- 推理: {r.get('reasoning', '')[:400]}")
            lines.append("")
        lines.append("请按 system 要求输出最终 JSON 决策。")
        return "\n".join(lines)

    def _fallback_decision(self, agent_reports, ticker, reason: str) -> ManagerDecision:
        """无 LLM 时回退到规则版：加权投票 + 模板化解读。"""
        from voting_system import VotingSystem
        vs = VotingSystem()
        result = vs.vote(agent_reports)

        # 简短推理：把每个 agent 的建议拼起来
        agent_summaries = []
        for v in result.agent_votes:
            agent_summaries.append(f"{v.agent_name} → {v.recommendation}")

        alignment = "high" if result.consensus_strength > 0.75 else \
                    "low" if result.consensus_strength < 0.4 else "medium"

        return ManagerDecision(
            recommendation=result.final_recommendation,
            confidence=result.consensus_strength,
            reasoning=f"[规则版回退] {reason}。" +
                      f"加权投票结果：{result.final_recommendation}（score={result.final_score:.2f}，"
                      f"共识={result.consensus_strength:.0%}）。" +
                      "Agent 个体建议：" + "；".join(agent_summaries),
            risk_notes=("未通过 LLM 综合判断，下行风险评估完全依赖 Risk Agent 的规则打分。" +
                        "实盘前请人工 review。"),
            execution_notes="建议仓位不超过 10%；止损位 -10% 或基于 ATR 设置。",
            agent_alignment=alignment,
            raw_llm_response=None,
            used_fallback=True,
        )
