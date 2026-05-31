"""测试共享夹具：构造确定性的 OHLCV + .info，并提供 yfinance 打桩。

为什么需要：4 个规则 agent 默认直接打 yfinance 网络（yf.Ticker / yf.download）。
真打网络的测试在 CI 上会因限流 / 无外联而 flaky，且每次结果随行情漂移、无法断言
具体数值。这里造一份**形状与真实 yfinance 完全一致**的假数据（DataFrame 列、
.info 字段都齐），让 agent 跑真实算法，断言落在确定区间 / 具体值上。

真打网络的端到端测试仍保留，但打 @pytest.mark.network 标记，CI 默认跳过、
本地可显式开。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(
    days: int = 260,
    start_price: float = 100.0,
    daily_drift: float = 0.0008,
    daily_vol: float = 0.015,
    seed: int = 42,
) -> pd.DataFrame:
    """造一段确定性的日 K 线，列与 yfinance history() 一致。

    用固定种子的几何随机游走，保证可复现。列：Open/High/Low/Close/Volume，
    DatetimeIndex（工作日）。
    """
    rng = np.random.default_rng(seed)
    rets = rng.normal(daily_drift, daily_vol, days)
    close = start_price * np.cumprod(1 + rets)

    # 用收盘价反推一个自洽的 Open/High/Low
    open_ = np.empty(days)
    open_[0] = start_price
    open_[1:] = close[:-1]
    intraday = np.abs(rng.normal(0, daily_vol / 2, days)) * close
    high = np.maximum(open_, close) + intraday
    low = np.minimum(open_, close) - intraday
    volume = rng.integers(5_000_000, 80_000_000, days)

    idx = pd.bdate_range(end="2024-12-31", periods=days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


# 一份贴近真实美股大盘股的 .info（字段取自真实 yfinance AAPL 响应的子集）
SAMPLE_INFO = {
    "trailingPE": 28.5,
    "forwardPE": 25.1,
    "priceToBook": 35.0,
    "priceToSalesTrailing12Months": 7.8,
    "pegRatio": 2.4,
    "profitMargins": 0.25,
    "operatingMargins": 0.30,
    "returnOnEquity": 1.2,
    "returnOnAssets": 0.22,
    "revenueGrowth": 0.12,
    "earningsGrowth": 0.15,
    "debtToEquity": 150.0,
    "currentRatio": 1.05,
    "quickRatio": 0.9,
    "dividendYield": 0.005,
    "payoutRatio": 0.15,
    "beta": 1.25,
    "fiftyTwoWeekLow": 90.0,
    "fiftyTwoWeekHigh": 200.0,
    "currentPrice": 150.0,
    "recommendationKey": "buy",
}


class FakeTicker:
    """模拟 yf.Ticker：.info 返回字典，.history() 返回固定 DataFrame。"""

    def __init__(self, symbol, *, info=None, frame=None):
        self.ticker = symbol
        self._info = info if info is not None else dict(SAMPLE_INFO)
        self._frame = frame if frame is not None else make_ohlcv()

    @property
    def info(self):
        return self._info

    def history(self, period: str = "1y", **kwargs):
        # 简单按 period 截断，模拟不同回看窗口
        n = {"1d": 1, "5d": 5, "1mo": 22, "3mo": 66, "6mo": 130, "1y": 260}.get(period)
        if n is None:
            return self._frame
        return self._frame.tail(n)


@pytest.fixture
def sample_ohlcv():
    return make_ohlcv()


@pytest.fixture
def patch_yfinance(monkeypatch):
    """把 4 个 agent 模块里的 yf.Ticker 换成 FakeTicker（含 SPY）。

    返回一个可定制 info / frame 的工厂，方便单测覆盖特定场景。
    """
    from agents import fundamental_agent, technical_agent, sentiment_agent, risk_agent

    state = {"info": dict(SAMPLE_INFO), "frame": make_ohlcv()}

    def fake_ticker(symbol):
        # SPY 用作 beta 基准，给它自己的一段序列
        if symbol == "SPY":
            return FakeTicker(symbol, info={"beta": 1.0}, frame=make_ohlcv(seed=7))
        return FakeTicker(symbol, info=state["info"], frame=state["frame"])

    for mod in (fundamental_agent, technical_agent, sentiment_agent, risk_agent):
        monkeypatch.setattr(mod.yf, "Ticker", fake_ticker)

    return state
