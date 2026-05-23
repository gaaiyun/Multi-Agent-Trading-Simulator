"""Multi-Agent Trading Simulator CLI.

子命令：
    analyze <ticker>           跑 4 个 agent 独立分析 + Manager 综合 → 输出 JSON
    backtest <ticker>          区间回测，依据 4 agent + Manager 信号下单
    list-models                列出支持的 LLM backend 与默认模型

使用示例：

    python -m mts analyze AAPL
    python -m mts analyze 600519.SS --no-llm   # 跳过 Manager LLM 调用
    python -m mts backtest AAPL --start 2023-01-01 --end 2024-12-31 --capital 100000
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# 让 python -m mts 可工作（也兼容 python __main__.py）
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents import (
    FundamentalAgent,
    TechnicalAgent,
    SentimentAgent,
    RiskAgent,
    ManagerAgent,
    LLMClient,
)
from voting_system import VotingSystem


def _run_agents(ticker: str, period: str = "1y") -> list[dict]:
    """跑 4 个规则 agent，返回各自报告。"""
    agents = [
        FundamentalAgent(),
        TechnicalAgent(),
        SentimentAgent(),
        RiskAgent(),
    ]
    return [a.analyze(ticker, period=period) for a in agents]


def cmd_analyze(args) -> int:
    """analyze 子命令：单股票综合分析。"""
    ticker = args.ticker.upper()
    period = args.period
    reports = _run_agents(ticker, period=period)

    payload: dict = {
        "ticker": ticker,
        "period": period,
        "timestamp": datetime.now().isoformat(),
        "agent_reports": reports,
    }

    # 规则版投票
    vs = VotingSystem()
    vote_result = vs.vote(reports)
    payload["rule_based_vote"] = {
        "recommendation": vote_result.final_recommendation,
        "score": vote_result.final_score,
        "consensus_strength": vote_result.consensus_strength,
        "reasoning": vote_result.reasoning_summary,
    }

    # LLM Manager 综合判断（除非 --no-llm）
    if not args.no_llm:
        client = LLMClient(backend=args.backend, model=args.model)
        manager = ManagerAgent(llm_client=client)
        decision = manager.decide(reports, ticker)
        payload["manager_decision"] = decision.to_dict()

    output = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        sys.stderr.write(f"[ok] {len(output)} chars 已写入 {args.output}\n")
    else:
        print(output)
    return 0


def cmd_backtest(args) -> int:
    """backtest 子命令：按 Manager 决策序列回测。"""
    from portfolio_simulator import PortfolioSimulator
    import yfinance as yf

    ticker = args.ticker.upper()
    sim = PortfolioSimulator(
        initial_capital=args.capital,
        transaction_cost=args.fee,
        slippage=args.slippage,
    )

    # 拉历史数据
    hist = yf.download(ticker, start=args.start, end=args.end, progress=False)
    if hist.empty:
        sys.stderr.write(f"[error] 拿不到 {ticker} 历史数据；检查 ticker 与日期\n")
        return 1

    # 在每个月末做一次决策（简化的 monthly rebalance）
    monthly_dates = hist.resample("M").last().index

    use_llm = not args.no_llm
    client = LLMClient(backend=args.backend) if use_llm else None
    manager = ManagerAgent(llm_client=client) if use_llm else None

    n_trades = 0
    for date in monthly_dates:
        reports = _run_agents(ticker, period=args.period)
        if use_llm:
            decision = manager.decide(reports, ticker)
            signal = decision.recommendation
        else:
            vs = VotingSystem()
            signal = vs.vote(reports).final_recommendation

        try:
            close = float(hist.loc[date, "Close"])
        except (KeyError, TypeError):
            continue

        trade = sim.execute_signal(
            ticker=ticker, signal=signal, date=date.to_pydatetime(),
            current_price=close, position_size=0.5,
            reason=f"signal={signal}",
        )
        if trade is not None:
            n_trades += 1

    final_value = sim.get_portfolio_value({ticker: float(hist["Close"].iloc[-1])})
    pnl = final_value - args.capital
    pnl_pct = pnl / args.capital * 100

    result = {
        "ticker": ticker,
        "start": args.start,
        "end": args.end,
        "initial_capital": args.capital,
        "final_value": round(final_value, 2),
        "pnl": round(pnl, 2),
        "pnl_pct": round(pnl_pct, 2),
        "n_trades": n_trades,
        "n_decision_points": len(monthly_dates),
        "use_llm": use_llm,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_list_models(args) -> int:
    """list-models 子命令：枚举支持的 LLM backend。"""
    models = [
        ("openai",    "gpt-4o-mini",                "OPENAI_API_KEY"),
        ("anthropic", "claude-3-5-haiku-20241022",  "ANTHROPIC_API_KEY"),
        ("deepseek",  "deepseek-chat",              "DEEPSEEK_API_KEY"),
    ]
    print(f"{'backend':<12} {'default model':<32} {'env var'}")
    print("-" * 70)
    for backend, model, env in models:
        configured = "yes" if (__import__("os").getenv(env)) else "no"
        print(f"{backend:<12} {model:<32} {env}  (configured: {configured})")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mts",
        description="Multi-Agent Trading Simulator CLI",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # analyze
    sp = sub.add_parser("analyze", help="单股票综合分析")
    sp.add_argument("ticker", help="股票代码（美股直接写 AAPL；A 股加 .SS / .SZ 后缀，如 600519.SS）")
    sp.add_argument("--period", default="1y", help="历史区间（yfinance period 字符串）")
    sp.add_argument("--no-llm", action="store_true", help="跳过 LLM Manager，只跑规则版投票")
    sp.add_argument("--backend", default="deepseek", choices=["openai", "anthropic", "deepseek"])
    sp.add_argument("--model", default=None, help="覆盖默认模型")
    sp.add_argument("-o", "--output", help="结果写到 JSON 文件；缺省 stdout")
    sp.set_defaults(func=cmd_analyze)

    # backtest
    sp = sub.add_parser("backtest", help="区间回测（按月度信号下单）")
    sp.add_argument("ticker")
    sp.add_argument("--start", required=True, help="YYYY-MM-DD")
    sp.add_argument("--end", required=True, help="YYYY-MM-DD")
    sp.add_argument("--capital", type=float, default=100_000.0)
    sp.add_argument("--fee", type=float, default=0.001, help="单边手续费比例")
    sp.add_argument("--slippage", type=float, default=0.0005)
    sp.add_argument("--period", default="6mo", help="每次决策时回看的 agent 历史区间")
    sp.add_argument("--no-llm", action="store_true")
    sp.add_argument("--backend", default="deepseek", choices=["openai", "anthropic", "deepseek"])
    sp.set_defaults(func=cmd_backtest)

    # list-models
    sp = sub.add_parser("list-models", help="列出支持的 LLM backend")
    sp.set_defaults(func=cmd_list_models)

    return p


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
