"""mts —— Multi-Agent Trading Simulator 的命令行入口包。

仓库本体的核心模块（agents / voting_system / portfolio_simulator）是平铺在
仓库根目录的；这个轻量包只是为了让 README 主推的 `python -m mts ...` 真的能跑，
同时统一在入口处把 stdout/stderr 切到 UTF-8（Windows 控制台默认 GBK，
打印中文 / JSON 会乱码甚至崩溃）。

库调用请直接 `from agents import ...`，不必经过本包。
"""

__all__ = ["main"]


def main(argv=None):
    """委托到仓库根目录的 CLI 实现。"""
    from .__main__ import main as _main

    return _main(argv)
