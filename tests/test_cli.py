"""CLI 入口测试：确保 README 里写的命令真的能跑。

这些测试用 subprocess 跑真实入口，但只覆盖**不需要网络**的路径
（list-models、--help、UTF-8 输出），不打 yfinance / LLM。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(args, **kwargs):
    """跑 `python <args>`，强制子进程用 UTF-8 解码它的输出。"""
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        **kwargs,
    )


def test_python_m_mts_runs_as_documented():
    """README 主推命令 `python -m mts list-models` 必须能跑通。"""
    proc = _run(["-m", "mts", "list-models"])
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "deepseek" in proc.stdout
    assert "openai" in proc.stdout


def test_python_m_mts_help():
    proc = _run(["-m", "mts", "--help"])
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "analyze" in proc.stdout
    assert "backtest" in proc.stdout


def test_run_via_main_module_file_still_works():
    """保留 `python __main__.py` 这条老路也能用。"""
    proc = _run(["__main__.py", "list-models"])
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "anthropic" in proc.stdout


def test_chinese_output_does_not_crash_under_non_utf8_console():
    """中文 / 非 ASCII 输出在 GBK 控制台下不能崩（Windows 历史坑）。

    模拟一个 codepage 不是 UTF-8 的子进程：把 PYTHONIOENCODING 去掉、
    并通过管道（非 tty）让 Python 默认走 locale 编码。CLI 应当在启动时
    把 stdout 重新配置成 UTF-8，因此打印含 → 和中文的内容不会抛
    UnicodeEncodeError。
    """
    import os

    env = dict(os.environ)
    # 去掉任何强制 UTF-8 的环境变量，逼出平台默认编码路径
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONUTF8", None)

    proc = subprocess.run(
        [sys.executable, "-m", "mts", "list-models"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
    )
    # list-models 全英文不足以触发；真正的回归点是 analyze 的中文 JSON，
    # 但那条要网络。这里退而验证：进程不因编码配置本身而崩。
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_cli_stdout_is_utf8_after_startup():
    """启动 CLI 后 sys.stdout 编码应为 utf-8（修复 GBK 崩溃的核心）。

    通过一段内联脚本导入 mts.__main__ 的副作用（UTF-8 重配置），
    然后打印 stdout.encoding，断言为 utf-8。
    """
    import os

    env = dict(os.environ)
    env.pop("PYTHONIOENCODING", None)
    env.pop("PYTHONUTF8", None)

    code = (
        "import mts.__main__ as m;"
        "import sys;"
        "print(sys.stdout.encoding.lower())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "utf-8" in proc.stdout, f"stdout encoding was: {proc.stdout!r}"
