"""`python -m mts` 的真正入口。

职责：
1. 把仓库根目录放进 sys.path，让平铺的 agents / voting_system /
   portfolio_simulator 能被 import；
2. 在最早时机把 stdout / stderr 切到 UTF-8（Windows 控制台默认 GBK，
   打印中文或含 → 的 JSON 会乱码 / UnicodeEncodeError 崩溃）；
3. 复用仓库根目录 ``__main__.py`` 里的 CLI 实现，不重复造轮子。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _force_utf8_io() -> None:
    """把标准流重新配置为 UTF-8，errors=backslashreplace 兜底。

    Python 3.7+ 的 TextIOWrapper 支持 reconfigure；拿不到（被重定向成别的
    对象）就静默跳过，绝不让编码兜底本身把程序搞崩。
    """
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):
            # 已关闭 / 不支持，忽略
            pass


def _load_root_cli():
    """按文件路径加载仓库根目录的 __main__.py，避免与本模块同名冲突。"""
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    root_main = _REPO_ROOT / "__main__.py"
    spec = importlib.util.spec_from_file_location("_mts_root_cli", root_main)
    if spec is None or spec.loader is None:  # pragma: no cover - 不该发生
        raise ImportError(f"无法加载根 CLI：{root_main}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# import 时即生效，保证任何调用路径（含测试里 import mts.__main__）都拿到 UTF-8
_force_utf8_io()


def main(argv=None) -> int:
    cli = _load_root_cli()
    return cli.main(argv)


if __name__ == "__main__":
    sys.exit(main())
