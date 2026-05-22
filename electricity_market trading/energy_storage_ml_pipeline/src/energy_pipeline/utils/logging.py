"""
统一日志模块。

职责：
- 为项目内所有模块提供同一格式的 logger；
- 避免在业务代码中反复配置 logging；
- 保持命令行输出简洁，便于竞赛调试和提交前复盘。
"""

from __future__ import annotations

import logging
import os
import sys

_LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
_COLOR_LOG_FORMAT = "[%(asctime)s] %(log_color)s[%(levelname)s]%(reset)s [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _use_color(stream) -> bool:
    """Return whether terminal logs should use ANSI colors.

    colorlog outputs standard ANSI escape sequences, which are supported by
    common macOS and Linux terminals.  Colors are enabled only for interactive
    terminals by default so redirected experiment logs remain plain text.

    Environment controls:
    - NO_COLOR=1 or CLICOLOR=0 disables color.
    - FORCE_COLOR=1 or CLICOLOR_FORCE=1 enables color even when not attached to
      a TTY, useful for terminals wrapped by some IDEs or remote shells.
    """
    if os.environ.get("NO_COLOR") or os.environ.get("CLICOLOR") == "0":
        return False
    if os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE"):
        return True
    return bool(getattr(stream, "isatty", lambda: False)())


def _build_formatter(stream) -> logging.Formatter:
    """Build a color formatter when colorlog is available, otherwise fallback."""
    if _use_color(stream):
        try:
            from colorlog import ColoredFormatter

            return ColoredFormatter(
                fmt=_COLOR_LOG_FORMAT,
                datefmt=_DATE_FORMAT,
                log_colors={
                    "DEBUG": "cyan",
                    "INFO": "green",
                    "WARNING": "yellow",
                    "ERROR": "red",
                    "CRITICAL": "bold_red",
                },
                reset=True,
            )
        except ImportError:
            # Keep the pipeline runnable on archived environments that have not
            # installed the optional terminal-color dependency yet.
            pass

    return logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_build_formatter(sys.stdout))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
