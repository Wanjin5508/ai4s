"""
日志工具模块。

职责：
- 提供统一的 logger 创建函数；
- 保证所有模块使用一致的日志格式；
- 避免每个 py 文件重复配置 logging。

与其他模块的联动：
- run_pipeline.py、DataPipeline、Trainer、Evaluator 和 Backtester 均通过 get_logger() 输出关键过程信息。
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
