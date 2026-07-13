"""
Logging configuration for the financial-rag pipeline.

Each layer gets its own log file under logs/. Both console and file
handlers are attached so you can watch live output and review history.

Usage:
    from observability.logger import get_layer_logger
    logger = get_layer_logger("layer1_download")
    logger.info("AAPL 2024 downloaded successfully")
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

LOGS_DIR = Path("logs")
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_layer_logger(layer_name: str) -> logging.Logger:
    """Return a logger that writes to both stdout and logs/{layer_name}.log.

    Args:
        layer_name: used as both the logger name and the log filename.
                    Convention: "layer1_download", "layer2_parser", etc.
    """
    logger = logging.getLogger(layer_name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    LOGS_DIR.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(LOGS_DIR / f"{layer_name}.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
