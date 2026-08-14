"""Logger utility for standardized experiment logging."""

import logging
import sys
from typing import Optional


def setup_logger(
    name: str = "RecSystem", log_file: Optional[str] = None, level: int = logging.INFO
) -> logging.Logger:
    """Configure and return a standard formatted logger.

    Args:
        name: Name of the logger module.
        log_file: Optional file path to log output.
        level: Logging level (e.g. logging.INFO).

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
