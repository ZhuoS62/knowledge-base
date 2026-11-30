"""
项目统一日志配置
使用 colorlog 实现彩色终端输出
"""
import logging
import colorlog


def setup_logger(name: str = "knowledge_base") -> logging.Logger:
    """创建带颜色的 logger"""
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)

    fmt = colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "red,bg_white",
        },
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    return logger


logger = setup_logger()
