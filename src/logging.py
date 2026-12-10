import logging
import sys

from src.config import get_settings

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
NOISY_LOGGERS = ("httpx", "httpcore", "urllib3")


def setup_logging(level: str | int | None = None) -> logging.Logger:
    """Configure root logging from settings or an explicit level and return the app logger."""
    settings = get_settings() if level is None else None
    resolved_level: str | int = level if level is not None else settings.log_level
    if isinstance(resolved_level, str):
        resolved_level = resolved_level.strip().upper()

    logging.basicConfig(
        level=resolved_level,
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        stream=sys.stdout,
        force=True,
    )

    root_logger = logging.getLogger()
    noisy_level = logging.NOTSET if root_logger.isEnabledFor(logging.DEBUG) else logging.WARNING
    for logger_name in NOISY_LOGGERS:
        logging.getLogger(logger_name).setLevel(noisy_level)

    app_name = settings.name if settings is not None else "agent-alpha"
    return logging.getLogger(app_name)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a named logger, or the root logger when name is omitted."""
    return logging.getLogger(name)
