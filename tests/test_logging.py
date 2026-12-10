import logging

from src.logging import get_logger, setup_logging


def test_setup_logging_explicit_level_and_noisy_loggers() -> None:
    logger = setup_logging("info")
    assert logger.name == "agent-alpha"
    assert logging.getLogger().level == logging.INFO
    assert logging.getLogger("httpx").level == logging.WARNING

    setup_logging("debug")
    assert logging.getLogger().level == logging.DEBUG
    assert logging.getLogger("httpx").level == logging.NOTSET


def test_setup_logging_from_settings_and_get_logger() -> None:
    logger = setup_logging()
    assert logger.name
    assert get_logger("src.agents.catalog").name == "src.agents.catalog"
