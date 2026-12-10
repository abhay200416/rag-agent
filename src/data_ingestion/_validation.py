import logging
from os import PathLike
from pathlib import Path


def resolve_file_path(
    file_path: str | Path | PathLike[str],
    logger: logging.Logger,
) -> Path:
    """Validate and convert a path-like input into a Path."""
    if isinstance(file_path, str) and not file_path.strip():
        logger.error("Invalid file_path: empty string")
        raise ValueError("file_path must be a non-empty path")
    try:
        return Path(file_path)
    except TypeError as exc:
        logger.error("Invalid file_path type %s: %s", type(file_path).__name__, exc)
        raise TypeError("file_path must be a str or PathLike") from exc


def validate_regular_file(file_path: Path, logger: logging.Logger) -> None:
    """Ensure the path exists and points to a regular file."""
    if not file_path.exists():
        logger.error("File not found: %s", file_path)
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.is_dir():
        logger.error("Expected a file, got a directory: %s", file_path)
        raise IsADirectoryError(f"Expected a file, got a directory: {file_path}")
    if not file_path.is_file():
        logger.error("Path is not a regular file: %s", file_path)
        raise OSError(f"Path is not a regular file: {file_path}")
