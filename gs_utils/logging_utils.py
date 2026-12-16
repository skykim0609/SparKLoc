"""Run logging: a full log file, warnings on the terminal and a run summary at exit.

Every driver script calls :func:`setup_logging` once at start-up. Afterwards

* every record of level INFO or above is written to ``<log_dir>/<run_name>_<timestamp>.log``;
* records of level WARNING or above are also written to the terminal (through ``tqdm.write``, so
  running progress bars are not broken);
* lines passed to :func:`add_summary` are logged at INFO and collected; when the process exits
  (normally or through an exception) they are printed on the terminal as one block, followed by
  the path of the log file.

Library modules only create module loggers (``logging.getLogger(__name__)``); when no driver set
up logging, Python's last-resort handler still shows their warnings on stderr.
"""
import atexit
import logging
import sys
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from tqdm import tqdm

__all__ = ["add_logging_args", "setup_logging", "add_summary"]

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
_CONSOLE_ONLY = "console_only"  # record attribute: terminal output that is not written to the log file

_summary_lines: List[str] = []
_log_path: Optional[Path] = None
_summary_logger = logging.getLogger("summary")


class _TqdmConsoleHandler(logging.Handler):
    """Writes records to stderr with ``tqdm.write`` so that active progress bars stay intact."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


class _ConsoleFormatter(logging.Formatter):
    """Bare message for console-only blocks, ``[LEVEL] message`` for warnings and errors."""

    def format(self, record: logging.LogRecord) -> str:
        if getattr(record, _CONSOLE_ONLY, False):
            return record.getMessage()
        return f"[{record.levelname}] {record.name}: {super().format(record)}"


def add_logging_args(parser: ArgumentParser) -> None:
    """Add ``--log_dir`` to a driver's argument parser."""
    parser.add_argument("--log_dir", type=str, default="logs",
                        help="Folder of the run log files (<script>_<timestamp>.log)")


def setup_logging(run_name: str, log_dir: str = "logs", level: int = logging.INFO) -> Path:
    """Configure the root logger for a driver run (see the module docstring).

    Args:
        run_name: Prefix of the log file name, usually the script name.
        log_dir: Folder of the log file (created if missing).
        level: Minimum level written to the log file.

    Returns:
        The path of the log file.
    """
    global _log_path
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    _log_path = log_dir_path / f"{run_name}_{datetime.now():%Y%m%d_%H%M%S}.log"

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(level)

    file_handler = logging.FileHandler(_log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    file_handler.addFilter(lambda record: not getattr(record, _CONSOLE_ONLY, False))
    root.addHandler(file_handler)

    console_handler = _TqdmConsoleHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(_ConsoleFormatter("%(message)s"))
    console_handler.addFilter(lambda record: record.levelno >= logging.WARNING
                              or getattr(record, _CONSOLE_ONLY, False))
    root.addHandler(console_handler)

    logging.captureWarnings(True)
    atexit.register(_emit_summary)
    logging.getLogger(__name__).info("Logging %s to %s", run_name, _log_path)
    return _log_path


def add_summary(message: str) -> None:
    """Log ``message`` at INFO and add it to the run summary printed on the terminal at exit."""
    _summary_logger.info(message)
    _summary_lines.extend(message.splitlines() or [""])


def _emit_summary() -> None:
    """Print the collected summary block and the log file path on the terminal."""
    lines = ["", "=" * 25 + " Run summary " + "=" * 25, *_summary_lines]
    if _log_path is not None:
        lines.append(f"Full log: {_log_path}")
    _summary_logger.info("\n".join(lines), extra={_CONSOLE_ONLY: True})
