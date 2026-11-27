"""Tiny logging helper with wall-clock timing."""
from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    log = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=_FMT, datefmt="%H:%M:%S", stream=sys.stdout)
    return log


@contextmanager
def timed(log: logging.Logger, what: str) -> Iterator[dict]:
    t0 = time.time()
    info: dict = {}
    log.info("▶ %s", what)
    yield info
    info["seconds"] = time.time() - t0
    log.info("✔ %s (%.1fs)", what, info["seconds"])
