"""Az utolsó naplósorok memóriában tartása az admin felület „Napló” lapjához."""
from __future__ import annotations

import collections
import logging


class LogRing(logging.Handler):
    def __init__(self, n: int = 400):
        super().__init__()
        self.lines: collections.deque = collections.deque(maxlen=n)
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%m-%d %H:%M:%S"))

    def emit(self, record):
        try:
            self.lines.append(self.format(record))
        except Exception:
            pass


LOG_RING = LogRing()
