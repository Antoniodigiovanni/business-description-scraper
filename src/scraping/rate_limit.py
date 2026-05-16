from __future__ import annotations

import threading
import time
from collections import defaultdict


class HostRateLimiter:
    """Enforces a minimum interval between requests to the same host."""

    def __init__(self, min_interval_seconds: float) -> None:
        self._interval = min_interval_seconds
        self._last_request: dict[str, float] = defaultdict(float)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._global_lock = threading.Lock()

    def _get_host_lock(self, host: str) -> threading.Lock:
        """Return the per-host lock, creating it under the global lock if needed."""
        with self._global_lock:
            return self._locks[host]

    def wait(self, host: str) -> None:
        """Block until the minimum interval since the last request to this host has elapsed."""
        lock = self._get_host_lock(host)
        with lock:
            elapsed = time.monotonic() - self._last_request[host]
            remaining = self._interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
            self._last_request[host] = time.monotonic()
