"""In-process stand-in for the few Redis commands the app uses, for hosts without Redis (serverless).

Per-instance only: rate limits, the search cache and job status are not shared between instances,
and everything durable (logins, logouts, data) already lives in PostgreSQL.
"""
import threading
import time


class MemoryRedis:
    def __init__(self):
        self._d: dict = {}
        self._exp: dict = {}
        self._lock = threading.Lock()

    def _alive(self, k):
        e = self._exp.get(k)
        if e is not None and e <= time.monotonic():
            self._d.pop(k, None)
            self._exp.pop(k, None)
        return k in self._d

    def ping(self):
        return True

    def get(self, k):
        with self._lock:
            return self._d.get(k) if self._alive(k) else None

    def set(self, k, v):
        with self._lock:
            self._d[k] = str(v)
            self._exp.pop(k, None)
        return True

    def setex(self, k, seconds, v):
        with self._lock:
            self._d[k] = str(v)
            self._exp[k] = time.monotonic() + float(seconds)
        return True

    def incr(self, k):
        with self._lock:
            n = int(self._d.get(k, 0) if self._alive(k) else 0) + 1
            self._d[k] = str(n)
            return n

    def expire(self, k, seconds):
        with self._lock:
            if self._alive(k):
                self._exp[k] = time.monotonic() + float(seconds)
                return True
            return False

    def exists(self, *keys):
        with self._lock:
            return sum(1 for k in keys if self._alive(k))

    def delete(self, *keys):
        with self._lock:
            n = 0
            for k in keys:
                n += self._d.pop(k, None) is not None
                self._exp.pop(k, None)
            return n

    def flushdb(self):
        with self._lock:
            self._d.clear()
            self._exp.clear()

    def _h(self, k) -> dict:
        h = self._d.get(k) if self._alive(k) else None
        if not isinstance(h, dict):
            h = {}
            self._d[k] = h
        return h

    def hset(self, k, field, value):
        with self._lock:
            self._h(k)[field] = str(value)
        return 1

    def hget(self, k, field):
        with self._lock:
            return self._h(k).get(field)

    def hkeys(self, k):
        with self._lock:
            return list(self._h(k).keys())

    def hvals(self, k):
        with self._lock:
            return list(self._h(k).values())

    def hdel(self, k, *fields):
        with self._lock:
            h = self._h(k)
            return sum(h.pop(f, None) is not None for f in fields)
