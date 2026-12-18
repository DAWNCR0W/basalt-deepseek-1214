"""Local DeepSeek Responses policy. No plaintext reasoning in UI events.

A client which asks to replay an item may return a short, random reference.
It has no text payload and is valid only while this process retains the turn.
Never include it or the text in a log. Cache misses act like omitted history.
"""
from __future__ import annotations

import collections
import os
import secrets
import threading
import time

PREFIX = "basalt.local2:"
_cache = collections.OrderedDict()
_lock = threading.Lock()
_size = 0
_LIFETIME = 1800
_LIMIT = 16 << 20
_MAX_ITEM = 512 << 10


def enabled():
    return os.environ.get("BASALT_DEEPSEEK_TURN") == "1"


def _trim(now):
    global _size
    while _cache and (len(_cache) > 128 or _size > _LIMIT or
                      next(iter(_cache.values()))[0] <= now):
        _, (_, body) = _cache.popitem(last=False)
        _size -= len(body)


def remember(text):
    global _size
    body = text.encode("utf-8")
    if not body or len(body) > _MAX_ITEM:
        return None
    key = PREFIX + secrets.token_urlsafe(32)
    with _lock:
        now = time.monotonic()
        _cache[key] = now + _LIFETIME, body
        _size += len(body)
        _trim(now)
    return key


def restore(key):
    with _lock:
        _trim(time.monotonic())
        item = _cache.get(key)
    return item[1].decode("utf-8") if item else ""


def clear():
    global _size
    with _lock:
        _cache.clear()
        _size = 0
