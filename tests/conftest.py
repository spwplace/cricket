"""Shared pytest config. Force mock inference everywhere."""

from __future__ import annotations

import os

os.environ.setdefault("CRICKET_MOCK_INFERENCE", "1")
