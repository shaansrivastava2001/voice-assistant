"""State machine + event types shared across the pipeline."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class State(str, Enum):
    IDLE = "idle"            # waiting for wake word / PTT
    LISTENING = "listening"  # capturing user speech
    THINKING = "thinking"    # LLM generating (+ tools)
    SPEAKING = "speaking"    # TTS playing


class EventType(str, Enum):
    WAKE = "wake"
    PARTIAL = "partial"        # interim transcript (UI only)
    FINAL = "final"            # final user utterance
    TOKEN = "token"            # LLM token delta
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    STATE = "state"
    BARGE_IN = "barge_in"
    SPEAKING_DONE = "speaking_done"
    ERROR = "error"
    LATENCY = "latency"        # per-turn timing breakdown


@dataclass
class Event:
    type: EventType
    data: Any = None
    ts: float = field(default_factory=time.monotonic)


class LatencyTrace:
    """Per-turn timestamps for profiling (see ARCHITECTURE.md §13)."""

    def __init__(self) -> None:
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> None:
        self.marks[name] = time.monotonic()

    def breakdown(self) -> dict[str, float]:
        keys = list(self.marks)
        return {
            f"{a}->{b}": round((self.marks[b] - self.marks[a]) * 1000, 1)
            for a, b in zip(keys, keys[1:])
        }
