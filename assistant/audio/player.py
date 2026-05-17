"""Cancellable streaming playback. Piper PCM chunks -> output ring buffer.

`stop()` zeroes the buffer immediately for instant barge-in (ARCHITECTURE.md
§1.5 / §10).
"""
from __future__ import annotations

import logging
import queue
import threading

import numpy as np
import sounddevice as sd

log = logging.getLogger("player")


class Player:
    def __init__(self, sample_rate: int, device: int | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stream: sd.OutputStream | None = None
        self._cur = np.zeros(0, np.int16)
        self._lock = threading.Lock()
        self._active = threading.Event()

    def _callback(self, outdata, frames, time_info, status) -> None:
        out = outdata.reshape(-1)
        i = 0
        with self._lock:
            while i < frames:
                if self._cur.size == 0:
                    try:
                        chunk = self._q.get_nowait()
                    except queue.Empty:
                        break
                    if chunk is None:
                        self._active.clear()
                        break
                    self._cur = chunk
                n = min(frames - i, self._cur.size)
                out[i:i + n] = self._cur[:n]
                self._cur = self._cur[n:]
                i += n
        if i < frames:
            out[i:] = 0  # underflow -> silence (not noise)

    def start(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16",
            device=self.device, callback=self._callback, blocksize=0,
        )
        self._stream.start()

    def play(self, pcm: np.ndarray) -> None:
        """Enqueue an int16 mono chunk (a synthesized sentence)."""
        self._active.set()
        self._q.put(np.asarray(pcm, np.int16))

    def is_active(self) -> bool:
        return self._active.is_set() or not self._q.empty() or self._cur.size > 0

    def stop(self) -> None:
        """Instant flush for barge-in / cancellation."""
        with self._lock:
            self._cur = np.zeros(0, np.int16)
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        self._active.clear()

    def close(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
