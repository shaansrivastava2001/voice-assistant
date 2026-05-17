"""Microphone capture: PortAudio callback -> lock-free-ish ring buffer.

The callback runs on PortAudio's own C thread. It must NEVER block or run
inference (ARCHITECTURE.md §1.3). It only copies bytes into a bounded deque.
"""
from __future__ import annotations

import collections
import logging
import queue

import numpy as np
import sounddevice as sd

log = logging.getLogger("mic")


class MicStream:
    def __init__(self, sample_rate: int, frame_ms: int,
                 device: int | None = None, max_queue: int = 200) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)  # e.g. 320
        self.device = device
        self._q: queue.Queue[bytes] = queue.Queue(maxsize=max_queue)
        self._stream: sd.RawInputStream | None = None

    def _callback(self, indata, frames, time_info, status) -> None:  # PortAudio thread
        if status:
            log.debug("mic status: %s", status)
        try:
            self._q.put_nowait(bytes(indata))
        except queue.Full:
            # Drop oldest to stay real-time rather than blocking the callback.
            try:
                self._q.get_nowait()
                self._q.put_nowait(bytes(indata))
            except queue.Empty:
                pass

    def start(self) -> None:
        self._stream = sd.RawInputStream(
            samplerate=self.sample_rate, blocksize=self.frame_samples,
            device=self.device, channels=1, dtype="int16",
            callback=self._callback,
        )
        self._stream.start()
        log.info("mic started @ %d Hz, %d-sample frames",
                 self.sample_rate, self.frame_samples)

    def frames(self):
        """Blocking generator of 20 ms int16 frames (call from an executor)."""
        while True:
            yield self._q.get()

    @staticmethod
    def rms(frame: bytes) -> float:
        a = np.frombuffer(frame, np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(a * a))) if a.size else 0.0

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
