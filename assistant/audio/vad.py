"""webrtcvad + energy gate endpointing & barge-in detection.

Feed it 20 ms int16 frames; it yields complete utterances (bytes) and exposes
`voiced_run_ms` so the orchestrator can detect barge-in during SPEAKING.
"""
from __future__ import annotations

import collections
import logging

import webrtcvad

from .mic_stream import MicStream

log = logging.getLogger("vad")


class Endpointer:
    def __init__(self, sample_rate: int, frame_ms: int, aggressiveness: int,
                 start_ms: int, endpoint_ms: int, preroll_ms: int,
                 energy_floor: int, max_utterance_ms: int = 15000) -> None:
        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.energy_floor = energy_floor
        self.start_frames = max(1, start_ms // frame_ms)
        self.end_frames = max(1, endpoint_ms // frame_ms)
        self.max_frames = max(1, max_utterance_ms // frame_ms)
        self.preroll = collections.deque(maxlen=max(1, preroll_ms // frame_ms))
        self._reset()

    def _reset(self) -> None:
        self.triggered = False
        self.voiced_run = 0
        self.silence_run = 0
        self.buf: list[bytes] = []

    def is_speech(self, frame: bytes) -> bool:
        if MicStream.rms(frame) < self.energy_floor:
            return False
        try:
            return self.vad.is_speech(frame, self.sample_rate)
        except Exception:
            return False

    def voiced_run_ms(self) -> int:
        return self.voiced_run * self.frame_ms

    def push(self, frame: bytes) -> bytes | None:
        """Returns the full utterance bytes when an endpoint is detected."""
        speech = self.is_speech(frame)

        if not self.triggered:
            self.preroll.append(frame)
            self.voiced_run = self.voiced_run + 1 if speech else 0
            if self.voiced_run >= self.start_frames:
                self.triggered = True
                self.buf = list(self.preroll)   # include pre-roll (no clipping)
                self.preroll.clear()
                self.silence_run = 0
                log.debug("speech start")
            return None

        self.buf.append(frame)
        if speech:
            self.silence_run = 0
        else:
            self.silence_run += 1

        ended = self.silence_run >= self.end_frames
        capped = len(self.buf) >= self.max_frames  # hard stop: noisy room
        if ended or capped:
            utterance = b"".join(self.buf)
            log.debug("speech end (%d ms%s)", len(self.buf) * self.frame_ms,
                      ", capped" if capped and not ended else "")
            self._reset()
            return utterance
        return None
