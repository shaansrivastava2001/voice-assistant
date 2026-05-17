"""faster-whisper wrapper. One shared model; calls serialized via a lock.

faster-whisper is not truly streaming: we re-decode a growing buffer for
partials (fast, beam=1) and do one accurate final decode (beam=5). See
ARCHITECTURE.md §4.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
from faster_whisper import WhisperModel

log = logging.getLogger("stt")


def _pcm16_to_f32(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


class WhisperSTT:
    def __init__(self, model: str, device: str, compute_type: str,
                 language: str, beam_partial: int, beam_final: int) -> None:
        log.info("loading faster-whisper %s (%s/%s)…",
                 model, device, compute_type)
        self.model = WhisperModel(model, device=device,
                                  compute_type=compute_type)
        self.language = language
        self.beam_partial = beam_partial
        self.beam_final = beam_final
        self._lock = threading.Lock()
        self.transcribe(np.zeros(16000, np.float32))  # warm up

    def transcribe(self, audio: np.ndarray, final: bool = False) -> str:
        with self._lock:
            segments, _ = self.model.transcribe(
                audio,
                language=self.language,
                beam_size=self.beam_final if final else self.beam_partial,
                vad_filter=False,                  # we already VAD upstream
                condition_on_previous_text=False,  # avoids partial drift
            )
            return "".join(s.text for s in segments).strip()

    def transcribe_pcm(self, pcm: bytes, final: bool = True) -> str:
        return self.transcribe(_pcm16_to_f32(pcm), final=final)
