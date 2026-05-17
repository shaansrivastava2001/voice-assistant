"""Piper TTS. Synthesizes one sentence at a time to int16 PCM for the Player.

Sentence-level streaming is what gives low time-to-first-audio
(ARCHITECTURE.md §5 / §10).
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("tts")

_SENT = re.compile(r"(.+?[.!?;:])(\s+|$)", re.S)
_ABBR = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc."}


def split_sentences(buf: str):
    """Yield (sentence, remainder). Guards common abbreviations."""
    out, rest = [], buf
    while (m := _SENT.match(rest)):
        s = m.group(1).strip()
        if s.lower().split()[-1] in _ABBR and len(rest) > m.end():
            break  # wait for more text
        out.append(s)
        rest = rest[m.end():]
    return out, rest


class PiperTTS:
    def __init__(self, voice_model: str, sample_rate: int) -> None:
        from piper import PiperVoice  # piper-tts
        path = Path(voice_model).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"Piper voice not found: {path}. Run scripts/setup_models.sh")
        log.info("loading Piper voice %s", path.name)
        self.voice = PiperVoice.load(str(path))
        self.sample_rate = sample_rate
        self._lock = threading.Lock()

    def synth(self, text: str) -> np.ndarray:
        """Return int16 mono PCM (22.05 kHz) for one sentence.

        piper-tts >=1.x streams AudioChunk objects; concatenate their
        int16 arrays into one buffer for the Player.
        """
        text = text.strip()
        if not text:
            return np.zeros(0, np.int16)
        with self._lock:
            parts = [c.audio_int16_array for c in self.voice.synthesize(text)]
        return (np.concatenate(parts) if parts
                else np.zeros(0, np.int16)).astype(np.int16)
