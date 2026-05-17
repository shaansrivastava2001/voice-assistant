"""Wake word (openWakeWord) with push-to-talk fallback (ARCHITECTURE.md §9).

Runs only in IDLE on the same 16 kHz frames. If disabled or unavailable, the
orchestrator uses PTT (Enter key / UI button) instead.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("wake")


class WakeWord:
    def __init__(self, model: str, threshold: float) -> None:
        self.threshold = threshold
        self.ok = False
        try:
            from openwakeword.model import Model
            self.model = Model(wakeword_models=[model])
            self.ok = True
            log.info("wake word '%s' loaded", model)
        except Exception as e:  # noqa: BLE001
            log.warning("wake word unavailable (%s); using push-to-talk", e)

    def feed(self, frame: bytes) -> bool:
        """Return True on detection. Expects 20 ms int16 @16 kHz."""
        if not self.ok:
            return False
        audio = np.frombuffer(frame, np.int16)
        scores = self.model.predict(audio)
        return any(v >= self.threshold for v in scores.values())
