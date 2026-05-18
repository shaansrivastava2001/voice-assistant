"""The conversation FSM: mic -> VAD -> STT -> LLM -> TTS -> player.

asyncio owns coordination; blocking CPU work (Whisper/Piper/SQLite) runs in a
thread pool. One `current_turn_task` enables clean barge-in cancellation
(ARCHITECTURE.md §1.4/§1.5/§10).
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Awaitable, Callable

import numpy as np

from .audio.mic_stream import MicStream
from .audio.player import Player
from .audio.vad import Endpointer
from .config import Config
from .events import Event, EventType, LatencyTrace, State
from .llm.ollama_client import OllamaClient
from .llm.prompts import build_system_prompt
from .memory.store import Memory
from .stt.whisper_stt import WhisperSTT
from .tools.builtin import configure as configure_tools
from .tools.registry import registry
from .tts.piper_tts import PiperTTS, split_sentences
from .wakeword.detector import WakeWord

log = logging.getLogger("orchestrator")
EventSink = Callable[[Event], Awaitable[None] | None]


class Orchestrator:
    def __init__(self, cfg: Config, on_event: EventSink | None = None) -> None:
        self.cfg = cfg
        self.on_event = on_event
        self.state = State.IDLE
        self.pool = ThreadPoolExecutor(max_workers=3)
        self._turn: asyncio.Task | None = None
        self._cancel = asyncio.Event()
        self._speak_t0 = 0.0  # when the assistant last started speaking

        configure_tools(cfg.workspace_path())
        registry.confirm_cb = lambda n, a: True  # TODO: wire UI/voice confirm

        self.mic = MicStream(cfg.audio.sample_rate, cfg.audio.frame_ms,
                             cfg.audio.input_device)
        self.player = Player(cfg.tts.sample_rate, cfg.audio.output_device)
        self.vad = Endpointer(
            cfg.audio.sample_rate, cfg.audio.frame_ms, cfg.vad.aggressiveness,
            cfg.vad.start_ms, cfg.vad.endpoint_ms, cfg.vad.preroll_ms,
            cfg.vad.energy_floor, cfg.vad.max_utterance_ms)
        self.stt = WhisperSTT(cfg.stt.model, cfg.stt.device,
                              cfg.stt.compute_type, cfg.stt.language,
                              cfg.stt.beam_size_partial, cfg.stt.beam_size_final)
        self.tts = PiperTTS(cfg.tts.voice_model, cfg.tts.sample_rate)
        self.llm = OllamaClient(
            cfg.llm.host, cfg.llm.model, keep_alive=cfg.llm.keep_alive,
            num_ctx=cfg.llm.num_ctx, temperature=cfg.llm.temperature,
            num_predict=cfg.llm.num_predict, max_tool_iters=cfg.llm.max_tool_iters,
            tools_enabled=cfg.llm.tools_enabled)
        self.mem = Memory(cfg.db_path(), cfg.llm.host, cfg.memory.embed_model,
                          cfg.memory.embed_dim, cfg.memory.stm_max_turns,
                          cfg.memory.retrieval_k)
        self.wake = WakeWord(cfg.wakeword.model, cfg.wakeword.threshold) \
            if cfg.wakeword.enabled else None

    # --- helpers ---
    async def _emit(self, t: EventType, data=None) -> None:
        if self.on_event:
            r = self.on_event(Event(t, data))
            if asyncio.iscoroutine(r):
                await r

    async def _set_state(self, s: State) -> None:
        self.state = s
        log.info("state -> %s", s.value)
        await self._emit(EventType.STATE, s.value)

    # --- main loop ---
    async def run(self) -> None:
        self.mic.start()
        self.player.start()
        await self.llm.warm()
        loop = asyncio.get_running_loop()
        frame_iter = self.mic.frames()
        ptt = self.cfg.assistant.push_to_talk or self.wake is None

        await self._set_state(State.IDLE)
        log.info("ready. %s", "Press Enter to talk." if ptt else "Say the wake word.")

        ptt_task = asyncio.create_task(self._ptt_watch()) if ptt else None
        try:
            while True:
                frame = await loop.run_in_executor(self.pool, next, frame_iter)

                if self.state == State.IDLE:
                    if self.wake and self.wake.feed(frame):
                        await self._wake_and_listen(loop, frame_iter)
                    continue

                if self.state == State.SPEAKING and self.player.is_active():
                    # Echo-aware barge-in: ignore the grace window right after
                    # we start talking, and require LOUD speech (RMS well above
                    # the assistant's own speaker bleed). Crude AEC substitute;
                    # a headset removes the problem entirely (ARCHITECTURE.md §17).
                    grace = (time.monotonic() - self._speak_t0) * 1000 \
                        < self.cfg.vad.barge_in_grace_ms
                    loud = MicStream.rms(frame) >= self.cfg.vad.barge_in_energy
                    if not grace and loud and self.vad.is_speech(frame):
                        self.vad.voiced_run += 1
                        if self.vad.voiced_run_ms() >= self.cfg.vad.barge_in_ms:
                            await self._barge_in()
                            await self._collect_and_respond(loop, frame_iter)
                    else:
                        self.vad.voiced_run = 0
        finally:
            if ptt_task:
                ptt_task.cancel()
            await self.shutdown()

    async def _ptt_watch(self) -> None:
        """Push-to-talk: Enter forces LISTENING (ARCHITECTURE.md §9)."""
        loop = asyncio.get_running_loop()
        while True:
            await loop.run_in_executor(None, input)
            if self.state == State.IDLE:
                await self._collect_and_respond(loop, self.mic.frames())
            elif self.state == State.SPEAKING:
                await self._barge_in()

    async def _wake_and_listen(self, loop, frame_iter) -> None:
        await self._emit(EventType.WAKE)
        await self._collect_and_respond(loop, frame_iter)

    async def _collect_and_respond(self, loop, frame_iter) -> None:
        await self._set_state(State.LISTENING)
        trace = LatencyTrace()
        trace.mark("listen_start")
        # Endpoint a single utterance.
        while True:
            frame = await loop.run_in_executor(self.pool, next, frame_iter)
            done = self.vad.push(frame)
            if done is not None:
                break
        trace.mark("speech_end")

        text = await loop.run_in_executor(
            self.pool, self.stt.transcribe_pcm, done, True)
        trace.mark("stt_done")
        if not text:
            await self._set_state(State.IDLE)
            return
        await self._emit(EventType.FINAL, text)
        log.info("user: %s", text)

        self._cancel.clear()
        self._turn = asyncio.create_task(self._respond(text, trace))
        try:
            await self._turn
        except asyncio.CancelledError:
            log.info("turn cancelled (barge-in)")

    async def _respond(self, user_text: str, trace: LatencyTrace) -> None:
        await self._set_state(State.THINKING)
        loop = asyncio.get_running_loop()

        self.mem.add_turn("user", user_text)
        memory_block = await loop.run_in_executor(
            self.pool, self.mem.retrieve, user_text)
        messages = [{"role": "system",
                     "content": build_system_prompt(self.cfg.assistant.name,
                                                    memory_block)}]
        messages += self.mem.recent_turns()

        tts_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=4)
        speaker = asyncio.create_task(self._speak_worker(tts_q, trace))

        full, buf, first = "", "", True
        try:
            async for delta in self.llm.chat_stream(
                    messages, tools=registry.schemas(),
                    run_tool=registry.run,
                    on_tool=lambda n, a, r: asyncio.create_task(
                        self._emit(EventType.TOOL_RESULT, {"tool": n}))):
                if self._cancel.is_set():
                    break
                if first:
                    trace.mark("first_token")
                    first = False
                full += delta
                buf += delta
                await self._emit(EventType.TOKEN, delta)
                sents, buf = split_sentences(buf)
                for s in sents:
                    await tts_q.put(s)
            if buf.strip() and not self._cancel.is_set():
                await tts_q.put(buf.strip())
        finally:
            await tts_q.put(None)
            await speaker

        if full.strip():
            self.mem.add_turn("assistant", full,
                              interrupted=self._cancel.is_set())
        log.info("latency ms: %s", trace.breakdown())
        await self._emit(EventType.LATENCY, trace.breakdown())
        await self._set_state(State.IDLE)

    async def _speak_worker(self, q: "asyncio.Queue[str | None]",
                            trace: LatencyTrace) -> None:
        loop = asyncio.get_running_loop()
        first = True
        while True:
            sent = await q.get()
            if sent is None or self._cancel.is_set():
                return
            if self.state != State.SPEAKING:
                self._speak_t0 = time.monotonic()
                await self._set_state(State.SPEAKING)
            pcm = await loop.run_in_executor(self.pool, self.tts.synth, sent)
            if first:
                trace.mark("first_audio")
                first = False
            if not self._cancel.is_set():
                self.player.play(pcm)

    async def _barge_in(self) -> None:
        await self._emit(EventType.BARGE_IN)
        self._cancel.set()
        self.player.stop()
        if self._turn and not self._turn.done():
            self._turn.cancel()
        self.vad.voiced_run = 0

    async def shutdown(self) -> None:
        self.player.stop()
        self.player.close()
        self.mic.stop()
        self.mem.close()
        await self.llm.aclose()
        self.pool.shutdown(wait=False)
        log.info("shut down")
