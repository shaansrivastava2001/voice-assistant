"""Ollama /api/chat: token streaming + bounded tool-calling loop.

True async I/O via httpx — no thread needed (ARCHITECTURE.md §6).
"""
from __future__ import annotations

import json
import logging
from typing import AsyncIterator, Callable

import httpx

log = logging.getLogger("llm")


class OllamaClient:
    def __init__(self, host: str, model: str, *, keep_alive: str = "-1",
                 num_ctx: int = 4096, temperature: float = 0.4,
                 num_predict: int = 350, max_tool_iters: int = 4,
                 tools_enabled: bool = False) -> None:
        self.host = host.rstrip("/")
        self.model = model
        # Ollama treats a *string* keep_alive as a Go duration ("5m"); a bare
        # number must be an int (seconds, or -1 = forever). "-1" the string is
        # an invalid duration -> 400. Coerce numerics to int, keep "5m" as-is.
        try:
            self.keep_alive: int | str = int(keep_alive)
        except (TypeError, ValueError):
            self.keep_alive = keep_alive
        self.options = {"num_ctx": num_ctx, "temperature": temperature,
                        "num_predict": num_predict}
        self.max_tool_iters = max_tool_iters
        self.tools_enabled = tools_enabled
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120.0,
                                                               connect=5.0))

    async def warm(self) -> None:
        try:
            await self._client.post(f"{self.host}/api/chat", json={
                "model": self.model, "messages": [{"role": "user",
                "content": "hi"}], "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"num_predict": 1}})
            log.info("ollama model %s warm", self.model)
        except Exception as e:  # noqa: BLE001
            log.warning("warm-up failed: %s", e)

    async def _stream_once(self, messages: list[dict], tools: list[dict] | None):
        payload = {
            "model": self.model, "messages": messages, "stream": True,
            "keep_alive": self.keep_alive, "options": self.options,
        }
        if tools:
            payload["tools"] = tools
        async with self._client.stream("POST", f"{self.host}/api/chat",
                                       json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line.strip():
                    yield json.loads(line)

    async def chat_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        run_tool: Callable[[str, dict], "object"] | None = None,
        on_tool: Callable[[str, dict, object], None] | None = None,
    ) -> AsyncIterator[str]:
        """Yields assistant text deltas. Handles tool calls transparently.

        `run_tool(name, args)` may be sync or async; result is JSON-encoded
        back to the model. Loop is bounded by `max_tool_iters`.
        """
        if not self.tools_enabled:
            tools = None  # model can't do structured tool calls -> don't tempt it
        messages = list(messages)
        for _ in range(self.max_tool_iters + 1):
            tool_calls: list[dict] = []
            saw_text = False
            async for chunk in self._stream_once(messages, tools):
                msg = chunk.get("message", {})
                if msg.get("tool_calls"):
                    tool_calls.extend(msg["tool_calls"])
                delta = msg.get("content", "")
                if delta:
                    saw_text = True
                    yield delta
                if chunk.get("done"):
                    break

            if not tool_calls:
                return
            # Echo the assistant tool-call turn, then append tool results.
            messages.append({"role": "assistant", "content": "",
                             "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = tc["function"]
                name = fn["name"]
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                try:
                    res = run_tool(name, args) if run_tool else "no tool runner"
                    if hasattr(res, "__await__"):
                        res = await res
                except Exception as e:  # noqa: BLE001
                    res = {"error": str(e)}
                if on_tool:
                    on_tool(name, args, res)
                messages.append({"role": "tool", "name": name,
                                 "content": json.dumps(res, default=str)})
            if saw_text:
                # Some models stream prose AND tools; keep prose, then continue.
                continue
        log.warning("max tool iterations reached")

    async def aclose(self) -> None:
        await self._client.aclose()
