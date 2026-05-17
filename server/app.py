"""FastAPI + WebSocket bridge. The orchestrator runs in-process; events are
fanned out to all connected browsers (ARCHITECTURE.md §11)."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from assistant.config import Config
from assistant.events import Event

log = logging.getLogger("server")
_STATIC = Path(__file__).parent / "static"


def create_app(cfg: Config) -> FastAPI:
    from assistant.orchestrator import Orchestrator

    app = FastAPI(title="Jarvis")
    clients: set[WebSocket] = set()
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}

    async def broadcast(ev: Event) -> None:
        msg = json.dumps({"type": ev.type.value, "data": ev.data})
        for ws in list(clients):
            try:
                await ws.send_text(msg)
            except Exception:  # noqa: BLE001
                clients.discard(ws)

    def sink(ev: Event):
        loop = loop_holder.get("loop")
        if loop:
            asyncio.run_coroutine_threadsafe(broadcast(ev), loop)

    orch = Orchestrator(cfg, on_event=sink)

    @app.on_event("startup")
    async def _startup() -> None:
        loop_holder["loop"] = asyncio.get_running_loop()
        asyncio.create_task(orch.run())

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse((_STATIC / "index.html").read_text())

    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        await sock.accept()
        clients.add(sock)
        try:
            while True:
                cmd = json.loads(await sock.receive_text())
                if cmd.get("cmd") == "talk":      # push-to-talk from browser
                    orch._cancel.clear()
                    asyncio.create_task(orch._collect_and_respond(
                        asyncio.get_running_loop(), orch.mic.frames()))
                elif cmd.get("cmd") == "stop":
                    await orch._barge_in()
        except WebSocketDisconnect:
            clients.discard(sock)

    return app
