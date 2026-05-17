"""Entrypoint.

  python -m assistant.main            # local voice loop (CLI)
  python -m assistant.main --server   # FastAPI + WebSocket UI
"""
from __future__ import annotations

import argparse
import asyncio
import logging

from .config import load_config
from .logging_setup import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser(prog="jarvis")
    ap.add_argument("--config", default=None)
    ap.add_argument("--server", action="store_true",
                    help="run the web dashboard instead of the CLI loop")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg.logging.level, cfg.data_path())
    log = logging.getLogger("main")

    if args.server:
        import uvicorn
        from server.app import create_app
        log.info("dashboard: http://%s:%d", cfg.server.host, cfg.server.port)
        uvicorn.run(create_app(cfg), host=cfg.server.host,
                    port=cfg.server.port, log_level="warning")
        return

    from .orchestrator import Orchestrator
    orch = Orchestrator(cfg)
    try:
        asyncio.run(orch.run())
    except KeyboardInterrupt:
        log.info("bye")


if __name__ == "__main__":
    main()
