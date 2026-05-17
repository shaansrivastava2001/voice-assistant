"""Decorator-based tool registry with permission tiers (ARCHITECTURE.md §8/§14).

`deny`-tier tools are never exposed to the model. `confirm` tools require an
out-of-band approval callback to return True.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

log = logging.getLogger("tools")

Tier = str  # "safe" | "confirm" | "deny"


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]
    tier: Tier


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self.confirm_cb: Callable[[str, dict], bool] | None = None

    def tool(self, description: str, parameters: dict, tier: Tier = "safe"):
        def deco(fn: Callable[..., Any]):
            self._tools[fn.__name__] = Tool(fn.__name__, description,
                                            parameters, fn, tier)
            return fn
        return deco

    def schemas(self) -> list[dict]:
        """OpenAI/Ollama tool schema — excludes `deny` tools."""
        return [{
            "type": "function",
            "function": {"name": t.name, "description": t.description,
                         "parameters": t.parameters},
        } for t in self._tools.values() if t.tier != "deny"]

    def run(self, name: str, args: dict) -> Any:
        t = self._tools.get(name)
        if t is None or t.tier == "deny":
            return {"error": f"unknown or denied tool: {name}"}
        if t.tier == "confirm":
            ok = self.confirm_cb(name, args) if self.confirm_cb else False
            if not ok:
                return {"error": "user declined"}
        log.info("tool %s(%s)", name, args)
        try:
            return t.fn(**args)
        except Exception as e:  # noqa: BLE001
            log.exception("tool %s failed", name)
            return {"error": str(e)}


registry = ToolRegistry()
