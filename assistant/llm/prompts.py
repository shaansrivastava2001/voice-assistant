"""System prompt assembly. Keep it short — every token is prefilled per turn."""
from __future__ import annotations

SYSTEM_BASE = """You are {name}, a local voice assistant. You are speaking out loud.

Rules:
- Answer in concise, natural spoken sentences. No markdown, no bullet lists,
  no code blocks unless explicitly asked.
- Start with a short sentence so speech can begin quickly.
- If you don't know, say so. Do not invent facts or tool results.
- Use a tool only when it is needed; never claim you did something you didn't.
"""


def build_system_prompt(name: str, memory_block: str = "") -> str:
    p = SYSTEM_BASE.format(name=name)
    if memory_block.strip():
        p += "\n\nRelevant memory (may be incomplete):\n" + memory_block.strip()
    return p
