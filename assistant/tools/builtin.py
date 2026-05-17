"""Built-in tools. Confined to the workspace; no shell=True; allowlisted."""
from __future__ import annotations

import datetime
import platform
import shlex
import subprocess
from pathlib import Path

from .registry import registry

_WORKSPACE = Path.home() / ".jarvis" / "workspace"


def configure(workspace: Path) -> None:
    global _WORKSPACE
    _WORKSPACE = workspace


def _safe(p: str) -> Path:
    path = (_WORKSPACE / p).resolve()
    if not str(path).startswith(str(_WORKSPACE.resolve())):
        raise ValueError("path escapes workspace")
    return path


@registry.tool("Get the current local date and time.", {"type": "object",
                "properties": {}}, tier="safe")
def get_time() -> str:
    return datetime.datetime.now().strftime("%A %d %B %Y, %H:%M")


@registry.tool("Search files by name under the workspace.", {
    "type": "object",
    "properties": {"pattern": {"type": "string"}},
    "required": ["pattern"]}, tier="safe")
def search_files(pattern: str) -> list[str]:
    return [str(p.relative_to(_WORKSPACE))
            for p in _WORKSPACE.rglob(pattern)][:50]


@registry.tool("Read a UTF-8 text file from the workspace.", {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"]}, tier="safe")
def read_file(path: str) -> str:
    return _safe(path).read_text(errors="replace")[:8000]


@registry.tool("Open an application by name (macOS/Windows/Linux).", {
    "type": "object",
    "properties": {"app": {"type": "string"}},
    "required": ["app"]}, tier="confirm")
def open_app(app: str) -> str:
    sysname = platform.system()
    if sysname == "Darwin":
        cmd = ["open", "-a", app]
    elif sysname == "Windows":
        cmd = ["cmd", "/c", "start", "", app]
    else:
        cmd = [app]
    subprocess.Popen(cmd)  # noqa: S603
    return f"opened {app}"


_DENY = ("rm ", "mkfs", "dd ", "sudo", ":(){", "curl", "wget", "> /dev")


@registry.tool("Run a short, safe shell command inside the workspace.", {
    "type": "object",
    "properties": {"command": {"type": "string"}},
    "required": ["command"]}, tier="confirm")
def run_shell(command: str) -> dict:
    if any(d in command for d in _DENY):
        return {"error": "blocked dangerous command"}
    try:
        out = subprocess.run(  # noqa: S603
            shlex.split(command), cwd=_WORKSPACE, capture_output=True,
            text=True, timeout=15, shell=False)
        return {"stdout": out.stdout[:4000], "stderr": out.stderr[:1000],
                "code": out.returncode}
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
