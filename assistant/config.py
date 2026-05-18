"""Typed config loader. YAML file + ASSISTANT__SECTION__KEY env overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class AssistantCfg(BaseModel):
    name: str = "Swift"
    workspace: str = "~/.swift/workspace"
    data_dir: str = "~/.swift"
    push_to_talk: bool = True


class AudioCfg(BaseModel):
    input_device: int | None = None
    output_device: int | None = None
    sample_rate: int = 16000
    frame_ms: int = 20


class VadCfg(BaseModel):
    aggressiveness: int = 3
    start_ms: int = 150
    endpoint_ms: int = 500
    max_utterance_ms: int = 15000
    preroll_ms: int = 300
    barge_in_ms: int = 400
    energy_floor: int = 400
    barge_in_energy: int = 1800   # RMS gate for barge-in vs speaker echo
    barge_in_grace_ms: int = 700  # ignore mic just after assistant starts talking


class SttCfg(BaseModel):
    model: str = "small.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    beam_size_partial: int = 1
    beam_size_final: int = 5


class LlmCfg(BaseModel):
    host: str = "http://127.0.0.1:11434"
    model: str = "llama3.1:8b"
    keep_alive: str = "-1"
    num_ctx: int = 4096
    temperature: float = 0.4
    num_predict: int = 350
    max_tool_iters: int = 4
    tools_enabled: bool = False   # only llama3.2 etc. do structured tool calls


class TtsCfg(BaseModel):
    engine: str = "piper"
    voice_model: str = "~/.swift/voices/en_US-lessac-medium.onnx"
    sample_rate: int = 22050


class WakeCfg(BaseModel):
    enabled: bool = False
    model: str = "hey_jarvis"  # openWakeWord pretrained asset id (not the
                               # assistant name); only used if enabled=True
    threshold: float = 0.5


class MemoryCfg(BaseModel):
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768
    stm_max_turns: int = 12
    retrieval_k: int = 5
    retention_days: int = 90


class ServerCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class LoggingCfg(BaseModel):
    level: str = "INFO"


class Config(BaseModel):
    assistant: AssistantCfg = Field(default_factory=AssistantCfg)
    audio: AudioCfg = Field(default_factory=AudioCfg)
    vad: VadCfg = Field(default_factory=VadCfg)
    stt: SttCfg = Field(default_factory=SttCfg)
    llm: LlmCfg = Field(default_factory=LlmCfg)
    tts: TtsCfg = Field(default_factory=TtsCfg)
    wakeword: WakeCfg = Field(default_factory=WakeCfg)
    memory: MemoryCfg = Field(default_factory=MemoryCfg)
    server: ServerCfg = Field(default_factory=ServerCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)

    # --- derived paths ---
    def data_path(self) -> Path:
        p = Path(self.assistant.data_dir).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def workspace_path(self) -> Path:
        p = Path(self.assistant.workspace).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def db_path(self) -> Path:
        return self.data_path() / "memory.db"


def _apply_env(d: dict[str, Any]) -> dict[str, Any]:
    """ASSISTANT__LLM__MODEL=qwen2.5:7b -> d['llm']['model']."""
    for raw, val in os.environ.items():
        if not raw.startswith("ASSISTANT__"):
            continue
        _, section, key = raw.split("__", 2)
        d.setdefault(section.lower(), {})[key.lower()] = yaml.safe_load(val)
    return d


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or Path(__file__).resolve().parents[1] / "config" / "config.yaml")
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    return Config(**_apply_env(data or {}))
