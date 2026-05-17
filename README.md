# Jarvis — Local Voice Assistant

Fully local, offline-first voice assistant. Python + Ollama + faster-whisper +
Piper + **SQLite only** (no vector DB). Streaming STT→LLM→TTS with barge-in.

Read **[ARCHITECTURE.md](ARCHITECTURE.md)** for the full system design (all 18
topics: architecture, models, STT/TTS, SQLite memory & vector search, tools,
wake word, real-time pipeline, deployment, security, roadmap, pitfalls).

## Quick start (Apple Silicon / macOS)

```bash
# 0. Ollama must be running:  ollama serve   (separate terminal)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install portaudio                 # PortAudio for sounddevice
bash scripts/setup_models.sh           # pulls llama3.1:8b + nomic-embed + Piper voice

# Voice loop (push-to-talk: press Enter, speak, it answers):
python -m assistant.main

# Or the web dashboard with live transcript:
python -m assistant.main --server      # http://127.0.0.1:8765
```

## Configuration

Everything is in [config/config.yaml](config/config.yaml). Override any value
without editing the file:

```bash
ASSISTANT__LLM__MODEL=qwen2.5:7b ASSISTANT__STT__MODEL=base.en python -m assistant.main
```

Enable always-on wake word: set `wakeword.enabled: true` and
`assistant.push_to_talk: false` (requires `openwakeword`).

## Layout

| Path | What |
|---|---|
| `assistant/orchestrator.py` | FSM, streaming pipeline, barge-in |
| `assistant/audio/` | mic capture, VAD endpointing, cancellable player |
| `assistant/stt/` · `tts/` · `llm/` | faster-whisper · Piper · Ollama |
| `assistant/memory/` | SQLite schema, embeddings, hybrid vector search |
| `assistant/tools/` | sandboxed tool registry + built-ins |
| `server/` | FastAPI WebSocket dashboard |

## Phased build

MVP → real-time → smart memory → autonomous agent → multi-modal. See
ARCHITECTURE.md §15. This scaffold already covers Phases 1–4; tune `config.yaml`
to your hardware (recommended stacks in §18).
