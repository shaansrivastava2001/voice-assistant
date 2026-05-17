# Jarvis — Local Voice Assistant: Architecture & Engineering Guide

A fully local, offline-first, Jarvis-style voice assistant. Python + Ollama +
faster-whisper + Piper + **SQLite only** (no vector DB).

Target machine for this guide: Apple Silicon (arm64) macOS, but every decision
notes the Linux/Windows + CPU/GPU variant.

---

## 1. Full System Architecture

### 1.1 Components

```
                          ┌───────────────────────────────────────────┐
                          │                Orchestrator                │
                          │  (async event loop, state machine, bus)     │
                          └───────────────────────────────────────────┘
   mic       ┌────────┐    ┌─────────┐   ┌─────────┐   ┌───────────┐   ┌────────┐  speaker
  ───────►   │ Wake   │──► │  VAD    │──►│  STT    │──►│   LLM     │──►│  TTS   │ ────────►
  16k PCM    │ Word   │    │webrtcvad│   │f-whisper│   │  Ollama   │   │ Piper  │  48k PCM
             └────────┘    └─────────┘   └─────────┘   └───────────┘   └────────┘
                                              │              │  ▲
                                              │              ▼  │
                                              │        ┌───────────────┐
                                              └───────► │   Memory      │ (SQLite)
                                              barge-in  │ STM/LTM/vec   │
                                                        └───────────────┘
                                                               │
                                                        ┌───────────────┐
                                                        │  Tool Engine  │ (sandboxed)
                                                        └───────────────┘
```

| Component | Responsibility | Tech |
|---|---|---|
| Audio In | Capture 16 kHz mono PCM from mic in 20 ms frames | `sounddevice` (PortAudio) |
| Wake Word | Detect "Hey Jarvis", gate the pipeline | `openWakeWord` (default) / Porcupine |
| VAD | Segment speech vs silence, endpointing, barge-in | `webrtcvad` + energy gate |
| STT | Stream audio → text, partial + final | `faster-whisper` (CTranslate2) |
| LLM | Reasoning, tool calls, response generation | Ollama HTTP streaming |
| Memory | Short/long/semantic memory, retrieval | SQLite (+ blob embeddings) |
| Tools | Side effects: apps, files, shell, web, APIs | registry + sandbox |
| TTS | Text → audio, sentence-streamed | Piper (onnxruntime) |
| Audio Out | Low-latency playback, cancellable | `sounddevice` output stream |
| Orchestrator | Owns the conversation FSM, queues, cancellation | `asyncio` |
| Server/UI | Live transcript, control, visualization | FastAPI + WebSocket |

### 1.2 Audio flow

1. Mic callback (a real OS thread owned by PortAudio) pushes 20 ms `int16`
   frames into a thread-safe ring buffer.
2. Wake-word task consumes frames (cheap, ~1–3% CPU). On detection it flips the
   FSM to `LISTENING` and forwards subsequent frames to VAD.
3. VAD marks speech start; frames are accumulated and fed to STT in ~200–500 ms
   chunks for partial transcripts. VAD silence of `endpoint_ms` (≈700 ms) =
   utterance end → final transcript.
4. Final text → Orchestrator → Memory retrieval builds the prompt → Ollama
   stream begins. Tokens are buffered into **sentence-sized** chunks.
5. Each completed sentence is enqueued to TTS. Piper synthesizes a WAV chunk;
   the player streams it to the output device.
6. While TTS plays, VAD keeps running on the mic. If the user speaks over the
   assistant (barge-in), the orchestrator cancels LLM + TTS + playback and
   returns to `LISTENING`.

### 1.3 Threading / async model

The hard rule: **one asyncio event loop owns coordination; blocking CPU work
runs in dedicated threads/processes and communicates via `asyncio.Queue` (set
from the loop) or `janus`-style thread-safe queues.**

| Work | Where it runs | Why |
|---|---|---|
| PortAudio mic/speaker callbacks | C thread (PortAudio) | Must never block; only memcpy into ring buffer |
| Wake word / VAD | asyncio task, light NumPy | Cheap, must stay responsive |
| faster-whisper inference | `loop.run_in_executor` thread (or subprocess) | Releases GIL in CTranslate2 native code |
| Ollama HTTP stream | native async (`httpx`/`aiohttp`) | True async I/O, no thread needed |
| Piper synthesis | executor thread | onnxruntime releases GIL |
| SQLite | executor thread, one writer | SQLite calls are blocking |

Never call a blocking function directly in a coroutine. Wrap with
`await loop.run_in_executor(pool, fn, ...)`.

### 1.4 Streaming pipeline & event loop

The orchestrator is a finite state machine driven by an event bus
(`asyncio.Queue` of typed events — see `assistant/events.py`):

```
IDLE ──wake──► LISTENING ──speech_end──► THINKING ──first_token──► SPEAKING
  ▲                │                                                  │
  │                └────────────── barge_in / timeout ────────────────┘
  └──────────────────────── tts_done / cancelled ────────────────────┘
```

Pipelining: STT-final → LLM → TTS are connected by bounded queues, so token N+1
generates while sentence N is still synthesizing and sentence N-1 is still
playing. This three-stage overlap is what gives sub-second perceived latency.

### 1.5 Interruption handling

Each turn runs under a single `asyncio.Task` plus a `CancelScope` token. Barge-in
(VAD detects sustained user speech while `SPEAKING`) does:

1. `task.cancel()` on the LLM/TTS pipeline task.
2. Tell Ollama to stop (close the response stream / `keep_alive` unaffected).
3. Flush the TTS queue and call `player.stop()` (zero the output ring buffer).
4. Persist a partial-assistant-turn marker to memory (so the model knows it was
   cut off).
5. Transition `SPEAKING → LISTENING` and feed the new speech to STT.

Debounce barge-in: require ≥ 250–400 ms of voiced frames to avoid the assistant
cutting itself off on its own speaker bleed (also use echo gating: ignore mic
input whose energy correlates with the playback buffer, or use a headset).

### 1.6 Memory architecture (overview, detail in §7)

Three tiers, all in one SQLite file:
- **Short-term**: last N turns of the live conversation (rolling window in the
  prompt).
- **Long-term**: durable facts/preferences, episodic summaries.
- **Semantic**: chunked text + embeddings (BLOB) with brute-force cosine search
  in SQLite (optionally `sqlite-vec` extension if allowed — pure SQLite).

### 1.7 Agent / tool-calling architecture

Ollama models that support tools (Llama 3.1/3.2, Qwen2.5, Mistral) emit
structured `tool_calls`. Loop:

```
build prompt (system + memory + tools schema + history + user)
 └► Ollama stream
     ├─ if tool_calls: execute via registry (sandboxed) → append tool result
     │                  → loop again (bounded, max_tool_iters)
     └─ else: stream final answer → TTS
```

Tools are plain Python callables registered with a JSON schema. The registry
enforces permission tiers (read-only, confirm-required, denied).

---

## 2. Project Structure

```
voice-assistant/
├── ARCHITECTURE.md            ← this file
├── README.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── config/
│   └── config.yaml            ← single source of tunables
├── scripts/
│   └── setup_models.sh        ← pull ollama models, fetch piper voice
├── assistant/
│   ├── main.py                ← entrypoint (CLI / server)
│   ├── config.py              ← typed settings loader
│   ├── logging_setup.py
│   ├── events.py              ← event & state enums, dataclasses
│   ├── orchestrator.py        ← FSM, pipeline, interruption
│   ├── audio/
│   │   ├── mic_stream.py      ← sounddevice capture → ring buffer
│   │   ├── vad.py             ← webrtcvad + energy endpointing
│   │   └── player.py          ← cancellable streaming playback
│   ├── stt/
│   │   └── whisper_stt.py     ← faster-whisper streaming wrapper
│   ├── tts/
│   │   └── piper_tts.py       ← Piper sentence-streamed synthesis
│   ├── llm/
│   │   ├── ollama_client.py   ← streaming + tool-call loop
│   │   └── prompts.py         ← system prompt templates
│   ├── memory/
│   │   ├── db.py              ← schema, migrations, connection
│   │   ├── store.py           ← STM/LTM CRUD + summarization hook
│   │   └── vectors.py         ← embeddings + SQLite cosine search
│   ├── tools/
│   │   ├── registry.py        ← decorator-based registry + perms
│   │   └── builtin.py         ← shell, files, open-app, web, time
│   └── wakeword/
│       └── detector.py        ← openWakeWord / push-to-talk fallback
├── server/
│   ├── app.py                 ← FastAPI + WebSocket bridge
│   └── static/index.html      ← live transcript + waveform UI
└── tests/
    └── test_memory.py
```

Scalability: every stage is an interface with one implementation now; swap STT
(`whisper_stt` → `vosk`), TTS (`piper` → `coqui`), or LLM transport without
touching the orchestrator. Add tools by dropping a decorated function in
`tools/`. The event bus decouples producers/consumers so you can add a stage
(e.g. translation) by inserting a queue.

---

## 3. Recommended Models (Ollama)

Pick by RAM and use case. Apple Silicon uses unified memory + Metal — model
must fit in (unified RAM − OS/app overhead, ~3–4 GB). On NVIDIA, model must fit
in VRAM for full speed; spillover to system RAM tanks tokens/sec.

| Use case | Model (Ollama tag) | Quant | RAM/VRAM | Notes |
|---|---|---|---|---|
| Voice default (balanced) | `llama3.1:8b` or `qwen2.5:7b` | Q4_K_M | ~6 GB | Native tool calling, good latency |
| Low-end / 8 GB Mac / CPU | `llama3.2:3b` or `qwen2.5:3b` | Q4_K_M | ~3 GB | Fast, decent chat, weaker reasoning |
| Tiny / 4 GB / Pi-class | `qwen2.5:1.5b` / `llama3.2:1b` | Q4 | ~1–2 GB | Snappy, command-style only |
| Coding | `qwen2.5-coder:7b` | Q4_K_M | ~6 GB | Best small coder; `:14b` if 16 GB+ |
| Reasoning | `qwen3:8b` / `deepseek-r1:8b` | Q4_K_M | ~7 GB | Slower first token (think tokens); gate for voice |
| High-end GPU (24 GB+) | `qwen2.5:14b` / `llama3.1:70b`(48 GB) | Q4/Q5 | 12–48 GB | Best quality |
| Embeddings | `nomic-embed-text` (768d) or `mxbai-embed-large` (1024d) | — | ~0.5 GB | For SQLite semantic memory |

Tradeoffs:
- **Latency vs quality**: 3B answers in ~300 ms first token on M-series; 8B
  ~500–900 ms; 14B+ ~1.5 s. Voice UX cares most about *first token* and
  *first sentence*, not total tokens.
- **Reasoning models** (`r1`, `qwen3` thinking) emit long hidden reasoning →
  bad for voice unless you disable/parse `<think>`. Use them only for explicit
  "think hard" intents and speak only the post-think answer.
- **Tool calling** is most reliable on Llama 3.1 8B, Qwen2.5 7B+. 1–3B models
  do tools poorly — prefer a constrained JSON prompt for them.
- Keep model warm: Ollama `keep_alive: -1` (or long) avoids 1–3 s reload.

Voice-assistant behavior: small system prompt, low `temperature` (0.3–0.5),
cap `num_predict`, instruct "concise spoken answers, no markdown, no lists
unless asked." Set `num_ctx` to the smallest that fits your memory window
(2k–4k) — large ctx slows prefill on every turn.

---

## 4. Speech-to-Text Design

**Stack:** `sounddevice` (capture) → `webrtcvad` (VAD) → `faster-whisper`.

- **Mic streaming**: open a 16 kHz mono `int16` `RawInputStream`,
  `blocksize=320` (20 ms). The callback only copies bytes into a lock-free ring
  buffer — never run inference there.
- **VAD**: `webrtcvad` requires 10/20/30 ms frames at 8/16/32/48 kHz. Use 20 ms
  @16 kHz, aggressiveness 2–3. Combine with an RMS energy gate to reject
  fan/keyboard noise that fools webrtcvad.
- **Endpointing**: state machine — `triggered` after `start_ms` (≈150 ms) of
  voiced frames (with a small pre-roll buffer of ~300 ms so you don't clip the
  first phoneme); `end` after `endpoint_ms` (≈700 ms) of silence.
- **Buffering**: keep a 300 ms pre-roll deque so STT sees audio *before* VAD
  triggered.
- **Partial transcription**: every ~400 ms of accumulated speech, run
  `faster-whisper` on the buffer so far → emit partial text to the UI (not to
  the LLM). Use `condition_on_previous_text=False`, `beam_size=1`, and a small
  model for partials.
- **Streaming/final**: faster-whisper is *not* truly streaming — you re-decode a
  growing window. Strategy: partials on `small`/`base` for responsiveness, then
  one final decode on the full utterance with `beam_size=5` for accuracy. Or run
  `distil-large-v3` once at end on GPU.
- **Interruption detection**: VAD runs continuously, including during
  `SPEAKING`. Sustained voiced frames there → barge-in event.
- **Real-time optimizations**: `compute_type="int8"` (CPU) /
  `"int8_float16"` or `"float16"` (GPU/Metal via CUDA only — on Mac use CPU
  int8, it's fast enough for base/small), `vad_filter=False` (you already VAD),
  `language="en"` fixed (skips detection), single beam for partials, reuse one
  `WhisperModel` instance (it's thread-safe for sequential calls; serialize via
  a lock or single executor).

Model sizing for STT: `base.en` (~1 GB, ~150 ms/utterance CPU) for low-end;
`small.en` balanced; `distil-large-v3` if GPU. Mac arm64: CTranslate2 runs CPU
int8 very efficiently — `small.en` is the sweet spot.

---

## 5. Text-to-Speech Design

| Engine | Quality | Latency | Offline | Voice clone | Verdict |
|---|---|---|---|---|---|
| `pyttsx3` (NSSpeech/SAPI/espeak) | Robotic | Very low | Yes | No | Fallback only |
| **Piper** | Good, natural | Low (~real-time on CPU) | Yes | Limited (finetune) | **Recommended** |
| Coqui TTS (XTTS v2) | Excellent | High (needs GPU for RT) | Yes | Yes (zero-shot) | Use when you want cloning + GPU |

- **Streaming generation**: never synthesize the whole reply. Split the LLM
  token stream into sentences (on `. ! ? \n` with a min length) and synthesize
  per sentence. First audio out ≈ time-to-first-sentence + Piper synth of one
  short sentence (~150–400 ms on Apple Silicon CPU).
- **Low-latency playback**: feed Piper's raw 22.05 kHz `int16` directly into a
  `sounddevice` output stream's ring buffer. Don't write WAV files.
- **Natural sound**: pick a good Piper voice (`en_US-lessac-medium` or
  `-hfc_female-medium`), add light SSML-like pause handling by chunking on
  punctuation, normalize numbers/dates before synth.
- **Voice cloning**: Piper can only *finetune* on a dataset (hours of audio) —
  not zero-shot. For "clone my voice from 10 s", use Coqui XTTS v2 or
  OpenVoice (GPU). Keep Piper as the default, expose TTS behind an interface so
  XTTS is a drop-in for users with a GPU.

---

## 6. Ollama Integration

- **Streaming**: `POST /api/chat` with `"stream": true`, read NDJSON lines,
  yield `message.content` deltas. Buffer into sentences before TTS.
- **Conversation memory**: send `messages: [system, ...history, user]`. History
  comes from STM (last N turns) + retrieved LTM/semantic snippets injected into
  the system message.
- **Prompt formatting**: let Ollama apply the model's chat template (use
  `/api/chat`, not raw `/api/generate`). Don't hand-format special tokens.
- **System prompt**: identity + "spoken, concise, no markdown" + tool policy +
  retrieved memory block. Keep < 400 tokens.
- **Context window**: set `options.num_ctx`. Manage by: (a) rolling STM window,
  (b) summarize older turns into one "conversation summary" message,
  (c) token-count with the model's tokenizer estimate and trim oldest first.
- **Tool/function calling**: pass `tools=[{type:function, function:{name,
  description, parameters(JSON schema)}}]`. If response has
  `message.tool_calls`, execute, append a `role:"tool"` message with the
  result, re-call. Bound iterations (`max_tool_iters=4`) to prevent loops.
- **Model switching**: keep a registry of model profiles (chat/coder/reasoner);
  `/model coder` swaps the active model name; use `keep_alive` so the previous
  model unloads and the new one warms. Optionally route by intent classifier.

---

## 7. SQLite Memory System (no vector DB)

### 7.1 Schema

```sql
-- conversations & turns (short-term + episodic source)
CREATE TABLE sessions (
  id INTEGER PRIMARY KEY, started_at REAL, ended_at REAL, summary TEXT
);
CREATE TABLE turns (
  id INTEGER PRIMARY KEY, session_id INTEGER, role TEXT,         -- user|assistant|tool
  content TEXT, ts REAL, tokens INTEGER, interrupted INTEGER DEFAULT 0,
  FOREIGN KEY(session_id) REFERENCES sessions(id)
);
CREATE INDEX idx_turns_session ON turns(session_id, ts);

-- long-term durable facts / preferences
CREATE TABLE facts (
  id INTEGER PRIMARY KEY, key TEXT UNIQUE, value TEXT,
  source TEXT, confidence REAL, updated_at REAL
);

-- semantic memory: chunked text + embedding blob
CREATE TABLE memories (
  id INTEGER PRIMARY KEY,
  kind TEXT,                      -- note|summary|fact|doc
  text TEXT NOT NULL,
  embedding BLOB NOT NULL,        -- float32 little-endian, dim fixed
  dim INTEGER NOT NULL,
  norm REAL NOT NULL,             -- precomputed L2 norm for cosine
  created_at REAL,
  meta TEXT                       -- JSON
);
CREATE INDEX idx_memories_kind ON memories(kind);

-- FTS5 keyword index for hybrid retrieval (pure SQLite, no extension dl)
CREATE VIRTUAL TABLE memories_fts USING fts5(text, content='memories', content_rowid='id');
```

PRAGMAs (set once per connection): `journal_mode=WAL`, `synchronous=NORMAL`,
`busy_timeout=5000`, `foreign_keys=ON`, `cache_size=-20000`.

### 7.2 Embeddings inside SQLite

- Generate with Ollama `POST /api/embeddings` (`nomic-embed-text`, 768-dim).
- Store as a **BLOB**: `np.asarray(vec, np.float32).tobytes()`. Also store
  `dim` and precomputed `norm` so cosine = `dot / (norm_q * norm_d)`.
- Read back: `np.frombuffer(blob, np.float32)`.

### 7.3 Vector similarity search — three pure-SQLite options

1. **Brute force in Python (default, simplest, scales to ~50–100k rows)**:
   `SELECT id,text,embedding,norm FROM memories`; load into one big NumPy matrix
   (cache it, invalidate on insert); `scores = (M @ q) / (norms * |q|)`; argpartition
   top-k. ≈ 5–15 ms for 50k × 768. This is the recommended path.
2. **SQLite scalar UDF**: register `conn.create_function("cosine", 2, fn)` and
   `SELECT id, cosine(embedding, :q) AS s ... ORDER BY s DESC LIMIT k`. Simple,
   no Python matrix, but ~2–4× slower than vectorized NumPy.
3. **`sqlite-vec` extension** (still "just SQLite" — a loadable C extension, no
   server, no separate DB): `vec0` virtual table with real ANN. Use only if you
   outgrow brute force (>200k vectors). `conn.load_extension("vec0")`.

Hybrid retrieval (best quality): run FTS5 keyword search + vector search,
merge with Reciprocal Rank Fusion, take top-k. Cheap and robust.

### 7.4 Summarization, pruning, retrieval

- **Summarization**: when a session ends or STM exceeds `max_turns`, send the
  oldest turns to the LLM with a "summarize into durable notes + facts" prompt;
  store the summary in `sessions.summary` and any extracted facts in `facts`;
  embed the summary into `memories` (kind=`summary`). Drop the raw old turns
  from the prompt window (keep in DB for audit).
- **Pruning**: TTL/scoring — periodic job deletes low-confidence facts,
  duplicate memories (cosine > 0.95 → keep newest/highest-confidence), and
  raw turns older than `retention_days` (keep summaries).
- **Retrieval per turn**: embed the user utterance → hybrid top-k from
  `memories` + all `facts` (small) + last N `turns` → assemble a bounded
  "MEMORY" block in the system prompt (token-budgeted, dedup, recency-weighted).

### 7.5 Locking

Single SQLite writer. Use WAL (concurrent readers + 1 writer). Route **all**
writes through one executor/thread (a write queue) to avoid
`database is locked`. Reads can use separate read-only connections.

---

## 8. Tool / Action System

Registry of decorated functions, each with a JSON schema and a **permission
tier**:

| Tier | Examples | Policy |
|---|---|---|
| `safe` (read-only) | get_time, search_files, read_file, web_search | Auto-run |
| `confirm` | open_app, run_shell, control_music, http_post | Voice/UI confirmation required |
| `deny` | rm -rf, format, write outside workspace, sudo | Blocked, never exposed to model |

Libraries by task:
- Open apps / desktop automation: macOS `open -a`, AppleScript via `osascript`;
  cross-platform `pyautogui` for clicks/keys (fragile — last resort).
- Browser: **Playwright** (headed/headless, robust, auto-wait) over Selenium.
- Files/search: `pathlib` + `ripgrep` subprocess (fast), or `os.walk` + fnmatch.
- Shell: `subprocess.run` with `shell=False`, arg list, `timeout`, restricted
  `cwd`, scrubbed `env`, no network unless tool says so.
- Music: macOS `osascript` to Music app / Spotify; or `mpv` IPC.
- APIs: `httpx` with allowlisted domains.

Security boundaries: allowlist (not denylist) of executables and paths; every
tool runs with a `cwd` confined to a workspace dir; path traversal rejected;
shell never uses `shell=True`; destructive verbs require explicit confirm; log
every tool invocation with args + result hash; resource limits
(`timeout`, output size cap). Optionally run tools in a subprocess with
`resource.setrlimit` / a container for stronger isolation.

---

## 9. Wake Word System

| Engine | License | CPU | Accuracy | Custom words |
|---|---|---|---|---|
| **openWakeWord** | Apache-2.0, free | Low (~2% one core) | Good | Train your own free |
| Porcupine (Picovoice) | Free tier w/ key, paid | Very low | Excellent | Console-built |

- **Always-listening architecture**: wake-word runs on the same 16 kHz mic
  ring buffer in the `IDLE` state only; on detection → `LISTENING`, hand frames
  to VAD/STT; on `tts_done`/timeout → back to `IDLE` (re-arm). This keeps STT
  off until needed (CPU + privacy).
- **Low CPU**: openWakeWord uses small ONNX models on 80 ms windows; keep it
  the only thing running in IDLE. Don't run Whisper in IDLE.
- **Fallback push-to-talk**: a hotkey (or UI button / WebSocket message) that
  directly forces `LISTENING`, bypassing wake word — essential for noisy envs
  and for the headless server mode. Always ship PTT even if wake word works.
- Recommendation: default **openWakeWord** ("hey jarvis" pretrained model
  ships with it); offer Porcupine as an opt-in for best far-field accuracy.

---

## 10. Real-Time Audio Pipeline

```
[mic cb thread] → ring → [vad task] → [stt executor] ──text──┐
                                                              ▼
                                              [orchestrator: build prompt]
                                                              ▼
                                          [ollama async stream] ──tokens──►
                                          sentence splitter ──sentence──►
                                          asyncio.Queue(maxsize=4)
                                                              ▼
                                          [piper executor] ──pcm chunk──►
                                          asyncio.Queue(maxsize=8)
                                                              ▼
                                          [player out-stream thread]
```

Key points:
- **Bounded queues** create natural backpressure; `maxsize` small so a cancelled
  turn discards little wasted work.
- **Audio chunking**: mic 20 ms; STT operates on VAD-segmented utterances /
  400 ms partials; TTS per sentence; player on 20–40 ms output blocks.
- **Cancellation**: one `current_turn_task`. Barge-in/`/stop` ⇒ cancel task,
  drain both queues, `player.stop()`, close Ollama response. Use
  `asyncio.CancelledError` propagation; ensure executors check a
  `threading.Event` between chunks so in-flight Whisper/Piper bail early.
- **WebSocket**: bidirectional — browser can stream mic PCM up (Opus/PCM) and
  receive `{type: partial|final|token|state|audio}` events + base64 PCM for
  in-browser playback (alternative to local speaker).

Latency budget target (8B model, Apple Silicon, ~spoken sentence):
wake (instant) + endpoint silence 0.7 s + STT final ~0.2 s + LLM first token
~0.5 s + first-sentence Piper ~0.25 s ≈ **~1.0–1.3 s to first audio**, then
continuous.

---

## 11. UI Options

| Option | Effort | Use |
|---|---|---|
| Terminal (Rich/Textual) | Low | Dev, headless box, fastest iteration |
| Web dashboard (FastAPI + WS + vanilla JS) | Low-med | **Recommended** — live transcript, waveform, controls, remote |
| React frontend | Med | Polished SPA, reuse the same WS API |
| Electron desktop | High | Native tray app, global hotkey, OS notifications |

The web dashboard streams events over one WebSocket: partial/final transcripts,
LLM tokens, assistant state (`IDLE/LISTENING/THINKING/SPEAKING`), tool calls.
Voice visualization: Web Audio API `AnalyserNode` on mic + a state ring.
Recommendation: build the WebSocket API first; terminal and any frontend are
just clients of it.

---

## 12. Deployment Options

- **Local machine**: `python -m assistant.main` (CLI) or `uvicorn server.app`.
  Ollama runs as its own service (`ollama serve`).
- **Docker**: containerize the app; mount the SQLite volume; reach Ollama on
  the host (`host.docker.internal`) — audio devices don't pass cleanly into
  containers on macOS, so on Mac run the app natively and only containerize for
  Linux headless/server (mic via PulseAudio socket or web mic).
- **Linux service / daemon**: `systemd` unit (`Restart=always`,
  `After=network.target ollama.service`), or `launchd` plist on macOS for
  start-on-boot.
- **Start on boot**: macOS `launchd` LaunchAgent; Linux `systemd --user`.
- **GPU acceleration**: NVIDIA → CUDA for faster-whisper (`device="cuda"`,
  `compute_type="float16"`) and CUDA for Ollama; Apple Silicon → Ollama uses
  Metal automatically, faster-whisper stays CPU int8 (still fast).
- **Cross-platform**: audio backend differs (CoreAudio/WASAPI/ALSA via
  PortAudio — `sounddevice` abstracts it); open-app/tooling is OS-specific
  (guard with `platform.system()`); paths via `pathlib`.

---

## 13. Performance Optimization

- **Quantized GGUF**: Ollama models are GGUF; `Q4_K_M` is the quality/size
  sweet spot, `Q5_K_M` if RAM allows, `Q8`/`fp16` only on big GPUs.
- **Keep models warm**: `keep_alive: -1` for the LLM; preload Whisper + Piper
  at startup (do a dummy inference to JIT/warm caches).
- **CPU vs GPU**: LLM benefits most from GPU/Metal; Whisper base/small is fine
  on CPU int8; Piper is real-time on CPU. Spend VRAM on the LLM first.
- **RAM optimization**: smallest `num_ctx` that holds your memory window;
  smaller STT model; one shared Whisper/Piper instance; stream everything
  (never buffer whole audio/responses).
- **Latency bottlenecks** (in order): endpoint silence timeout (tune
  `endpoint_ms`), LLM first-token (smaller model / smaller ctx / warm),
  first-sentence TTS (shorter first sentence — prompt the model to start with a
  short sentence), STT final decode (single beam / distil model).
- **Profiling**: per-stage timestamps on every event (`t_wake, t_speech_end,
  t_stt, t_first_token, t_first_audio`), log a latency breakdown each turn;
  `py-spy` for hot Python, `ollama ps` for model residency, Activity
  Monitor/`asitop` for Metal/CPU.
- **Batching**: not applicable to single-user voice (latency > throughput);
  only matters if you serve multiple sessions.

---

## 14. Security & Privacy

- **Local-only**: no telemetry, no cloud STT/TTS/LLM; bind server to
  `127.0.0.1`; outbound network only for explicitly-allowlisted tool domains.
- **Permissions**: the tool tiers in §8; model never sees `deny` tools;
  `confirm` tools require an out-of-band yes (spoken "confirm" or UI click).
- **Sandboxing**: subprocess with no shell, restricted cwd/env, rlimits,
  timeouts; consider a dedicated low-priv user or container for tool execution.
- **Preventing dangerous execution**: denylist of patterns
  (`rm -rf`, `mkfs`, `:(){...}`, `dd`, `sudo`, `curl|sh`), path-traversal
  rejection, write confinement to a workspace dir, dry-run mode.
- **Secure storage**: SQLite file `chmod 600`, in an app-data dir; optionally
  encrypt with SQLCipher; redact secrets from logs; configurable
  `retention_days` and a "wipe memory" command; never log raw audio.

---

## 15. Development Roadmap

| Phase | Goal | Features | Complexity | Depends on |
|---|---|---|---|---|
| **1 — MVP** | Prove the loop | PTT → Whisper → Ollama → Piper, CLI, SQLite turns table, no streaming | Low (1–2 days) | Ollama, models pulled |
| **2 — Real-time** | Conversational feel | Mic VAD, streaming STT partials, streaming LLM→sentence→TTS, barge-in, wake word, WS UI | Medium (1–2 wks) | Phase 1 |
| **3 — Smart memory** | Remembers you | STM window, summarization, facts extraction, embeddings + SQLite hybrid retrieval, pruning | Medium (1 wk) | Phase 1; embed model |
| **4 — Autonomous agent** | Does things | Tool registry, permission tiers, multi-step tool loop, browser/files/shell tools, confirmations | Medium-High (2 wks) | Phase 2; sandbox |
| **5 — Multi-modal** | Sees & more | Screen/vision (llava/qwen2.5-vl), camera, document ingest into memory, voice cloning (XTTS), multi-user profiles | High (ongoing) | Phases 2–4; GPU recommended |

Ship Phase 1 end-to-end before optimizing anything.

---

## 16. Code Examples

Production-quality starter implementations ship in this repo — see:

- Mic streaming + ring buffer: [mic_stream.py](assistant/audio/mic_stream.py)
- VAD endpointing: [vad.py](assistant/audio/vad.py)
- faster-whisper: [whisper_stt.py](assistant/stt/whisper_stt.py)
- Ollama streaming + tool loop: [ollama_client.py](assistant/llm/ollama_client.py)
- Piper streaming playback: [piper_tts.py](assistant/tts/piper_tts.py) + [player.py](assistant/audio/player.py)
- Async orchestration / interruption: [orchestrator.py](assistant/orchestrator.py)
- Tool calling registry: [registry.py](assistant/tools/registry.py)
- SQLite memory + vector search: [vectors.py](assistant/memory/vectors.py), [store.py](assistant/memory/store.py)

Inline reference for the trickiest two:

**SQLite cosine search (vectorized, cached matrix):**
```python
import numpy as np, sqlite3
def search(conn, qvec, k=5):
    q = np.asarray(qvec, np.float32); qn = np.linalg.norm(q) + 1e-9
    rows = conn.execute("SELECT id,text,embedding,norm FROM memories").fetchall()
    if not rows: return []
    M = np.frombuffer(b"".join(r[2] for r in rows), np.float32).reshape(len(rows), -1)
    norms = np.array([r[3] for r in rows], np.float32)
    scores = (M @ q) / (norms * qn)
    top = np.argpartition(-scores, min(k, len(rows)-1))[:k]
    top = top[np.argsort(-scores[top])]
    return [(rows[i][0], rows[i][1], float(scores[i])) for i in top]
```

**Ollama streaming sentence splitter (drives TTS):**
```python
import re
_SENT = re.compile(r'(.+?[.!?])(\s|$)', re.S)
async def sentences(token_stream):
    buf = ""
    async for tok in token_stream:
        buf += tok
        while (m := _SENT.match(buf)):
            yield m.group(1).strip(); buf = buf[m.end():]
    if buf.strip(): yield buf.strip()
```

---

## 17. Common Pitfalls

- **Audio latency**: doing inference in the PortAudio callback (forbidden — only
  memcpy); large `blocksize`; buffering whole TTS before playing; OS audio
  buffer too big. Fix: small blocks, sentence streaming, dedicated player ring.
- **Threading**: blocking call in a coroutine freezes the whole loop; sharing a
  non-thread-safe Whisper/SQLite across threads. Fix: executors + serialize.
- **SQLite "database is locked"**: multiple writers. Fix: WAL +
  single write queue + `busy_timeout`.
- **Hallucinations / wrong tools**: model invents tool args or answers. Fix:
  strict JSON schema, validate args, bounded tool iters, low temp, "say I don't
  know" instruction, ground answers in retrieved memory.
- **Memory explosion**: every turn embedded and kept → DB + prompt bloat. Fix:
  summarize + prune + dedup + token-budgeted retrieval.
- **Context overflow**: history exceeds `num_ctx` → silent truncation/garbage.
  Fix: token-count, roll + summarize, cap `num_predict`.
- **Race conditions**: barge-in while writing memory; two turns overlapping.
  Fix: single `current_turn_task`, FSM guards, cancel-then-cleanup ordering.
- **Streaming bugs**: splitting sentences mid-number/abbreviation ("Dr."),
  emitting empty TTS chunks, not flushing the tail buffer. Fix: min sentence
  length, abbreviation guard, flush on stream end.
- **Self-interruption (echo)**: assistant hears its own speaker → barge-in
  loop. Fix: VAD debounce, energy gating vs playback buffer, recommend headset,
  or AEC (e.g. `speexdsp`/WebRTC APM) for open-mic.

---

## 18. Final Recommended Stacks

**Low-end (8 GB RAM, CPU only / Pi-class):**
- LLM `llama3.2:3b` Q4_K_M · STT `faster-whisper base.en` int8 · TTS Piper
  `en_US-lessac-low` · embed `nomic-embed-text` · wake openWakeWord · memory
  SQLite brute-force · `num_ctx=2048`, PTT preferred over always-on.

**Mid-range (16–32 GB, Apple Silicon / mid GPU) — the target here:**
- LLM `llama3.1:8b` or `qwen2.5:7b` Q4_K_M (`keep_alive=-1`) · STT
  `faster-whisper small.en` int8 · TTS Piper `en_US-lessac-medium` · embed
  `nomic-embed-text` · wake openWakeWord · SQLite WAL brute-force + FTS5 hybrid
  · `num_ctx=4096` · full streaming + barge-in.

**Powerful GPU (24 GB+ VRAM):**
- LLM `qwen2.5:14b`/`llama3.1:70b` Q4–Q5 · STT `faster-whisper distil-large-v3`
  fp16 CUDA · TTS Coqui XTTS v2 (voice cloning) GPU · embed `mxbai-embed-large`
  · SQLite + `sqlite-vec` extension for >200k vectors · `num_ctx=8192`,
  reasoning model routing for hard intents.
