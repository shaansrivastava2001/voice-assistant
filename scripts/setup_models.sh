#!/usr/bin/env bash
# Pull Ollama models + a Piper voice. Re-runnable.
set -euo pipefail

# Defaults match models already present on this machine — pull is idempotent.
LLM="${LLM_MODEL:-mistral:latest}"
EMBED="${EMBED_MODEL:-mxbai-embed-large}"
VOICE_DIR="${HOME}/.jarvis/voices"
VOICE="en_US-lessac-medium"
BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"

# Only pull if not already present locally (skips re-download).
# Tagless names (e.g. "mxbai-embed-large") match the "<name>:latest" tag
# that `ollama list` reports.
ensure_model() {
  local want="$1"
  case "$want" in *:*) ;; *) want="${want}:latest" ;; esac
  if ollama list | awk 'NR>1 {print $1}' | grep -qx "$want"; then
    echo ">> ${want} already present, skipping"
  else
    echo ">> ollama pull ${1}"; ollama pull "$1"
  fi
}
ensure_model "${LLM}"
ensure_model "${EMBED}"

mkdir -p "${VOICE_DIR}"
if [ ! -f "${VOICE_DIR}/${VOICE}.onnx" ]; then
  echo ">> downloading Piper voice ${VOICE}"
  curl -L "${BASE}/${VOICE}.onnx"      -o "${VOICE_DIR}/${VOICE}.onnx"
  curl -L "${BASE}/${VOICE}.onnx.json" -o "${VOICE_DIR}/${VOICE}.onnx.json"
fi
echo ">> done. Models ready."
