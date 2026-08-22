#!/bin/bash
# infra/scripts/start.sh — container entrypoint for the backend image.
# Owner: ACCT-02 (DevOps). Task 9.
#
# Two deployment modes, selected by OLLAMA_BASE_URL:
#   embedded  (Fly.io single machine):  http://localhost:11434
#       -> starts `ollama serve` inside this container, applies the watchdog,
#          pulls models on first boot (models persist on the Fly volume).
#   sidecar   (docker-compose):         http://ollama:11434
#       -> only waits for the remote Ollama service and its models.
#
# After Ollama is ready, execs uvicorn (PID 1 becomes the API server).

set -euo pipefail

PORT="${PORT:-8000}"
LOG_LEVEL="${LOG_LEVEL:-info}"
# Worker count is platform-driven (fly.toml sets WEB_CONCURRENCY). Default 1:
# SSE + per-loop semaphores assume a single event loop per machine.
WEB_CONCURRENCY="${WEB_CONCURRENCY:-1}"
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
EMBED_MODEL="${OLLAMA_EMBED_MODEL:-nomic-embed-text}"
GEN_MODEL="${OLLAMA_GEN_MODEL:-llama3.2:3b}"

log() { echo "[start.sh] $*"; }

# ── Embedded mode: launch local Ollama + watchdog ────────────────────────────
OLLAMA_PID=""

start_watchdog() {
    # Restarts Ollama if it crashes (NFR-4.1 — recovery within 30s).
    while true; do
        if ! kill -0 "${OLLAMA_PID}" 2>/dev/null; then
            log "WARNING: Ollama crashed — restarting"
            ollama serve &
            OLLAMA_PID=$!
            sleep 5
        fi
        sleep 10
    done
}

case "${OLLAMA_BASE_URL}" in
    *localhost*|*127.0.0.1*)
        log "embedded Ollama mode — starting ollama serve"
        ollama serve &
        OLLAMA_PID=$!
        log "Ollama started (PID ${OLLAMA_PID})"
        start_watchdog &
        ;;
    *)
        log "sidecar Ollama mode — using ${OLLAMA_BASE_URL}"
        ;;
esac

# ── Wait for Ollama API readiness (max ~90s) ─────────────────────────────────
ATTEMPTS=0
until curl -sf "${OLLAMA_BASE_URL}/api/tags" > /dev/null 2>&1; do
    ATTEMPTS=$((ATTEMPTS + 1))
    if [ "${ATTEMPTS}" -ge 30 ]; then
        # Do not fail boot: /readyz reports ollama=pending and Fly/compose
        # keep probing. A slow first-pull must not kill the container.
        log "WARNING: Ollama not ready after 90s — continuing, /readyz will report pending"
        break
    fi
    sleep 3
done

# ── Pull models if not already present (first boot only) ─────────────────────
# Pull via the Ollama HTTP API so this script also works against a remote
# sidecar host. `grep` without `-q` reads to EOF to avoid SIGPIPE on curl
# under `set -o pipefail`.
if curl -sf "${OLLAMA_BASE_URL}/api/tags" > /dev/null 2>&1; then
    if ! curl -sf "${OLLAMA_BASE_URL}/api/tags" | grep "${EMBED_MODEL}" > /dev/null; then
        log "Pulling ${EMBED_MODEL} (first boot)..."
        curl -sf "${OLLAMA_BASE_URL}/api/pull" -d "{\"name\": \"${EMBED_MODEL}\"}" || \
            log "WARNING: pull of ${EMBED_MODEL} failed — /readyz stays pending"
    fi
    if ! curl -sf "${OLLAMA_BASE_URL}/api/tags" | grep "${GEN_MODEL}" > /dev/null; then
        log "Pulling ${GEN_MODEL} (first boot)..."
        curl -sf "${OLLAMA_BASE_URL}/api/pull" -d "{\"name\": \"${GEN_MODEL}\"}" || \
            log "WARNING: pull of ${GEN_MODEL} failed — /readyz stays pending"
    fi
    log "Ollama models ready"
fi

# ── Start the API server ─────────────────────────────────────────────────────
# Stateless app — horizontal scaling happens at the platform level
# (Fly min_machines_running / compose replicas). SSE streams require
# keep-alive longer than the default 5s.
log "starting uvicorn on :${PORT} (workers: ${WEB_CONCURRENCY})"
exec uvicorn app.main:app \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --workers "${WEB_CONCURRENCY}" \
    --timeout-keep-alive 75 \
    --log-level "${LOG_LEVEL}" \
    --access-log \
    --no-use-colors
