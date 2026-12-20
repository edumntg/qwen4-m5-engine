#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for Qwen4-35B-A3B on Apple M5 + optional Docker observability stack.
#
# Usage:
#   ./scripts/run.sh                      # Native M5 Metal 4 server (Fast+Smart + OpenCode API + live logs)
#   ./scripts/run.sh --observability      # Also starts Docker OTel Collector + Prometheus + Grafana
#   ./scripts/run.sh --lossless           # Strict 100% lossless greedy mode
#   ./scripts/run.sh --observability -m models

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OBS=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--observability" || "$arg" == "--otel" || "$arg" == "--metrics" ]]; then
    OBS=1
  else
    EXTRA_ARGS+=("$arg")
  fi
done

if [[ ! -x "./build/qwen4_m5" ]]; then
  echo "[run] Building qwen4_m5..."
  make all
fi

cleanup() {
  if [[ "$OBS" -eq 1 ]]; then
    echo ""
    echo "[run] Stopping Docker observability stack..."
    docker compose --profile observability down >/dev/null 2>&1 || true
  fi
}

if [[ "$OBS" -eq 1 ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    echo "[run] ERROR: docker not found in PATH. Install Docker Desktop / OrbStack / Colima to use --observability." >&2
    exit 1
  fi
  echo "[run] Starting Docker observability stack (OTel Collector + Prometheus + Grafana)..."
  docker compose --profile observability up -d
  trap cleanup EXIT INT TERM
  export Q4_BIND_HOST="0.0.0.0"
  echo "[run] Grafana:    http://127.0.0.1:3000  (admin / admin)"
  echo "[run] Prometheus: http://127.0.0.1:9090"
  echo "[run] OTel OTLP:  127.0.0.1:4317 (gRPC) / 4318 (HTTP)"
fi

echo "[run] Starting native Apple M5 Metal 4 server..."
./build/qwen4_m5 --serve --port 8080 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
