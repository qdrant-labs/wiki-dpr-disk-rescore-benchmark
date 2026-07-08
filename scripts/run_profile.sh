#!/usr/bin/env bash
# Run a named benchmark profile from configs/runs/<name>.env
# Usage: scripts/run_profile.sh qdrant_2vcpu8gb
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${1:?usage: scripts/run_profile.sh <profile_name>}"
ENV_FILE="$ROOT/configs/runs/${PROFILE}.env"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "unknown profile: $PROFILE (expected $ENV_FILE)" >&2
  exit 1
fi

if [[ -z "${QDRANT_URL:-}" ]]; then
  echo "QDRANT_URL must be set (see configs/.env.example)" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

cd "$ROOT"
mkdir -p "$OUT_DIR"
echo "[run_profile] profile=$PROFILE OUT_DIR=$OUT_DIR ASYNC_SCORER=$ASYNC_SCORER"
exec python3 benchmark.py
