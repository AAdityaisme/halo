#!/usr/bin/env bash
# Halo Competition pre-flight: PASS/WARN/FAIL per check, non-zero exit on any FAIL. Safe to run any number of times.
# Usage: bash competition/preflight.sh [--final] [--ref BRANCH] [--writeup FILE] [--trajectories FILE.tar.gz]
# Reads ~/work/halo-or-fc/.env without printing it; writes its report under ~/work/halo-or-fc/preflight/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
env_file=${PREFLIGHT_ENV:-$HOME/work/halo-or-fc/.env}
if [ -f "$env_file" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$env_file" >/dev/null 2>&1
  set +a
fi
exec uv run --quiet --no-project --with pyyaml python -I "$here/preflight.py" --env-file "$env_file" "$@"
