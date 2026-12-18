#!/usr/bin/env bash
source "$(dirname "$0")/environment.sh"
exec "$RAPS_PYTHON" -m raps.cli "$@"
