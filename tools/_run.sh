#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python=.venv/Scripts/python.exe
[[ -x "$python" ]] || python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    echo "Run uv sync --locked in the repository root first." >&2
    exit 1
fi
module=$1
shift
exec "$python" -X utf8 -u -m "inkzi.$module" "$@"
