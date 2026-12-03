#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
PYTHONDONTWRITEBYTECODE=1 "${PYTHON:-python3}" -m unittest discover -s "$repo_root/tests" "$@"
