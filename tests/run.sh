#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
test_root="$(mktemp -d)"
trap 'rm -rf "$test_root"' EXIT

# Recreate the paths expected by the original tests in a temporary directory.
workspace="$test_root/fixed_key_watermarks/workspace_final"
mkdir -p "$workspace" "$test_root/pilots/colab_pilot" "$test_root/tests"
ln -s "$repo_root/experiment" "$workspace/runpod"
ln -s "$repo_root/experiment" "$workspace/notebooks"
cp "$repo_root/tests/fixtures/2_gpu_pilot.py" "$test_root/pilots/colab_pilot/"
cp "$repo_root/tests/test_final_project.py" "$test_root/tests/"

PYTHONDONTWRITEBYTECODE=1 "${PYTHON:-python3}" -m unittest discover -s "$test_root/tests" "$@"
