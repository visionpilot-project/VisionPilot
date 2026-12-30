#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/ufldv2:$PYTHONPATH"

cd "$PROJECT_ROOT"

python simulation/beamng.py
