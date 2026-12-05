#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
exec "$PYTHON" -c 'import runpy; runpy.run_path("src/benchmark_lattice_efficiency.py", run_name="__main__")'
