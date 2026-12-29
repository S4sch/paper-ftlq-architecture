#!/usr/bin/env bash
set -euo pipefail
FTLQ_DIR="${FTLQ_DIR:-/home/deck/.gemini/antigravity/scratch/ftlq}"
cd "$FTLQ_DIR"

echo "=== 1. Build FTLQ with FTLC ==="
./build.sh ftlc

echo "=== 2. Run 6 verified accuracy & open-source issue examples ==="
python3 tests/verify_all.py

echo "=== 3. 32-qubit --bfp32 --numa-split warm benchmark (13-digit P1) ==="
./build/ftlq driven 32 --bfp32 --numa-split --repeats 2

echo "=== 4. 32-qubit FTLC AOT circuit specialization ==="
./build/ftlq spec-driven 32 /tmp/ftlq_spec32 --bfp16 --repeats 2
rm -f /tmp/ftlq_spec32 /tmp/ftlq_spec32.gen.cpp

echo "=== 5. Optional: 36-qubit dense run (requires >=280 GiB free RAM) ==="
echo "Run manually: ./build/ftlq driven 36 --bfp16 --numa-split --min-free-gib 150"
