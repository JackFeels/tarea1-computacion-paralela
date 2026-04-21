#!/usr/bin/env bash
set -euo pipefail

N="${1:-1024}"
P="${2:-4}"
B="${3:-64}"
C="${4:-128}"

if [[ ! -x ./matmul_bench ]]; then
  echo "Compilando..."
  make
fi

echo "== classic =="
perf stat -e cycles,instructions,cache-references,cache-misses \
  ./matmul_bench --algo classic --n "$N" --reps 1

echo
echo "== blocked =="
perf stat -e cycles,instructions,cache-references,cache-misses \
  ./matmul_bench --algo blocked --n "$N" --block "$B" --reps 1

echo
echo "== blocked_omp =="
perf stat -e cycles,instructions,cache-references,cache-misses \
  ./matmul_bench --algo blocked_omp --n "$N" --block "$B" --threads "$P" --reps 1

echo
echo "== hybrid =="
perf stat -e cycles,instructions,cache-references,cache-misses \
  ./matmul_bench --algo hybrid --n "$N" --block "$B" --cutoff "$C" --threads "$P" --max-par-depth 2 --reps 1
