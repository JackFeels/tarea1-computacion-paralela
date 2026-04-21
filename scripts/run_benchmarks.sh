#!/usr/bin/env bash
set -euo pipefail

if [[ ! -x ./matmul_bench ]]; then
  echo "Compilando..."
  make
fi

OUT="results.csv"
rm -f "$OUT"

# Secuenciales
for n in 256 512 1024 2048; do
  ./matmul_bench --algo classic --n "$n" --reps 3 --verify --csv "$OUT"
  for b in 16 32 64 128; do
    ./matmul_bench --algo blocked --n "$n" --block "$b" --reps 3 --verify --csv "$OUT"
  done
  for c in 32 64 128 256; do
    ./matmul_bench --algo strassen --n "$n" --cutoff "$c" --reps 3 --verify --csv "$OUT"
  done
done

# Paralelas
for n in 512 1024 2048; do
  for p in 1 2 4 8; do
    ./matmul_bench --algo blocked_omp --n "$n" --block 64 --threads "$p" --reps 3 --verify --csv "$OUT"
    ./matmul_bench --algo strassen_omp --n "$n" --cutoff 128 --threads "$p" --max-par-depth 2 --reps 3 --verify --csv "$OUT"
    ./matmul_bench --algo hybrid --n "$n" --block 64 --cutoff 128 --threads "$p" --max-par-depth 2 --reps 3 --verify --csv "$OUT"
  done
done

echo "Resultados guardados en $OUT"
