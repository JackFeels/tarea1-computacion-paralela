
# Tarea 1 - Introducción a la Computación Paralela

Proyecto base en C++/OpenMP para comparar multiplicación de matrices densas cuadradas:
- clásica secuencial
- por bloques secuencial
- Strassen secuencial
- por bloques paralela (OpenMP)
- Strassen paralelo (OpenMP tasks)
- híbrida: Strassen + base por bloques

## Compilación
```bash
make
```

## Ejemplos rápidos
```bash
./matmul_bench --algo classic --n 512 --reps 3 --verify
./matmul_bench --algo blocked --n 512 --block 64 --reps 3 --verify
./matmul_bench --algo strassen --n 512 --cutoff 128 --reps 3 --verify

./matmul_bench --algo blocked_omp --n 512 --block 64 --threads 4 --reps 3 --verify
./matmul_bench --algo strassen_omp --n 512 --cutoff 128 --threads 4 --max-par-depth 2 --reps 3 --verify
./matmul_bench --algo hybrid --n 512 --block 64 --cutoff 128 --threads 4 --max-par-depth 2 --reps 3 --verify
```

## Salida
El programa imprime:
- algoritmo
- n
- repeticiones
- parámetros
- promedio, mínimo y máximo en ms
- error máximo absoluto respecto a la clásica, si se usa `--verify`

## CSV
```bash
./matmul_bench --algo blocked --n 1024 --block 64 --reps 5 --verify --csv resultados.csv
```

## Profiling con perf
```bash
perf stat ./matmul_bench --algo classic --n 1024 --reps 1
perf stat -e cycles,instructions,cache-references,cache-misses ./matmul_bench --algo blocked --n 1024 --block 64 --reps 1
```

## Scripts
- `scripts/run_benchmarks.sh`: corre varios experimentos y genera `results.csv`
- `scripts/profile.sh`: corre `perf stat` para algunas variantes
