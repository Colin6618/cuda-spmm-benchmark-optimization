#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

make spmm_baseline spmm_opt

RESULT_DIR="$ROOT_DIR/results"
mkdir -p "$RESULT_DIR"
OUT_CSV="$RESULT_DIR/spmm_results.csv"
OUT_LOG="$RESULT_DIR/spmm_runs.log"

echo "impl,M,K,N,density,nnz,time_ms,gflops,max_err" > "$OUT_CSV"
: > "$OUT_LOG"

SEED=1234
WARMUP=5
ITERS=20

# Density sweep (fixed size)
DENSITIES=(0.001 0.005 0.01 0.05)
M=2048
K=2048
N=128
for density in "${DENSITIES[@]}"; do
    for impl in baseline opt; do
        BIN="./spmm_${impl}"
        echo "Running ${impl} M=${M} K=${K} N=${N} density=${density}" | tee -a "$OUT_LOG"
        RUN_OUT="$("$BIN" --m "$M" --k "$K" --n "$N" --density "$density" --seed "$SEED" --warmup "$WARMUP" --iters "$ITERS")"
        echo "$RUN_OUT" >> "$OUT_LOG"
        CSV_LINE="$(echo "$RUN_OUT" | awk -F',' '/^PERF_CSV,/ {print $2","$3","$4","$5","$6","$7","$8","$9","$10}')"
        if [[ -n "$CSV_LINE" ]]; then
            echo "$CSV_LINE" >> "$OUT_CSV"
        else
            echo "Missing PERF_CSV output for impl=${impl}, M=${M}, K=${K}, N=${N}, density=${density}" | tee -a "$OUT_LOG"
            exit 1
        fi
    done
done

# MNK sweep (two representative densities)
MNK_CONFIGS=("1024,1024,64" "2048,2048,128" "4096,4096,128")
MNK_DENSITIES=(0.01 0.05)
for cfg in "${MNK_CONFIGS[@]}"; do
    IFS=',' read -r M K N <<< "$cfg"
    for density in "${MNK_DENSITIES[@]}"; do
        for impl in baseline opt; do
            BIN="./spmm_${impl}"
            echo "Running ${impl} M=${M} K=${K} N=${N} density=${density}" | tee -a "$OUT_LOG"
            RUN_OUT="$("$BIN" --m "$M" --k "$K" --n "$N" --density "$density" --seed "$SEED" --warmup "$WARMUP" --iters "$ITERS")"
            echo "$RUN_OUT" >> "$OUT_LOG"
            CSV_LINE="$(echo "$RUN_OUT" | awk -F',' '/^PERF_CSV,/ {print $2","$3","$4","$5","$6","$7","$8","$9","$10}')"
            if [[ -n "$CSV_LINE" ]]; then
                echo "$CSV_LINE" >> "$OUT_CSV"
            else
                echo "Missing PERF_CSV output for impl=${impl}, M=${M}, K=${K}, N=${N}, density=${density}" | tee -a "$OUT_LOG"
                exit 1
            fi
        done
    done
done

echo "Wrote: $OUT_CSV"
echo "Logs:  $OUT_LOG"
