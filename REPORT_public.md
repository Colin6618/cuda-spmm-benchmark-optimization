# CUDA SpMM Benchmarking and Optimization — Public Report

## Project Scope
This report summarizes a CUDA Sparse Matrix × Dense Matrix (SpMM) optimization project with reproducible benchmarking and correctness validation.

- Baseline kernel: one thread computes one CSR row.
- Optimized kernel: one warp computes one CSR row, lanes split output columns.
- Correctness check: both GPU implementations are validated against CPU reference (`max_abs_err`).

## Implementation
- `spmm_ref.cpp`: CSR generation, CPU reference SpMM, error checking.
- `spmm_baseline.cu`: baseline CSR row kernel.
- `spmm_opt.cu`: warp-per-row optimized kernel.
- `run_experiments.sh`: automated benchmark sweeps.
- `plot_results.py`: plotting for latency/GFLOPS/speedup.

## Experimental Setup
- Warmup: `5`
- Timed iterations: `20`
- Random seed: `1234`

Workload sweeps:
1. Fixed shape + density sweep: `M=2048, K=2048, N=128`, density in `{0.001, 0.005, 0.01, 0.05}`
2. Shape sweep + two densities: `1024x1024x64`, `2048x2048x128`, `4096x4096x128`, density in `{0.01, 0.05}`

Metrics:
- Latency (`time_ms`)
- Throughput (`GFLOPS = 2 * nnz * N / time`)
- Speedup (`T_baseline / T_opt`)
- Numerical stability (`max_err`)

## Results Summary
Based on recorded runs in `results/spmm_results.csv`:

- Speedup range: **24.33x ~ 107.02x**
- Average speedup: **~63.43x**
- Maximum observed numerical error: **~7.63e-06**

Representative points:
- `2048x2048x128, density=0.001`: `24.33x`
- `2048x2048x128, density=0.05`: `~107x`
- `4096x4096x128, density=0.01`: `48.66x`
- `4096x4096x128, density=0.05`: `45.21x`

### Representative Benchmark Table

| MxKxN | Density | Baseline (ms) | Optimized (ms) | Speedup (x) | Max Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048x2048x128 | 0.001 | 0.2392 | 0.0098 | 24.33 | 4.77e-07 |
| 2048x2048x128 | 0.005 | 1.0491 | 0.0214 | 49.14 | 9.54e-07 |
| 2048x2048x128 | 0.010 | 2.0575 | 0.0314 | 65.45 | 1.43e-06 |
| 2048x2048x128 | 0.050 | 9.8739 | 0.0923 | 107.02 | 3.81e-06 |
| 1024x1024x64  | 0.010 | 0.4697 | 0.0115 | 40.96 | 9.54e-07 |
| 1024x1024x64  | 0.050 | 2.2363 | 0.0247 | 90.63 | 2.38e-06 |
| 4096x4096x128 | 0.010 | 3.6372 | 0.0748 | 48.66 | 1.91e-06 |
| 4096x4096x128 | 0.050 | 17.5012 | 0.3871 | 45.21 | 7.63e-06 |

Full benchmark rows are available in `results/spmm_results.csv`.

## Visual Results

![Figure 1. SpMM Runtime and Throughput vs Sparsity Density (M=K=2048, N=128)](results/plots/density_sweep.png)

**Figure 1. SpMM Runtime and Throughput vs Sparsity Density (M=K=2048, N=128)**

![Figure 2. SpMM Speedup Across Matrix Sizes and Densities (Baseline / Optimized)](results/plots/speedup_mnk_density.png)

**Figure 2. SpMM Speedup Across Matrix Sizes and Densities (Baseline / Optimized)**

![Figure 3. Grouped SpMM Speedup by Matrix Size with Density Breakdown](results/plots/speedup_grouped_mnk.png)

**Figure 3. Grouped SpMM Speedup by Matrix Size with Density Breakdown**

From Figure 2 and Figure 3:
- Optimization is consistently beneficial across all tested MNK shapes.
- Speedup remains high at larger matrix sizes, though the exact ratio varies by shape and density.
- This indicates the optimization is robust, not only tuned for one special configuration.

## Observations
- Runtime grows with density for both kernels.
- Warp-per-row optimization sustains significantly higher GFLOPS than baseline.
- Speedup generally improves at denser settings where each sparse row has more arithmetic work.
- Benefits remain robust across tested matrix sizes and densities.
