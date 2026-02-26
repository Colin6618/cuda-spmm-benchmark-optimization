# CUDA SpMM Benchmarking and Optimization

This project benchmarks and optimizes Sparse Matrix × Dense Matrix (SpMM) on NVIDIA GPUs.
It includes a baseline CSR kernel, a warp-per-row optimized kernel, an automated benchmark script,
and reproducible performance evaluation.

## Project Report

- [Public project report](REPORT_public.md)

## Repository Structure

- `spmm_ref.cpp`: CPU reference implementation and result checking utilities.
- `spmm_baseline.cu`: baseline CUDA CSR SpMM kernel (one thread per sparse row).
- `spmm_opt.cu`: optimized CUDA CSR SpMM kernel (warp-per-row mapping).
- `run_experiments.sh`: reproducible benchmark sweep across sparsity and matrix sizes.
- `results/spmm_results.csv`: sample benchmark output.
- `results/plots/*.png`: generated plots from sample data.
- `REPORT_public.md`: project report with summarized results and figures.

## Build

Requirements:

- CUDA Toolkit (`nvcc` in `PATH`)
- Python 3 (and matplotlib for plotting)

Compile binaries:

```bash
make
```

- Adjust the compilation parameters based on your NVIDIA device.

## Run Benchmarks

```bash
./run_experiments.sh
```

This generates:

- `results/spmm_results.csv`
- `results/spmm_runs.log`

## Method Overview

- **Baseline kernel**: one thread computes one sparse row of `A`.
- **Optimized kernel**: one warp computes one sparse row; lanes cooperatively process output columns.
- **Validation**: both CUDA kernels are compared against the CPU reference with max absolute error.

## Notes

- Sample results and figures are included for quick inspection.

