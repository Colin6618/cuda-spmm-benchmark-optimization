
// spmm_baseline.cu — BASELINE CUDA KERNEL
#include <cassert>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <vector>

extern void generate_random_csr(int M, int K, double density,
                                std::vector<int> &row_ptr,
                                std::vector<int> &col_idx,
                                std::vector<float> &vals, unsigned seed);

extern void spmm_cpu(int M, int K, int N, const std::vector<int> &row_ptr,
                     const std::vector<int> &col_idx,
                     const std::vector<float> &vals,
                     const std::vector<float> &B, std::vector<float> &C);

extern float max_abs_err(const std::vector<float> &A,
                         const std::vector<float> &B);

using float_t = float;

/*
===============================================================
 BASELINE KERNEL — one thread processes one row of A
 Computes C[row, j] += value * B[k, j]
===============================================================
*/
__global__ void spmm_csr_row_kernel(int M, int N,
                                    const int *__restrict__ d_row_ptr,
                                    const int *__restrict__ d_col_idx,
                                    const float_t *__restrict__ d_vals,
                                    const float_t *__restrict__ d_B,
                                    float_t *__restrict__ d_C) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M)
    return;

  // C.assign((size_t)M*N, 0.0f);
  // for (int i=0;i<M;i++){
  //     for (int p = row_ptr[i]; p < row_ptr[i+1]; ++p){ // row_ptr[i+1] is
  //     length of vals.
  //         int k = col_idx[p];
  //         float_t v = vals[p];
  //         const float_t* Brow = &B[(size_t)k * N];
  //         float_t* Crow = &C[(size_t)i * N];
  //         for (int j=0;j<N;j++){
  //             Crow[j] += v * Brow[j];
  //         }
  //     }
  // }
  float_t *Crow = &d_C[(size_t)row * N];
  // Find nonzero range
  int start = d_row_ptr[row];
  int end = d_row_ptr[row + 1];
  // Loop over nonzeros in this row
  for (int p = start; p < end; ++p) {
    int k = d_col_idx[p];
    float_t v = d_vals[p];
    const float_t *Brow = &d_B[(size_t)k * N];
    for (int j = 0; j < N; ++j) {
      Crow[j] += v * Brow[j];
    }
  }
}

/*
===============================================================
 MAIN PROGRAM
===============================================================
*/
int main(int argc, char **argv) {
  int M = 512, K = 512, N = 64;
  double density = 0.01;
  unsigned seed = 1234;
  int warmup = 5;
  int iters = 20;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--m" && i + 1 < argc)
      M = std::atoi(argv[++i]);
    else if (arg == "--k" && i + 1 < argc)
      K = std::atoi(argv[++i]);
    else if (arg == "--n" && i + 1 < argc)
      N = std::atoi(argv[++i]);
    else if (arg == "--density" && i + 1 < argc)
      density = std::atof(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc)
      seed = (unsigned)std::strtoul(argv[++i], nullptr, 10);
    else if (arg == "--warmup" && i + 1 < argc)
      warmup = std::atoi(argv[++i]);
    else if (arg == "--iters" && i + 1 < argc)
      iters = std::atoi(argv[++i]);
  }

  std::vector<int> row_ptr, col_idx;
  std::vector<float> vals;
  generate_random_csr(M, K, density, row_ptr, col_idx, vals, seed);
  int nnz = row_ptr.back();
  std::cout << "nnz = " << nnz << "\n";

  // Create B
  std::vector<float> B((size_t)K * N);
  for (size_t i = 0; i < B.size(); i++)
    B[i] = float(rand()) / RAND_MAX;

  // CPU reference
  std::vector<float> C_ref;
  spmm_cpu(M, K, N, row_ptr, col_idx, vals, B, C_ref);

  // Copy to device
  int *d_row_ptr, *d_col_idx;
  float *d_vals, *d_B, *d_C;
  cudaMalloc(&d_row_ptr, (M + 1) * sizeof(int));
  cudaMalloc(&d_col_idx, nnz * sizeof(int));
  cudaMalloc(&d_vals, nnz * sizeof(float));
  cudaMalloc(&d_B, (size_t)K * N * sizeof(float));
  cudaMalloc(&d_C, (size_t)M * N * sizeof(float));

  cudaMemcpy(d_row_ptr, row_ptr.data(), (M + 1) * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_col_idx, col_idx.data(), nnz * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_vals, vals.data(), nnz * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B.data(), (size_t)K * N * sizeof(float),
             cudaMemcpyHostToDevice);

  int block = 256;
  int grid = (M + block - 1) / block;
  for (int i = 0; i < warmup; ++i) {
    cudaMemset(d_C, 0, (size_t)M * N * sizeof(float));
    spmm_csr_row_kernel<<<grid, block>>>(M, N, d_row_ptr, d_col_idx, d_vals,
                                         d_B, d_C);
  }
  cudaDeviceSynchronize();

  cudaEvent_t start_evt, stop_evt;
  cudaEventCreate(&start_evt);
  cudaEventCreate(&stop_evt);
  cudaEventRecord(start_evt);
  for (int i = 0; i < iters; ++i) {
    cudaMemset(d_C, 0, (size_t)M * N * sizeof(float));
    spmm_csr_row_kernel<<<grid, block>>>(M, N, d_row_ptr, d_col_idx, d_vals,
                                         d_B, d_C);
  }
  cudaEventRecord(stop_evt);
  cudaEventSynchronize(stop_evt);

  float total_ms = 0.0f;
  cudaEventElapsedTime(&total_ms, start_evt, stop_evt);
  float avg_ms = total_ms / (iters > 0 ? iters : 1);
  double gflops = (2.0 * (double)nnz * (double)N) / (avg_ms * 1.0e6);

  // Copy back
  std::vector<float> C((size_t)M * N);
  cudaMemcpy(C.data(), d_C, (size_t)M * N * sizeof(float),
             cudaMemcpyDeviceToHost);

  float err = max_abs_err(C_ref, C);
  std::cout << "Max error = " << err << "\n";
  std::cout << "time_ms = " << avg_ms << "\n";
  std::cout << "gflops = " << gflops << "\n";
  std::cout << "PERF_CSV,baseline," << M << "," << K << "," << N << ","
            << density << "," << nnz << "," << avg_ms << "," << gflops << ","
            << err << "\n";

  cudaEventDestroy(start_evt);
  cudaEventDestroy(stop_evt);

  cudaFree(d_row_ptr);
  cudaFree(d_col_idx);
  cudaFree(d_vals);
  cudaFree(d_B);
  cudaFree(d_C);
  return 0;
}
