
// spmm_opt.cu — OPTIMIZED CUDA KERNEL

#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <string>
#include <vector>
using float_t = float;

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

/*
=================================================================
 OPTIMIZED KERNEL
 Warp processes one row, each thread handles j = lane, lane+32, ...
=================================================================
*/
__global__ void spmm_csr_warp_kernel(int M, int N,
                                     const int *__restrict__ d_row_ptr,
                                     const int *__restrict__ d_col_idx,
                                     const float_t *__restrict__ d_vals,
                                     const float_t *__restrict__ d_B,
                                     float_t *__restrict__ d_C) {
  int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  int warp = global_tid / 32;
  int lane = threadIdx.x % 32;

  if (warp >= M)
    return;
  int row = warp;

  int start = d_row_ptr[row];
  int end = d_row_ptr[row + 1];
  // Loop over columns j assigned to this lane
  for (int j = lane; j < N; j += 32) {

    float_t sum = 0.0f;

    for (int p = start; p < end; ++p) {
      int k = d_col_idx[p];
      float_t v = d_vals[p];
      sum += v * d_B[(size_t)k * N + j];
    }

    d_C[(size_t)row * N + j] = sum;
  }
}

/*
===========================================================
 MAIN DRIVER
===========================================================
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
  std::cout << "Optimized SpMM: M=" << M << " K=" << K << " N=" << N
            << " nnz=" << nnz << "\n";

  std::vector<float> B((size_t)K * N);
  for (size_t i = 0; i < B.size(); i++)
    B[i] = float(rand()) / RAND_MAX;

  std::vector<float> C_ref;
  spmm_cpu(M, K, N, row_ptr, col_idx, vals, B, C_ref);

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
  long long total_threads_needed = (long long)M * 32;
  int grid = (int)((total_threads_needed + block - 1) / block);
  std::cout << "Launching kernel with grid=" << grid << ", block=" << block
            << "\n";

  for (int i = 0; i < warmup; ++i) {
    cudaMemset(d_C, 0, (size_t)M * N * sizeof(float));
    spmm_csr_warp_kernel<<<grid, block>>>(M, N, d_row_ptr, d_col_idx, d_vals,
                                          d_B, d_C);
  }
  cudaDeviceSynchronize();

  cudaEvent_t start_evt, stop_evt;
  cudaEventCreate(&start_evt);
  cudaEventCreate(&stop_evt);
  cudaEventRecord(start_evt);
  for (int i = 0; i < iters; ++i) {
    cudaMemset(d_C, 0, (size_t)M * N * sizeof(float));
    spmm_csr_warp_kernel<<<grid, block>>>(M, N, d_row_ptr, d_col_idx, d_vals,
                                          d_B, d_C);
  }
  cudaEventRecord(stop_evt);
  cudaEventSynchronize(stop_evt);

  float total_ms = 0.0f;
  cudaEventElapsedTime(&total_ms, start_evt, stop_evt);
  float avg_ms = total_ms / (iters > 0 ? iters : 1);
  double gflops = (2.0 * (double)nnz * (double)N) / (avg_ms * 1.0e6);

  std::vector<float> C((size_t)M * N);
  cudaMemcpy(C.data(), d_C, (size_t)M * N * sizeof(float),
             cudaMemcpyDeviceToHost);

  float err = max_abs_err(C_ref, C);
  std::cout << "Max error = " << err << "\n";
  std::cout << "time_ms = " << avg_ms << "\n";
  std::cout << "gflops = " << gflops << "\n";
  std::cout << "PERF_CSV,opt," << M << "," << K << "," << N << "," << density
            << "," << nnz << "," << avg_ms << "," << gflops << "," << err
            << "\n";

  cudaEventDestroy(start_evt);
  cudaEventDestroy(stop_evt);

  cudaFree(d_row_ptr);
  cudaFree(d_col_idx);
  cudaFree(d_vals);
  cudaFree(d_B);
  cudaFree(d_C);

  return 0;
}
