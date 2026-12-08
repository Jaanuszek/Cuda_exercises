#include <iostream>
#include <vector>
#include <array>
#include <random>
#include <cassert>

#include "helper_functions.cuh"
#include "cuda_common.cuh"

#include "constants.cuh"
#include "mat_mul_cpu.h"
#include "mat_mul_basic.cuh"
#include "mat_mul_shared.cuh"

bool checkGpuRes(const std::array<float, SIZE_OUT>& cpu_res, const std::vector<float>& gpu_res)
{
    for(int i = 0; i < SIZE_OUT; i++)
    {
        if(!compareFloat<float>(cpu_res[i], gpu_res[i]))
        {
            std::cout << cpu_res[i] << " " << gpu_res[i] << std::endl;
            return false;
        }
    }
    return true;
}

// A - row-major
std::vector<float> toColumnMajor(const std::vector<float>& A, const int rows, const int cols)
{
    std::vector<float> B(rows*cols);
    for(int i = 0 ; i < rows; i++)
    {
        for(int j = 0; j < cols; j++)
        {
            B[j * rows + i] = A[i * cols + j];
        }
    }
    return B;
}


int main()
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 10.0f);

    std::vector<float> M_H(SIZE_M);
    std::vector<float> N_H(SIZE_N);
    std::vector<float> vec_h(SIZE_OUT);

    for(int i = 0 ; i < SIZE_M; i++)
    {
        M_H[i] = dist(gen);
    }
    for(int i = 0 ; i < SIZE_N; i++)
    {
        N_H[i] = dist(gen);
    }
    for(int i = 0 ; i < SIZE_OUT; i++)
    {
        vec_h[i] = dist(gen);
    }

    std::vector<float> N_H_col_maj = toColumnMajor(N_H, K, L);

    // ==== CPU version
    std::array<float, SIZE_OUT> CPU_res = CPU_mat_mul(M_H, N_H, J, K, L);

    cudaPtr<float> M_d = make_cuda_unique<float>(SIZE_M);
    cudaPtr<float> N_d = make_cuda_unique<float>(SIZE_N);
    cudaPtr<float> N_ct_d = make_cuda_unique<float>(SIZE_N);
    cudaPtr<float> out_d = make_cuda_unique<float>(SIZE_OUT);
    cudaPtr<float> out_shared_d = make_cuda_unique<float>(SIZE_OUT);
    cudaPtr<float> out_ct_d = make_cuda_unique<float>(SIZE_OUT);

    CUDA_CHECK(cudaMemcpy(M_d.get(), M_H.data(), SIZE_M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(N_d.get(), N_H.data(), SIZE_N * sizeof(float) , cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(N_ct_d.get(), N_H_col_maj.data(), SIZE_N * sizeof(float) , cudaMemcpyHostToDevice));

    dim3 tpb(TILE_WIDTH,TILE_WIDTH,1);
    dim3 blockSize(
        (L + tpb.x - 1) / tpb.x,
        (J + tpb.y - 1) / tpb.y,
        1
    );

    cudaEvent_t start_plain, stop_plain;
    cudaEventCreate(&start_plain);
    cudaEventCreate(&stop_plain);

    cudaEventRecord(start_plain);
    mat_mul_1out<<<blockSize, tpb>>>(M_d.get(), N_d.get(), out_d.get(), J, K, L);
    cudaEventRecord(stop_plain);

    cudaEventSynchronize(stop_plain);

    float miliseconds_plain = 0;
    cudaEventElapsedTime(&miliseconds_plain, start_plain, stop_plain);
    std::cout << "Mat mul execution time plain (wo shared): " << miliseconds_plain << std::endl;

    CUDA_KERNEL_CHECK();

    std::vector<float> out_h(SIZE_OUT);
    CUDA_CHECK(cudaMemcpy(out_h.data(), out_d.get(), SIZE_OUT* sizeof(float), cudaMemcpyDeviceToHost));

    // printMatrix<float>(out_h, L);
    assert(checkGpuRes(CPU_res, out_h));

    // shared memory
    cudaEvent_t start_shared, stop_shared;
    cudaEventCreate(&start_shared);
    cudaEventCreate(&stop_shared);

    cudaEventRecord(start_shared);
    mat_mul_shared<<<blockSize, tpb>>>(M_d.get(), N_d.get(), out_shared_d.get(), J, K, L);
    cudaEventRecord(stop_shared);

    cudaEventSynchronize(stop_shared);
    float milliseconds_shared = 0;
    cudaEventElapsedTime(&milliseconds_shared, start_shared, stop_shared);
    std::cout << "Mat mul execution time with shared mem: " << milliseconds_shared << std::endl;

    CUDA_KERNEL_CHECK();

    std::vector<float> shared_out_h(SIZE_OUT);
    CUDA_CHECK(cudaMemcpy(shared_out_h.data(), out_shared_d.get(), SIZE_OUT * sizeof(float), cudaMemcpyDeviceToHost));
    // printMatrix<float>(shared_out_h, L);
    assert(checkGpuRes(CPU_res, shared_out_h));

    // shared memory corner turning
    cudaEvent_t start_ct, stop_ct;
    cudaEventCreate(&start_ct);
    cudaEventCreate(&stop_ct);

    cudaEventRecord(start_ct);
    mat_mul_corner_turning<<<blockSize, tpb>>>(M_d.get(), N_ct_d.get(), out_ct_d.get(), J, K, L);
    cudaEventRecord(stop_ct);

    cudaEventSynchronize(stop_ct);
    float milliseconds_ct = 0;
    cudaEventElapsedTime(&milliseconds_ct, start_ct, stop_ct);
    std::cout << "Mat mul execution time with shared mem and Corner Turning: " << milliseconds_ct << std::endl;

    CUDA_KERNEL_CHECK();

    std::vector<float> ct_out_h(SIZE_OUT);
    CUDA_CHECK(cudaMemcpy(ct_out_h.data(), out_ct_d.get(), SIZE_OUT * sizeof(float), cudaMemcpyDeviceToHost));
    // printMatrix<float>(ct_out_h, L);
    assert(checkGpuRes(CPU_res, ct_out_h));

}
