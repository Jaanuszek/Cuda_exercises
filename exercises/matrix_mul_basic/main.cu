#include <iostream>
#include <vector>
#include <array>
#include <random>
#include <cassert>

#include "abcd.cuh"
#include "helper_functions.cuh"
#include "cuda_common.cuh"

constexpr int J = 4;
constexpr int K = 9;
constexpr int L = 6;
constexpr int SIZE_M = J * K;
constexpr int SIZE_N = K * L;
constexpr int SIZE_OUT = J * L;

constexpr int TILE_WIDTH = 32;

// j - Height of M, Height of out
// k - Width of M, Height of N
// l - Width N, Width of out
__global__ void mat_mul_1out(const float* M, const float* N, float* out, int j, int k, int l)
{
   int col = blockDim.x * blockIdx.x + threadIdx.x;
   int row = blockDim.y * blockIdx.y + threadIdx.y;
   if((col < l) && (row < j))
   {
       float val = 0;
       // it only works for square matrix
       for(int i = 0; i < k; i++)
       {
           val += M[row * k + i] * N[i * l + col];
       }
       out[row * l + col] = val;
   }
}

__global__ void mat_mul_1row(const float* M, const float* N, float* out, int width, int height)
{
   int col = blockDim.x * blockIdx.x + threadIdx.x;
   int row = blockDim.y * blockIdx.y + threadIdx.y;
   if((col < width) && (row < height))
   {
        for(int c = 0; c < width; c++)
        {
            float val = 0;
            // it only works for square matrix
            for(int k = 0; k < width; k++)
            {
                val += M[row * width + k] * N[k * width + c];
            }
            out[row * width + c] = val;
        }
   }
}

__global__ void mat_mul_1col(const float* M, const float* N, float* out, int width, int height)
{
   int col = blockDim.x * blockIdx.x + threadIdx.x;
   int row = blockDim.y * blockIdx.y + threadIdx.y;
   if((col < width) && (row < height))
   {
       for(int r = 0; r < width; r++)
       {
           float val = 0;
           // it only works for square matrix
           for(int k = 0; k < width; k++)
           {
               val += M[r * width + k] * N[k * width + col];
           }
           out[r * width + col] = val;
       }
   }
}

__global__ void mat_mul_vec(const float* M, const float* vec, float* out, int N)
{
   int col = blockDim.x * blockIdx.x + threadIdx.x;
   int row = blockDim.y * blockIdx.y + threadIdx.y;
   if((col < N) && (row < N))
   {
        float val = 0;
        for(int k = 0; k < N; k++)
        {
            val += M[row * N + k] * vec[k];
        }
        out[row] = val;
   }
}

__global__ void mat_mul_shared(const float* M, const float* N, float* out, int width, int height)
{
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    float pValue = 0.0f;
    for(int ph = 0; ph < ceil(TILE_WIDTH / (float)width); ph++)
    {
        if((Row < width) && (ph * TILE_WIDTH + tx) < width)
            Mds[ty][tx] = M[Row * width + tx + ph * TILE_WIDTH];
        else
            Mds[ty][tx] = 0;

        if((Col < width) && (ph * TILE_WIDTH + ty) < width)
            Nds[ty][tx] = N[(ph * TILE_WIDTH + ty) * width + Col];
        else
            Nds[ty][tx] = 0;

        __syncthreads();

        for(int i = 0; i < TILE_WIDTH; i++)
        {
            pValue += Mds[ty][i] * Nds[i][tx];
        }
        __syncthreads();
    }
    if(Row < width || Col < width)
        out[Row * width + Col] = pValue;
}

std::array<float, SIZE_OUT> CPU_mat_mul(const std::vector<float>& M, const std::vector<float>& N, const int J, const int K, const int L)
{
    std::array<float, SIZE_OUT> out;
    for(int o = 0; o < J; o++)
    {
        for(int in = 0; in < L; in++)
        {
            float p_val = 0;
            for(int k = 0; k < K; k++)
            {
                size_t linear_idx_m = o * K + k;
                size_t linear_idx_n = k * L + in;
                p_val += M[linear_idx_m] * N[linear_idx_n];
            }
            out[o * L + in] = p_val;
        }
    }
    return out;
}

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

    // ==== CPU version
    std::array<float, SIZE_OUT> CPU_res = CPU_mat_mul(M_H, N_H, J, K, L);
    std::cout << "CPU version\n";
    for(int j = 0 ; j < SIZE_OUT; j++)
    {
        if(j != 0 && j % L == 0)
            std::cout << "\n";

        std::cout << CPU_res[j] << " ";
    }
    std::cout << std::endl;

//     std::cout << "========= M ====== \n";
//     for(int j = 0 ; j < SIZE; j++)
//     {
//         if(j != 0 && j % WIDTH == 0)
//             std::cout << "\n";
//
//         std::cout << M_H[j] << " ";
//     }
//     std::cout << std::endl;
//
//     std::cout << "========= N ====== \n";
//     for(int j = 0 ; j < SIZE; j++)
//     {
//         if(j != 0 && j % WIDTH == 0)
//             std::cout << "\n";
//
//         std::cout << N_H[j] << " ";
//     }
//     std::cout << std::endl;
//
//     std::cout << "========= vec ====== \n";
//     for(int j = 0 ; j < WIDTH; j++)
//     {
//         if(j % WIDTH == 0)
//             std::cout << "\n";
//
//         std::cout << vec_h[j] << " ";
//     }
//     std::cout << std::endl;

    cudaPtr<float> M_d = make_cuda_unique<float>(SIZE_M);
    cudaPtr<float> N_d = make_cuda_unique<float>(SIZE_N);
    cudaPtr<float> out_d = make_cuda_unique<float>(SIZE_OUT);
    // cudaPtr<float> out_d_1r = make_cuda_unique<float>(SIZE);
    // cudaPtr<float> out_d_1c = make_cuda_unique<float>(SIZE);
    // cudaPtr<float> out_vec_d = make_cuda_unique<float>(WIDTH);
    // cudaPtr<float> out_shared_d = make_cuda_unique<float>(SIZE);

    CUDA_CHECK(cudaMemcpy(M_d.get(), M_H.data(), SIZE_M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(N_d.get(), N_H.data(), SIZE_N * sizeof(float) , cudaMemcpyHostToDevice));

    dim3 tpb(32,32,1);
    dim3 blockSize(
        (J + tpb.x - 1) / tpb.x,
        (L + tpb.y - 1) / tpb.y,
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

    std::cout << "res: 1o";
    for(int j = 0 ; j < SIZE_OUT; j++)
    {
        if(j % L == 0)
            std::cout << "\n";

        std::cout << out_h[j] << " ";
    }
    std::cout << std::endl;

    if(!checkGpuRes(CPU_res, out_h))
    {
        std::cout << "Different result in: 1o!\n";
    }

//     mat_mul_1row<<<blockSize, tpb>>>(M_d.get(), N_d.get(), out_d_1r.get(), WIDTH, HEIGHT);
//     CUDA_KERNEL_CHECK();
//
//     std::vector<float> out_h_1r(SIZE);
//     CUDA_CHECK(cudaMemcpy(out_h_1r.data(), out_d_1r.get(), SIZE * sizeof(float), cudaMemcpyDeviceToHost));

//     std::cout << "res: 1r";
//     for(int j = 0 ; j < SIZE; j++)
//     {
//         if(j % WIDTH == 0)
//             std::cout << "\n";
//
//         std::cout << out_h_1r[j] << " ";
//     }
//     std::cout << std::endl;

//     mat_mul_1col<<<blockSize, tpb>>>(M_d.get(), N_d.get(), out_d_1c.get(), WIDTH, HEIGHT);
//     CUDA_KERNEL_CHECK();
//
//     std::vector<float> out_h_1c(SIZE);
//     CUDA_CHECK(cudaMemcpy(out_h_1c.data(), out_d_1c.get(), SIZE * sizeof(float), cudaMemcpyDeviceToHost));

//     std::cout << "res: 1c";
//     for(int j = 0 ; j < SIZE; j++)
//     {
//         if(j % WIDTH == 0)
//             std::cout << "\n";
//
//         std::cout << out_h_1c[j] << " ";
//     }
//     std::cout << std::endl;

//     mat_mul_vec<<<blockSize, tpb>>>(M_d.get(), vec_h.data(), out_vec_d.get(), WIDTH);
//     CUDA_KERNEL_CHECK();
//
//     std::vector<float> vec_out_h(WIDTH);
//     CUDA_CHECK(cudaMemcpy(vec_out_h.data(), out_vec_d.get(), WIDTH * sizeof(float), cudaMemcpyDeviceToHost));

//     std::cout << "res: vec";
//     for(int j = 0 ; j < WIDTH; j++)
//     {
//         if(j % WIDTH == 0)
//             std::cout << "\n";
//
//         std::cout << vec_out_h[j] << " ";
//     }
//     std::cout << std::endl;

    // shared memory

//     cudaEvent_t start_shared, stop_shared;
//     cudaEventCreate(&start_shared);
//     cudaEventCreate(&stop_shared);
//
//     cudaEventRecord(start_shared);
//     mat_mul_shared<<<blockSize, tpb>>>(M_d.get(), N_d.get(), out_shared_d.get(), WIDTH, HEIGHT);
//     cudaEventRecord(stop_shared);
//
//     cudaEventSynchronize(stop_shared);
//     float milliseconds_shared = 0;
//     cudaEventElapsedTime(&milliseconds_shared, start_shared, stop_shared);
//     std::cout << "Mat mul execution time with shared mem: " << milliseconds_shared << std::endl;
//
//     CUDA_KERNEL_CHECK();
//
//     std::vector<float> shared_out_h(SIZE);
//     CUDA_CHECK(cudaMemcpy(shared_out_h.data(), out_shared_d.get(), SIZE * sizeof(float), cudaMemcpyDeviceToHost));
//     std::cout << "res: shared:";
//     for(int j = 0 ; j < SIZE ; j++)
//     {
//         if(j % WIDTH == 0)
//             std::cout << "\n";
//
//         std::cout << shared_out_h[j] << " ";
//     }
//     std::cout << std::endl;

}
