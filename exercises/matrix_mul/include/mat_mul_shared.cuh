#pragma once

#include "constants.cuh"

// J - Height of M, Height of Out
// K - Width of M, Height of N
// L - Width of N, Width of Out
// Optimization - Tiling
__global__ void mat_mul_shared(const float* M, const float* N, float* out, const int J, const int K, const int L)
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
    for(int ph = 0; ph < (K + TILE_WIDTH - 1) / TILE_WIDTH; ph++)
    {
        if((Row < J) && (ph * TILE_WIDTH + tx) < K)
            Mds[ty][tx] = M[Row * K + tx + ph * TILE_WIDTH];
        else
            Mds[ty][tx] = 0.0f;

        if((Col < L) && (ph * TILE_WIDTH + ty) < K)
            Nds[ty][tx] = N[(ph * TILE_WIDTH + ty) * L + Col];
        else
            Nds[ty][tx] = 0.0f;

        __syncthreads();

        for(int i = 0; i < TILE_WIDTH; i++)
        {
            pValue += Mds[ty][i] * Nds[i][tx];
        }
        __syncthreads();
    }
    if((Row < J) && (Col < L))
        out[Row * L + Col] = pValue;
}

// M - Matrix in row-major
// N - Matrix in column-major
// J - Height of M, Height of Out
// K - Width of M, Height of N
// L - Width of N, Width of Out
// Optimization - Corner turning
__global__ void mat_mul_corner_turning(const float* M, const float* N, float* out, const int J, const int K, const int L)
{
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    // Add +1 to eliminate bank conflicts
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH + 1];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    float pValue = 0.0f;
    for(int ph = 0; ph < (K + TILE_WIDTH - 1) / TILE_WIDTH; ph++)
    {
        if((Row < J) && (ph * TILE_WIDTH + tx) < K)
            // tx - columns
            // ty - rows
            // idx = row * K + col
            //
            // There is no bank conflict, since consecutive threads will read data from consecutive banks
            // thread 0 - bank 0, thread 1 - bank 1 etc...
            Mds[ty][tx] = M[Row * K + tx + ph * TILE_WIDTH];
        else
            Mds[ty][tx] = 0.0f;

        if(((bx * TILE_WIDTH + ty) < L) && (ph * TILE_WIDTH + tx) < K)
            // in column major
            // ty - columns
            // tx - rows
            // idx = col * k + row
            // Nds[tx][ty] - matrix transposition to row-major
            //
            // Here we have bank conflicts,
            // consecutive thrteads access addressess separated
            // by TILE_WIDTH floats, this causes a TILE_WIDTH-way bank conflict
            // when TILE_WIDTH = 32
            //
            // Adding +1 changes the stride to TILE_WIDTH + 1
            // and eliminates the bank conflict
            // thread 0 - bank 0, thread 1 - bank 1 etc...
            Nds[tx][ty] = N[(bx * TILE_WIDTH + ty) * K + ph * TILE_WIDTH + tx];
        else
            Nds[tx][ty] = 0.0f;

        __syncthreads();

        for(int i = 0; i < TILE_WIDTH; i++)
        {
            pValue += Mds[ty][i] * Nds[i][tx];
        }
        __syncthreads();
    }
    if((Row < J) && (Col < L))
        out[Row * L + Col] = pValue;
}
