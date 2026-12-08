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
            // tx - columns
            // ty - rows
            // idx = row * K + col
            Mds[ty][tx] = M[Row * K + tx + ph * TILE_WIDTH];
        else
            Mds[ty][tx] = 0.0f;

        if(((bx * TILE_WIDTH + ty) < L) && (ph * TILE_WIDTH + tx) < K)
            // in column major
            // ty - columns
            // tx - rows
            // idx = col * k + row
            // Nds[tx][ty] - matrix transposition to row-major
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
