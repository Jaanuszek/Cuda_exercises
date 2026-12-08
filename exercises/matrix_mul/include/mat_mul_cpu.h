#pragma once

#include "constants.cuh"
#include <array>
#include <vector>

inline std::array<float, SIZE_OUT> CPU_mat_mul(const std::vector<float>& M, const std::vector<float>& N, const int J, const int K, const int L)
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
