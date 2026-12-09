#pragma once

__global__ void vec_add_vectorized(float* x, float* y, float *z, int N)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    int vectorized_idx = N / 4;

    if(i < vectorized_idx)
    {
        float4 x4 = ((float4*)x)[i];
        float4 y4 = ((float4*)y)[i];
        float4 z4;

        z4.x = x4.x + y4.x;
        z4.y = x4.y + y4.y;
        z4.z = x4.z + y4.z;
        z4.w = x4.w + y4.w;

        ((float4*)z)[i] = z4;
    }

    int tail_idx = vectorized_idx * 4 + i;

    // Reminder from division N / 4 can be 0, 1 , 2 , 3
    // So at most, there will be 3 vec additions that will need to be
    // handled in scalar way.
    // So we have to address situations where N % 4 != 0
    // First 3 threads, will compute vector addition in classic (scalar) way
    // The rest threads will use vectorized store/load
    if(tail_idx < N && i < 4)
    {
        z[i] = x[i] + y[i];
    }
}
