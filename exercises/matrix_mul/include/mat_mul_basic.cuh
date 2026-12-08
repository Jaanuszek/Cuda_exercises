#pragma once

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
