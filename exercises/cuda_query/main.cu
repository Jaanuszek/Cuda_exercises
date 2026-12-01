#include <iostream>

#include "abcd.cuh"

#include "cuda_common.cuh"

int main()
{

    int devCount;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));

    cudaDeviceProp devProp;
    for(int i = 0; i < devCount; i++)
    {
        cudaGetDeviceProperties(&devProp, i);

        std::cout << "Max threads per block: " << devProp.maxThreadsPerBlock << std::endl;
        std::cout << "SM count: " << devProp.multiProcessorCount << std::endl;

        int clockRateKhz;
        CUDA_CHECK(cudaDeviceGetAttribute(&clockRateKhz, cudaDevAttrClockRate, i));
        std::cout << "Clock rate: " << clockRateKhz << std::endl;

        std::cout << "Max threads dim x: " << devProp.maxThreadsDim[0] << std::endl;
        std::cout << "Max threads dim y: " << devProp.maxThreadsDim[1] << std::endl;
        std::cout << "Max threads dim z: " << devProp.maxThreadsDim[2] << std::endl;

        std::cout << "Max grid size x: " << devProp.maxGridSize[0] << std::endl;
        std::cout << "Max grid size y: " << devProp.maxGridSize[1] << std::endl;
        std::cout << "Max grid size z: " << devProp.maxGridSize[2] << std::endl;

        std::cout << "Registers per block" << devProp.regsPerBlock << std::endl;
        std::cout << "Warp size: " << devProp.warpSize << std::endl;
    }

}
