#pragma once

#include <iostream>
#include <algorithm>
#include <cmath>
#include <concepts>

template <std::floating_point T>
inline bool compareFloat(T a, T b, T absEps = 1e-8, T relEps = 1e-6)
{
    if(std::abs(a - b) <= absEps)
        return true;

    return (std::abs(a - b) <= (std::max(std::abs(a), std::abs(b)) * relEps));
}

template <typename N>
inline void printMatrix(const std::vector<N>& Mat, const size_t Mat_width)
{
    for(int i = 0; i < Mat.size(); i++)
    {
        if(i & Mat_width)
            std::cout << "\n";

        std::cout << Mat[i] << " ";
    }
    std::cout << "\n";
}
