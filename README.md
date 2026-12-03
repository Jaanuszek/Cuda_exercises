# Cuda_exercises
This repo will contain a various exercises/kernels etc. It's purprose is to learn cuda by doing things.


## Excercises

### Image to Gray Scale

[img_to_grayscale](exercises/img_to_grayscale)

This excercise is taken from Programming Massively Parallel Processors - Edition 5

Straight-forward one, just read image and save it to array (i've used stb_image and stb_image_write to read and save iamge data.). Then malloc required memory, in kernel convert multiple color channels int one channel using this formula:

$L = 0.299*r + 0.587*g + 0.114 *b$

**Image before:**

![image](exercises/img_to_grayscale/radiosity_patch.png)

**Image after:**

![image](exercises/img_to_grayscale/newImg.png)

### Image blurr

[img_blur](exercises/img_blur)

This excercise is taken from Programming Massively Parallel Processors - Edition 5

This task creates a blurry image simply by calculating the average of pixel values from around calculated pixel. The bigger radius the more blurry the image is.

**Image before:**

![image](exercises/img_blur/radiosity_patch.png)

**Image after:**

![image](exercises/img_blur/newImg.png)

### Matrix Multiplication Basic

[matrix_mul_basic](exercises/matrix_mul_basic)

Matrix multiplication with different variants:
- One thread computes one output
- One thread computes one row
- One thread computes one column

Implemented also Matrix-vector multiplication.

~~These kernels has zero optimization (didnt touch shared memory yet :()~~

> [Update 03.12.2026]

Added Matrix multiplication with shared memory. TODO add boundaries to be able to multiply not only square matrices.


### Cuda Device query

[cuda_query](exercises/cuda_query)

Convenient feature to query informations about your GPU (warp sizes, max treads per block, clock rate etc.)
