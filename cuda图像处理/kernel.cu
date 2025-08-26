#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#define max(a,b)  a > b ? a : b
#define min(a,b)  a < b ? a : b

#define GuassKernel3 {{0.05,0.1,0.05},{0.1,0.4,0.1},{0.05,0.1,0.05}}
#define GuassKernel5 {{1,1,2,1,1},{1,3,4,3,1},{2,4,8,4,2},{1,3,4,3,1},{1,1,2,1,1}}
#define GuassKernel7 {{1,1,1,2,1,1,1},{1,2,2,2,2,2,1},{1,2,4,4,4,2,1},{1,2,4,8,4,2,1},{1,2,4,4,4,2,1},{1,2,2,2,2,2,1},{1,1,1,2,1,1,1}}

__global__ void averFilter
(unsigned char* in, unsigned char* out, int ksize, int width, int height)
{
    //计算出每个线程的坐标值
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;

    if (tx >= width || ty >= height) return;

    int sum = 0;
    int rand = (ksize - 1) / 2;

    for (int i = tx - rand; i <= tx + rand; i++)
    {
        for (int j = ty - rand; j <= ty + rand; j++)
        {
            int nx = min(max(tx + i, 0), width - 1);
            int ny = min(max(ty + j, 0), height - 1);
            sum += in[ny * width + nx];
        }
    }

    out[ty * width + tx] = sum / (ksize * ksize);
}

void averFilter(unsigned char*data, int ksize, int width, int height)
{
    unsigned char* d_input, * d_output;
    size_t bytes = width * height * sizeof(unsigned char);

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, data, bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    averFilter <<<blocksPerGrid, threadsPerBlock >>> (data, ksize);
    cudaDeviceSynchronize();

    cudaMemcpy(data, d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}


__global__ void medianFilter
(const unsigned char* input, unsigned char* output, int width, int height, int ksize)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    unsigned char window[9]; // 3x3邻域
    int count = 0;

    int rand = (ksize - 1) / 2;

    for (int dy = -rand; dy <= rand; ++dy)
    {
        for (int dx = -rand; dx <= rand; ++dx)
        {
            int nx = min(max(x + dx, 0), width - 1);
            int ny = min(max(y + dy, 0), height - 1);
            window[count++] = input[ny * width + nx];
        }
    }

    // 简单冒泡排序找中值
    for (int i = 0; i < 9 - 1; ++i)
    {
        for (int j = i + 1; j < 9; ++j)
        {
            if (window[i] > window[j])
            {
                unsigned char tmp = window[i];
                window[i] = window[j];
                window[j] = tmp;
            }
        }
    }

    output[y * width + x] = window[4]; // 取中值
}

void medianFiltering(unsigned char* data, int ksize, int width, int height)
{
    unsigned char* d_input, * d_output;
    size_t bytes = width * height * sizeof(unsigned char);

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, data, bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    medianFilter <<<blocksPerGrid, threadsPerBlock >> > (d_input, d_output, width, height, ksize);
    cudaDeviceSynchronize();

    cudaMemcpy(data, d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}



__global__ void GuassFilter
(const unsigned char* input, unsigned char* output, int width, int height, int ksize)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    unsigned char window[9]; // 3x3邻域
    int count = 0;

    int rand = (ksize - 1) / 2;

    for (int dy = -rand; dy <= rand; ++dy)
    {
        for (int dx = -rand; dx <= rand; ++dx)
        {
            int nx = min(max(x + dx, 0), width - 1);
            int ny = min(max(y + dy, 0), height - 1);
            window[count++] = input[ny * width + nx];
        }
    }

    // 简单冒泡排序找中值
    for (int i = 0; i < 9 - 1; ++i)
    {
        for (int j = i + 1; j < 9; ++j)
        {
            if (window[i] > window[j])
            {
                unsigned char tmp = window[i];
                window[i] = window[j];
                window[j] = tmp;
            }
        }
    }

    output[y * width + x] = window[4]; // 取中值
}

void GuassFilter(unsigned char* data, int ksize, int width, int height)
{
    unsigned char* d_input, * d_output;
    size_t bytes = width * height * sizeof(unsigned char);

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, data, bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    GuassFilter << <blocksPerGrid, threadsPerBlock >> > (d_input, d_output, width, height, ksize);
    cudaDeviceSynchronize();

    cudaMemcpy(data, d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}
