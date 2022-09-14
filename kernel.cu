
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>


__global__ void kernelAdd(unsigned int* a, unsigned int* b, unsigned int* c, unsigned int size) {
	unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
	unsigned int stride = blockDim.x * gridDim.x;
	while (tid < size) {
		c[tid] = a[tid] + b[tid];
		tid += stride;
	}
}

void fillArray(unsigned int* A, unsigned int size) {
	for (unsigned int i = 0; i < size; i++)
		A[i] = i;
}

int main() {
	cudaEvent_t start, stop;

	unsigned int N = 1 << 20;
	unsigned int *h_a, *h_b, *h_c;
	unsigned int *d_a, *d_b, *d_c;
	cudaDeviceProp prop;

	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	cudaEventRecord(start);

	cudaGetDeviceProperties(&prop, 0);
	if (prop.canMapHostMemory != 1) {
		printf("Device cannot map memory.\n");
		return -1;
	}

	if (cudaHostAlloc((void**)&h_a, N * sizeof(unsigned int), cudaHostAllocMapped | cudaHostAllocDefault ) != cudaSuccess) {
		printf("cudaHostAlloc h_a Error!");
		return -1;
	}
	if (cudaHostAlloc((void**)&h_b, N * sizeof(unsigned int), cudaHostAllocMapped | cudaHostAllocDefault ) != cudaSuccess) {
		printf("cudaHostAlloc h_b Error!");
		return -1;
	}
	if (cudaHostAlloc((void**)&h_c, N * sizeof(unsigned int), cudaHostAllocMapped | cudaHostAllocDefault ) != cudaSuccess) {
		printf("cudaHostAlloc h_c Error!");
		return -1;
	}

	fillArray(h_a, N);
	fillArray(h_b, N);

	cudaHostGetDevicePointer((void**)&d_a, (void*)h_a, 0);
	cudaHostGetDevicePointer((void**)&d_b, (void*)h_b, 0);
	cudaHostGetDevicePointer((void**)&d_c, (void*)h_c, 0);

	dim3 threadPerBlock(256);
	dim3 blockPerGrid((N + threadPerBlock.x - 1) / threadPerBlock.x);

	kernelAdd << <blockPerGrid, threadPerBlock >> > (d_a, d_b, d_c, N);
	cudaDeviceSynchronize();

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);
	float dT;
	cudaEventElapsedTime(&dT, start, stop);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	printf("Done in: %.3f ms\n", dT);

	for (int i = 0; i < 10; i++)
		printf("%d : %d\n", i, h_c[i]);
	
	printf(".\n.\n.\n");

	for (int i = N - 10; i < N; i++)
		printf("%d : %d\n", i, h_c[i]);

	for (int i = 0; i < N; i++) {
		if (h_c[i] != (h_a[i] + h_b[i])) {
			printf("Error in %d\n", i);

		}
	}


	cudaFreeHost(h_a);
	cudaFreeHost(h_b);
	cudaFreeHost(h_c);



	return 0;
}