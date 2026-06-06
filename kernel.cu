#include <stdio.h>

#define TILE_SIZE 16

__global__ void mysgemm(int m, int n, int k, const float *A, const float *B, float* C) {

    /********************************************************************
     *
     * Compute C = A x B
     *   where A is a (m x k) matrix
     *   where B is a (k x n) matrix
     *   where C is a (m x n) matrix
     *
     * Use shared memory for tiling
     *
     ********************************************************************/

    /*************************************************************************/
    // INSERT KERNEL CODE HERE
    // k controls how many multiplications each output element C[i][j] requires, length of the dot product
    // indexing
    int by = blockIdx.y;
    int bx = blockIdx.x;

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int i = TILE_SIZE * by + ty;
    int j = TILE_SIZE * bx + tx;

    // shared memory for tiling because shared memory is faster
    __shared__ float sh_A[TILE_SIZE][TILE_SIZE]; 
    __shared__ float sh_B[TILE_SIZE][TILE_SIZE];

    float value = 0;
    for(int phase = 0; phase < ceil((float)k/TILE_SIZE);phase++){ // ceiling function to ensure extra phase at the boundary
        // load tiles into shared memory
        if((i < m) &&(phase*TILE_SIZE+tx) < k){
            sh_A[ty][tx] = A[(i) * k + phase*TILE_SIZE+tx];
        }
        else{
            sh_A[ty][tx] = 0.0f; // if out of bounds, assign to 0
        }

        if(((phase*TILE_SIZE+ty) < k) && (j < n)){
            sh_B[ty][tx] = B[(phase*TILE_SIZE + ty)*n+j];
        }
        else{
            sh_B[ty][tx] = 0.0f;
        }
        __syncthreads();
        // dot product calculation
        for(int l = 0; l < TILE_SIZE; l++){
            value += sh_A[ty][l] * sh_B[l][tx];
        }
        __syncthreads();
    }
    
    // bound checks before writing to output C
    if((i < m) && (j < n)){
        C[i*n+j] = value;
    }


        
    /*************************************************************************/
}

void basicSgemm(int m, int n, int k, const float *A, const float *B, float *C)
{
    // Initialize thread block and kernel grid dimensions ---------------------

    const unsigned int BLOCK_SIZE = TILE_SIZE;
	
    /*************************************************************************/
    //INSERT CODE HERE
    dim3 dim_block(TILE_SIZE, TILE_SIZE, 1);
    dim3 dim_grid(ceil(n/(float)TILE_SIZE), ceil(m/(float)TILE_SIZE), 1);

    /*************************************************************************/

    // Invoke CUDA kernel -----------------------------------------------------

    mysgemm<<<dim_grid, dim_block>>>(m, n, k, A, B, C);
    /*************************************************************************/
    //INSERT CODE HERE
	
    /*************************************************************************/
}


