//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - reductions.cl
//
// Purpose: The kernels that add up long arrays. Each copy adds one block of
//          numbers. gpuMath.cpp repeats sumBlocks until one total is left.
//****************************************************************************

// How many numbers are in a block. This must match BLOCK_SIZE in Gpu.h.
#define BLOCK_SIZE 128

//****************************************************************************
// Purpose: Add one block of numbers.
//
// Parameters: numbers - the numbers to add
//             totals  - the total of each block
//             count   - how many numbers there are
//
// Pre:  numbers has count values.
//
// Post: totals[block] holds the total of this block.
//****************************************************************************
__kernel void sumBlocks(__global const double *numbers,
                        __global double *totals, int count){
    int block = get_global_id(0);
    int first = block * BLOCK_SIZE;
    double total = 0.0;

    // The last block can be shorter than the others.
    for(int k = first; k < first + BLOCK_SIZE && k < count; k++){
        total += numbers[k];
    }

    totals[block] = total;
}// end sumBlocks

//****************************************************************************
// Purpose: Multiply two arrays and add one block of the products. Adding all
//          of the blocks gives the dot product.
//
// Parameters: a, b   - the arrays to multiply
//             totals - the total of each block
//             count  - how many numbers are in a and in b
//
// Pre:  a and b have count values.
//
// Post: totals[block] holds the total of this block.
//****************************************************************************
__kernel void multiplyBlocks(__global const double *a,
                             __global const double *b,
                             __global double *totals, int count){
    int block = get_global_id(0);
    int first = block * BLOCK_SIZE;
    double total = 0.0;

    for(int k = first; k < first + BLOCK_SIZE && k < count; k++){
        total += a[k] * b[k];
    }

    totals[block] = total;
}// end multiplyBlocks
