/*
    File:     gpuMath.cpp
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  Gpu member functions for the math the optimizer needs.
              Every big array stays on the GPU. Each function only sends
              back one number (or nothing) to the CPU.
*/

#include "Gpu.h"
using namespace std;

// ------------------------------------------------------------------
//  Adding up numbers on the GPU (reductions)
// ------------------------------------------------------------------

/*
    addUp: adds all the numbers in a GPU array.
    Each pass of sumBlocks adds groups of 128 numbers, so 1,000,000
    numbers become 7,813, then 62, then 1. Only the last number is
    copied back to the CPU.
    Precondition:  numbers holds howMany values
    Postcondition: returns the total
*/
double Gpu::addUp(cl_mem numbers, int howMany){
    cl_mem input = numbers;
    cl_mem output;
    int groups;
    double total = 0.0;

    // Write the partial sums into whichever scratch array is free.
    if(input == sumsA){
        output = sumsB;
    }
    else{
        output = sumsA;
    }

    while(howMany > 1){
        groups = (howMany + BLOCK_SIZE - 1) / BLOCK_SIZE;
        setBufferArg(sumKernel, 0, input);
        setBufferArg(sumKernel, 1, output);
        setIntArg(sumKernel, 2, howMany);
        runKernel(sumKernel, groups);

        // The partial sums become the input of the next pass,
        // and the two scratch arrays switch places.
        howMany = groups;
        input = output;
        if(output == sumsA){
            output = sumsB;
        }
        else{
            output = sumsA;
        }
    }

    copyFromGpu(input, sizeof(double), &total, "Read GPU total");
    return total;
}

/*
    dot: the dot product of two arrays that are 3 * count long.
    dotBlocks multiplies and adds groups of 128 into sumsA,
    then addUp adds those partial sums together.
*/
double Gpu::dot(cl_mem a, cl_mem b){
    int groups = (variables + BLOCK_SIZE - 1) / BLOCK_SIZE;

    setBufferArg(dotKernel, 0, a);
    setBufferArg(dotKernel, 1, b);
    setBufferArg(dotKernel, 2, sumsA);
    setIntArg(dotKernel, 3, variables);
    runKernel(dotKernel, groups);

    return addUp(sumsA, groups);
}

// ------------------------------------------------------------------
//  Loss (the Navier-Stokes residual objective)
// ------------------------------------------------------------------

/*
    lossOf: the total loss of a flow. One work item per cell.
    Postcondition: returns the sum of every cell's loss
*/
double Gpu::lossOf(cl_mem flowU, cl_mem flowV, cl_mem flowP){
    setBufferArg(lossKernel, 0, flowU);
    setBufferArg(lossKernel, 1, flowV);
    setBufferArg(lossKernel, 2, flowP);
    runKernel(lossKernel, count);
    return addUp(lossValues, count);
}

// Loss of the current flow.
double Gpu::loss(){
    return lossOf(u, v, p);
}

// Loss of the trial flow made by makeTrial().
double Gpu::trialLoss(){
    return lossOf(trialU, trialV, trialP);
}

// ------------------------------------------------------------------
//  Gradient descent and conjugate gradient steps
// ------------------------------------------------------------------

/*
    gradient: finds the slope of the loss for every u, v and p value.
    Postcondition: the gradient stays on the GPU; returns its squared
                   length (gradient dot gradient)
*/
double Gpu::gradient(){
    runKernel(gradientKernel, variables);
    return dot(gradientValues, gradientValues);
}

/*
    makeDirection: direction = -gradient + beta * oldDirection
    beta = 0 gives gradient descent. beta > 0 gives conjugate gradient.
*/
void Gpu::makeDirection(double beta){
    setDoubleArg(directionKernel, 4, beta);
    runKernel(directionKernel, variables);
}

// gradient dot direction. Below zero means the direction goes downhill.
double Gpu::directionSlope(){
    return dot(gradientValues, direction);
}

/*
    makeTrial: trial flow = current flow + step * direction.
    The current flow is not changed.
*/
void Gpu::makeTrial(double step){
    setDoubleArg(trialKernel, 11, step);
    runKernel(trialKernel, count);
}

// Keeps the trial flow by copying it over the current flow (on the GPU).
void Gpu::acceptTrial(){
    size_t bytes = count * sizeof(double);

    copyOnGpu(trialU, u, bytes, "Accept u");
    copyOnGpu(trialV, v, bytes, "Accept v");
    copyOnGpu(trialP, p, bytes, "Accept pressure");
}

// Saves the direction so the next conjugate gradient step can use it.
void Gpu::rememberDirection(){
    copyOnGpu(direction, oldDirection, variables * sizeof(double),
              "Save conjugate direction");
}

// Saves the gradient so the next conjugate gradient step can compare.
void Gpu::rememberGradient(){
    copyOnGpu(gradientValues, oldGradient, variables * sizeof(double),
              "Save gradient");
}

// gradient dot oldGradient, used by the Polak-Ribiere beta.
double Gpu::gradientOverlap(){
    return dot(gradientValues, oldGradient);
}

// ------------------------------------------------------------------
//  Coordinate descent
// ------------------------------------------------------------------

/*
    coordinateSweep: one pass of coordinate descent over every cell.
    Two cells next to each other can not change at the same time, so the
    cells are split into 25 groups (colors) in a 5 x 5 pattern. Each color
    is one kernel run, and the cells of that color all update in parallel.
*/
void Gpu::coordinateSweep(double step){
    setDoubleArg(coordinateKernel, 15, step);

    for(int color = 0; color < 25; color++){
        setIntArg(coordinateKernel, 16, color);
        runKernel(coordinateKernel, count);
    }
}
