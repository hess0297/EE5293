//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - gpuMath.cpp
//
// Purpose: The Gpu methods that do the math for the optimizer. The large
//          arrays stay on the GPU. Only single numbers come back to the CPU.
//****************************************************************************
#include "Gpu.h"
using namespace std;

//****************************************************************************
// Purpose: Find how many blocks are needed to hold an array.
//
// Parameters: size - number of values in the array
//
// Pre:  size > 0
//
// Post: Returns the number of blocks, rounded up.
//****************************************************************************
int Gpu::countBlocks(int size) const{
    return (size + BLOCK_SIZE - 1) / BLOCK_SIZE;
}// end countBlocks

//****************************************************************************
// Purpose: Add all of the numbers in a buffer. Each pass turns 128 numbers
//          into 1, so 20,000 numbers become 157, then 2, then 1.
//
// Parameters: numbers - the numbers to add
//             size    - how many numbers there are
//
// Pre:  size > 0
//
// Post: Returns the total.
//****************************************************************************
double Gpu::addUp(cl_mem numbers, int size){
    cl_mem input = numbers;
    cl_mem output = sumsA;
    double total = 0.0;

    // A kernel can not read and write the same buffer.
    if(input == sumsA){
        output = sumsB;
    }

    while(size > 1){
        setBufferArg(sumKernel, 0, input);
        setBufferArg(sumKernel, 1, output);
        setIntArg(sumKernel, 2, size);
        size = countBlocks(size);
        runKernel(sumKernel, size);

        // The totals are the input of the next pass.
        input = output;
        if(output == sumsA){
            output = sumsB;
        }
        else{
            output = sumsA;
        }
    }

    copyFromGpu(input, sizeof(double), &total);
    return total;
}// end addUp

//****************************************************************************
// Purpose: Calculate the dot product of two buffers.
//
// Parameters: a, b - the buffers
//             size - number of values to use from each buffer
//
// Pre:  size > 0
//
// Post: Returns the dot product.
//****************************************************************************
double Gpu::findDotProduct(cl_mem a, cl_mem b, int size){
    int blocks = countBlocks(size);

    setBufferArg(multiplyKernel, 0, a);
    setBufferArg(multiplyKernel, 1, b);
    setBufferArg(multiplyKernel, 2, sumsA);
    setIntArg(multiplyKernel, 3, size);
    runKernel(multiplyKernel, blocks);

    return addUp(sumsA, blocks);
}// end findDotProduct

//****************************************************************************
// Purpose: Calculate the total loss of a flow.
//
// Parameters: flowU, flowV, flowP - the flow
//
// Pre:  loadFlow was called.
//
// Post: Returns the loss.
//****************************************************************************
double Gpu::findFlowLoss(cl_mem flowU, cl_mem flowV, cl_mem flowP){
    setBufferArg(lossKernel, 0, flowU);
    setBufferArg(lossKernel, 1, flowV);
    setBufferArg(lossKernel, 2, flowP);
    runKernel(lossKernel, count);

    return addUp(lossValues, count);
}// end findFlowLoss

//****************************************************************************
// Purpose: Calculate the loss of the current flow.
//
// Parameters: None
//
// Pre:  loadFlow was called.
//
// Post: Returns the loss.
//****************************************************************************
double Gpu::findLoss(){
    return findFlowLoss(u, v, p);
}// end findLoss

//****************************************************************************
// Purpose: Calculate the loss of the trial flow.
//
// Parameters: None
//
// Pre:  makeTrial was called.
//
// Post: Returns the loss.
//****************************************************************************
double Gpu::findTrialLoss(){
    return findFlowLoss(trialU, trialV, trialP);
}// end findTrialLoss

//****************************************************************************
// Purpose: Calculate the gradient of the current flow.
//
// Parameters: None
//
// Pre:  loadFlow was called.
//
// Post: The gradient is on the GPU. Returns gradient dot gradient.
//****************************************************************************
double Gpu::findGradient(){
    runKernel(gradientKernel, valueCount);

    return findDotProduct(gradient, gradient, valueCount);
}// end findGradient

//****************************************************************************
// Purpose: Calculate the slope of the loss along the search direction.
//
// Parameters: None
//
// Pre:  findGradient and makeDirection were called.
//
// Post: Returns gradient dot direction. Below zero means downhill.
//****************************************************************************
double Gpu::findDirectionSlope(){
    return findDotProduct(gradient, direction, valueCount);
}// end findDirectionSlope

//****************************************************************************
// Purpose: Compare the gradient with the old gradient.
//
// Parameters: None
//
// Pre:  findGradient and saveGradient were called.
//
// Post: Returns gradient dot old gradient.
//****************************************************************************
double Gpu::findGradientOverlap(){
    return findDotProduct(gradient, oldGradient, valueCount);
}// end findGradientOverlap

//****************************************************************************
// Purpose: Make the search direction: -gradient + beta * old direction.
//
// Parameters: beta - 0 for gradient descent
//
// Pre:  findGradient was called.
//
// Post: The direction is on the GPU.
//****************************************************************************
void Gpu::makeDirection(double beta){
    setDoubleArg(directionKernel, 4, beta);
    runKernel(directionKernel, valueCount);
}// end makeDirection

//****************************************************************************
// Purpose: Make the trial flow: current flow + step * direction.
//
// Parameters: step - the step size
//
// Pre:  makeDirection was called.
//
// Post: The trial flow is on the GPU. The current flow did not change.
//****************************************************************************
void Gpu::makeTrial(double step){
    setDoubleArg(trialKernel, 11, step);
    runKernel(trialKernel, count);
}// end makeTrial

//****************************************************************************
// Purpose: Keep the trial flow.
//
// Parameters: None
//
// Pre:  makeTrial was called.
//
// Post: The current flow is a copy of the trial flow.
//****************************************************************************
void Gpu::acceptTrial(){
    size_t bytes = count * sizeof(double);

    copyOnGpu(trialU, u, bytes);
    copyOnGpu(trialV, v, bytes);
    copyOnGpu(trialP, p, bytes);
}// end acceptTrial

//****************************************************************************
// Purpose: Save the search direction for the next iteration.
//
// Parameters: None
//
// Pre:  makeDirection was called.
//
// Post: The old direction is a copy of the direction.
//****************************************************************************
void Gpu::saveDirection(){
    copyOnGpu(direction, oldDirection, valueCount * sizeof(double));
}// end saveDirection

//****************************************************************************
// Purpose: Save the gradient for the next iteration.
//
// Parameters: None
//
// Pre:  findGradient was called.
//
// Post: The old gradient is a copy of the gradient.
//****************************************************************************
void Gpu::saveGradient(){
    copyOnGpu(gradient, oldGradient, valueCount * sizeof(double));
}// end saveGradient

//****************************************************************************
// Purpose: Do one sweep of coordinate descent over every cell. The order is
//          the same in every sweep: all of group 0, then group 1, and so on.
//          See coordinates.cl for the groups.
//
// Parameters: step - the first step size to try
//
// Pre:  loadFlow was called.
//
// Post: Every value of the current flow was changed once if that helped.
//****************************************************************************
void Gpu::sweepCoordinates(double step){
    int groupCount = GROUP_SPACING * GROUP_SPACING;
    int groupColumns = (nx + GROUP_SPACING - 1) / GROUP_SPACING;
    int groupRows = (ny + GROUP_SPACING - 1) / GROUP_SPACING;

    setDoubleArg(coordinateKernel, 15, step);

    for(int group = 0; group < groupCount; group++){
        setIntArg(coordinateKernel, 16, group);
        runKernel(coordinateKernel, groupColumns * groupRows);
    }
}// end sweepCoordinates
