//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - gpuPressure.cpp
//
// Purpose: The Gpu methods that make the starting guess of each time step.
//          The guess conserves mass, so the optimizers do not have to push
//          the new inlet flow through the whole grid by themselves.
//
//          The pressure is the lowest point of a quadratic function,
//          1/2 * p * A * p - b * p. It is found with the linear conjugate
//          gradient method.
//****************************************************************************
#include <cmath>
#include "Gpu.h"
using namespace std;

const int MAX_PRESSURE_ITERATIONS = 1000;

//****************************************************************************
// Purpose: Make the starting guess of a time step.
//
// Parameters: tolerance - largest RMS of the mass balance to accept
//
// Pre:  beginTimeStep and setBoundarySpeed were called.
//
// Post: The current flow on the GPU is the guess.
//****************************************************************************
void Gpu::makeStartingGuess(double tolerance){
    runKernel(predictKernel, count);
    solvePressure(tolerance);
    runKernel(inletKernel, count);
    runKernel(correctKernel, count);
}// end makeStartingGuess

//****************************************************************************
// Purpose: Find the pressure that makes the flow into every cell equal to
//          the flow out, with the conjugate gradient method.
//
// Parameters: tolerance - largest RMS of the mass balance to accept
//
// Pre:  The trial buffers hold the predicted velocity.
//
// Post: p on the GPU is the new pressure.
//****************************************************************************
void Gpu::solvePressure(double tolerance){
    int iterations = 0;
    double goal = tolerance * pressureScale;
    double norm = 0.0;              // gradient dot gradient
    double slope = 0.0;             // direction dot gradient
    double curvature = 0.0;         // direction dot (A * direction)
    double step = 0.0;
    double beta = 0.0;              // 0 makes the first direction -gradient

    runKernel(pressureGradientKernel, count);
    norm = findDotProduct(pressureGradient, pressureGradient, count);

    while(iterations < MAX_PRESSURE_ITERATIONS
          && sqrt(norm / fluidCells) > goal){
        setDoubleArg(pressureDirectionKernel, 4, beta);
        runKernel(pressureDirectionKernel, count);
        runKernel(matrixKernel, count);

        // The exact line search of a quadratic function (Lecture 3, page 43).
        curvature = findDotProduct(pressureDirection, matrixProduct, count);
        if(curvature <= 0.0 || !isfinite(curvature)){
            stopWithError("The pressure problem can not be solved");
        }
        slope = findDotProduct(pressureDirection, pressureGradient, count);
        step = -slope / curvature;
        addScaled(p, pressureDirection, step);
        addScaled(pressureGradient, matrixProduct, step);

        // Lecture 3, page 48. matrixProduct is A * direction.
        beta = findDotProduct(pressureGradient, matrixProduct, count)
               / curvature;
        norm = findDotProduct(pressureGradient, pressureGradient, count);
        iterations++;
    }
}// end solvePressure

//****************************************************************************
// Purpose: Add a multiple of one buffer to another.
//
// Parameters: target - the buffer to change
//             source - the buffer to add
//             amount - what to multiply the source by
//
// Pre:  Both buffers have one value for each cell.
//
// Post: target = target + amount * source
//****************************************************************************
void Gpu::addScaled(cl_mem target, cl_mem source, double amount){
    setBufferArg(addKernel, 0, target);
    setBufferArg(addKernel, 1, source);
    setIntArg(addKernel, 2, count);
    setDoubleArg(addKernel, 3, amount);
    runKernel(addKernel, count);
}// end addScaled
