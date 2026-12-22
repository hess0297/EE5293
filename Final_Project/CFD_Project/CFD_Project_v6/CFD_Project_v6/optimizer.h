

#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <vector>
#include "cfdData.h"
#include "Gpu.h"
using namespace std;

/*
    optimize: lowers the loss of the flow on the GPU for one time step.
    Precondition:  gpu holds the flow and the boundaries for this step;
                   method is COORDINATE_DESCENT, GRADIENT_DESCENT or
                   CONJUGATE_GRADIENT
    Postcondition: the improved flow is on the GPU; convergence holds the
                   RMS residual after each iteration; returns a Result
*/
Result optimize(Gpu& gpu, const Settings& settings, int method,
                vector<double>& convergence);

#endif
