//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - vectors.cl
//
// Purpose: The kernels that take a step in gradient descent and conjugate
//          gradient.
//****************************************************************************

//****************************************************************************
// Purpose: Calculate the search direction:
//          direction = -gradient + beta * oldDirection
//
// Parameters: gradient     - the slope of the loss for every value
//             oldDirection - the last search direction
//             direction    - the new search direction
//             count        - number of values in each array
//             beta         - 0 for gradient descent, or the conjugate
//                            gradient number
//
// Pre:  Every array has count values.
//
// Post: direction[k] holds the new direction.
//****************************************************************************
__kernel void makeDirection(__global const double *gradient,
                            __global const double *oldDirection,
                            __global double *direction,
                            int count, double beta){
    int k = get_global_id(0);

    if(k < count){
        direction[k] = -gradient[k] + beta * oldDirection[k];
    }
}// end makeDirection

//****************************************************************************
// Purpose: Build a trial flow: trial = flow + step * direction.
//          The current flow does not change.
//
// Parameters: u, v, p       - the current flow
//             trialU, trialV, trialP - the trial flow
//             cells         - the cell types
//             direction     - the search direction (all u, then v, then p)
//             count         - number of cells
//             speed         - normal size of a velocity
//             pressureScale - normal size of a pressure
//             step          - how far to move
//
// Pre:  direction has 3 * count values.
//
// Post: Cell k of the trial flow is filled in.
//****************************************************************************
__kernel void makeTrial(__global const double *u,
                        __global const double *v,
                        __global const double *p,
                        __global double *trialU,
                        __global double *trialV,
                        __global double *trialP,
                        __global const int *cells,
                        __global const double *direction,
                        int count, double speed, double pressureScale,
                        double step){
    int k = get_global_id(0);

    if(k < count){
        trialU[k] = u[k];
        trialV[k] = v[k];
        trialP[k] = p[k];

        if(canChange(KIND_U, cells[k])){
            trialU[k] += step * speed * direction[k];
            trialV[k] += step * speed * direction[count + k];
        }
        if(canChange(KIND_P, cells[k])){
            trialP[k] += step * pressureScale * direction[2 * count + k];
        }
    }
}// end makeTrial
