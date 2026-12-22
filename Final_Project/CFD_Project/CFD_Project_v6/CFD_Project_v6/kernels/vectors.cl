// Gradient descent: beta = 0.
// Nonlinear conjugate gradient: beta uses the previous direction.
__kernel void makeDirection(__global const double* gradient,
                            __global const double* oldDirection,
                            __global double* direction,
                            int count, double beta)
{
    int k = (int)get_global_id(0);
    if (k < count)
        direction[k] = -gradient[k] + beta * oldDirection[k];
}

// Build a candidate solution without changing the current solution.
// Each work item owns one cell, so there are no write conflicts.
__kernel void trialFlow(
    __global const double* u, __global const double* v, __global const double* p,
    __global double* trialU, __global double* trialV, __global double* trialP,
    __global const int* cell, __global const double* direction,
    int count, double velocityScale, double pressureScale, double step)
{
    int k = (int)get_global_id(0);
    if (k >= count) return;

    trialU[k] = u[k];
    trialV[k] = v[k];
    trialP[k] = p[k];

    if (cell[k] == FLUID)
    {
        trialU[k] += step * velocityScale * direction[k];
        trialV[k] += step * velocityScale * direction[count + k];
    }
    if (cell[k] == FLUID || cell[k] == INLET)
        trialP[k] += step * pressureScale * direction[2 * count + k];
}
