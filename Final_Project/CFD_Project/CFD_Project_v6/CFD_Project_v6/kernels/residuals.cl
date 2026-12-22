//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - residuals.cl
//
// Purpose: The kernel that calculates the loss of every cell.
//****************************************************************************

//****************************************************************************
// Purpose: Calculate the loss of one cell. The GPU runs one copy of this
//          kernel for every cell.
//
// Parameters: u, v, p    - the flow
//             oldU, oldV - the flow at the last time step
//             cells      - the cell types
//             loss       - the loss of every cell
//             nx to weight - see FlowData in physics.cl
//
// Pre:  Every array has nx * ny values.
//
// Post: loss[k] holds the loss of cell k.
//****************************************************************************
__kernel void findLosses(__global const double *u,
                         __global const double *v,
                         __global const double *p,
                         __global const double *oldU,
                         __global const double *oldV,
                         __global const int *cells,
                         __global double *loss,
                         int nx, int ny, double dx, double dt,
                         double density, double viscosity,
                         double speed, double weight){
    struct FlowData flow = makeFlowData(u, v, p, oldU, oldV, cells, nx, ny,
                                        dx, dt, density, viscosity,
                                        speed, weight);
    struct Change noChange = makeChange(NO_CHANGE, NO_CHANGE, 0.0);
    int k = get_global_id(0);

    if(k < nx * ny){
        loss[k] = findCellLoss(flow, noChange, k / ny, k % ny);
    }
}// end findLosses
