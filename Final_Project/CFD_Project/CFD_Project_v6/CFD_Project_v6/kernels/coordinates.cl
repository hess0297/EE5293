//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - coordinates.cl
//
// Purpose: The coordinate descent kernel. It changes one value at a time.
//
//          This is cyclic coordinate descent: every sweep goes through all
//          of the values in the same order. A value changes the loss up to
//          2 cells away, so cells that are 5 apart do not affect each
//          other. The order puts these cells next to each other in the list,
//          as one group. The GPU can then change a whole group at once, and
//          the answer is the same as changing its cells one at a time.
//          There are 5 x 5 = 25 groups, and each run changes one group.
//****************************************************************************

// Cells of the same group are this far apart. This must match GROUP_SPACING in
// Gpu.h.
#define GROUP_SPACING 5

// Armijo rule. This must match ARMIJO_SIGMA in optimizer.cpp.
#define ARMIJO_SIGMA 1e-4

//****************************************************************************
// Purpose: Find a change to one value that lowers the loss. The step is cut
//          in half until the Armijo rule accepts it.
//
// Parameters: flow          - the grid
//             kind          - KIND_U, KIND_V or KIND_P
//             cell          - position of the cell
//             scale         - the normal size of this value
//             learningRate  - the first step to try
//             maxLineSearch - how many steps to try
//
// Pre:  The value may be changed (see canChange in physics.cl).
//
// Post: Returns the amount to add to the value, or 0 if no step worked.
//****************************************************************************
double findBestChange(struct FlowData flow, int kind, int cell, double scale,
                      double learningRate, int maxLineSearch){
    int i = cell / flow.ny;
    int j = cell % flow.ny;
    int cellCount = getCellCount(kind);
    int attempt = 0;
    bool isAccepted = false;
    struct Change change = makeChange(NO_CHANGE, NO_CHANGE, 0.0);
    double original = addNearbyLoss(flow, change, i, j, cellCount);
    double slope = findSlope(flow, kind, cell, scale);
    double step = learningRate;
    double candidate = 0.0;
    double bestChange = 0.0;

    while(attempt < maxLineSearch && !isAccepted){
        change = makeChange(kind, cell, -step * slope * scale);
        candidate = addNearbyLoss(flow, change, i, j, cellCount);

        if(isfinite(candidate) && candidate - original
           <= -ARMIJO_SIGMA * step * slope * slope){
            bestChange = change.amount;
            isAccepted = true;
        }

        step = step * 0.5;
        attempt++;
    }

    return bestChange;
}// end findBestChange

//****************************************************************************
// Purpose: Change u, then v, then p in one cell. The GPU runs one copy of
//          this kernel for every cell in the group.
//
// Parameters: u, v, p       - the flow, which is changed
//             oldU, oldV    - the flow at the last time step
//             cells         - the cell types
//             nx to weight  - see FlowData in physics.cl
//             pressureScale - normal size of a pressure
//             learningRate  - the first step to try
//             group         - which group to change, 0 to 24
//             maxLineSearch - how many steps to try
//
// Pre:  None
//
// Post: The loss is the same or lower.
//****************************************************************************
__kernel void sweepCoordinates(__global double *u,
                               __global double *v,
                               __global double *p,
                               __global const double *oldU,
                               __global const double *oldV,
                               __global const int *cells,
                               int nx, int ny, double dx, double dt,
                               double density, double viscosity,
                               double speed, double weight,
                               double pressureScale, double learningRate,
                               int group, int maxLineSearch){
    struct FlowData flow = makeFlowData(u, v, p, oldU, oldV, cells, nx, ny,
                                        dx, dt, density, viscosity,
                                        speed, weight);
    int copy = get_global_id(0);
    int groupRows = (ny + GROUP_SPACING - 1) / GROUP_SPACING;
    int i = group % GROUP_SPACING + GROUP_SPACING * (copy / groupRows);
    int j = group / GROUP_SPACING + GROUP_SPACING * (copy % groupRows);
    int k = i * ny + j;
    double scale = 0.0;
    double amount = 0.0;

    // The last column or row of a group can be outside the grid.
    if(i < nx && j < ny){
        for(int kind = 0; kind < KIND_COUNT; kind++){
            if(canChange(kind, cells[k])){
                scale = getScale(kind, speed, pressureScale);
                amount = findBestChange(flow, kind, k, scale, learningRate,
                                        maxLineSearch);

                if(kind == KIND_U){
                    u[k] += amount;
                }
                else if(kind == KIND_V){
                    v[k] += amount;
                }
                else{
                    p[k] += amount;
                }
            }
        }
    }
}// end sweepCoordinates
