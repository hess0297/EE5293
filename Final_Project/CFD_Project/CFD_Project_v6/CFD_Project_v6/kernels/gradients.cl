//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - gradients.cl
//
// Purpose: The kernel that calculates the gradient (slope) of the loss for
//          every u, v and p. The slope is found by making a value a little
//          bigger, then a little smaller, and comparing the two losses.
//****************************************************************************

// Size of the small change used to measure a slope.
#define SLOPE_CHANGE 0.00001

//****************************************************************************
// Purpose: Read the current u, v or p of a cell.
//
// Parameters: flow - the grid
//             kind - KIND_U, KIND_V or KIND_P
//             cell - position of the cell
//
// Pre:  cell is inside the arrays.
//
// Post: Returns the value.
//****************************************************************************
double readCurrent(struct FlowData flow, int kind, int cell){
    double value = 0.0;

    if(kind == KIND_U){
        value = flow.u[cell];
    }
    else if(kind == KIND_V){
        value = flow.v[cell];
    }
    else{
        value = flow.p[cell];
    }

    return value;
}// end readCurrent

//****************************************************************************
// Purpose: Find the normal size of a value. Dividing by it makes velocities
//          and pressures about the same size for the optimizer.
//
// Parameters: kind          - KIND_U, KIND_V or KIND_P
//             speed         - normal size of a velocity
//             pressureScale - normal size of a pressure
//
// Pre:  None
//
// Post: Returns the size.
//****************************************************************************
double getScale(int kind, double speed, double pressureScale){
    double scale = speed;

    if(kind == KIND_P){
        scale = pressureScale;
    }

    return scale;
}// end getScale

//****************************************************************************
// Purpose: Calculate the slope of the loss for one value of one cell.
//
// Parameters: flow  - the grid
//             kind  - KIND_U, KIND_V or KIND_P
//             cell  - position of the cell
//             scale - the normal size of this value, from getScale
//
// Pre:  scale > 0
//
// Post: Returns the slope of the loss for the scaled value.
//****************************************************************************
double findSlope(struct FlowData flow, int kind, int cell, double scale){
    int i = cell / flow.ny;
    int j = cell % flow.ny;
    int cellCount = getCellCount(kind);
    double value = readCurrent(flow, kind, cell);
    double step = SLOPE_CHANGE * fmax(1.0, fabs(value / scale));
    struct Change bigger = makeChange(kind, cell, step * scale);
    struct Change smaller = makeChange(kind, cell, -step * scale);
    double plus = addNearbyLoss(flow, bigger, i, j, cellCount);
    double minus = addNearbyLoss(flow, smaller, i, j, cellCount);

    return (plus - minus) / (2.0 * step);
}// end findSlope

//****************************************************************************
// Purpose: Calculate one value of the gradient. The GPU runs three copies of
//          this kernel for every cell. With N cells, copies 0 to N - 1 are
//          for u, N to 2N - 1 are for v, and 2N to 3N - 1 are for p.
//
// Parameters: u, v, p       - the flow
//             oldU, oldV    - the flow at the last time step
//             cells         - the cell types
//             gradient      - the slope for every value
//             nx to weight  - see FlowData in physics.cl
//             pressureScale - normal size of a pressure
//
// Pre:  gradient has 3 * nx * ny values.
//
// Post: gradient[k] holds the slope, or 0 for a value that can not change.
//****************************************************************************
__kernel void findGradient(__global const double *u,
                           __global const double *v,
                           __global const double *p,
                           __global const double *oldU,
                           __global const double *oldV,
                           __global const int *cells,
                           __global double *gradient,
                           int nx, int ny, double dx, double dt,
                           double density, double viscosity,
                           double speed, double weight,
                           double pressureScale){
    struct FlowData flow = makeFlowData(u, v, p, oldU, oldV, cells, nx, ny,
                                        dx, dt, density, viscosity,
                                        speed, weight);
    int k = get_global_id(0);
    int count = nx * ny;
    int kind = k / count;
    int cell = k % count;

    if(kind < KIND_COUNT){
        gradient[k] = 0.0;
        if(canChange(kind, cells[cell])){
            gradient[k] = findSlope(flow, kind, cell,
                                    getScale(kind, speed, pressureScale));
        }
    }
}// end findGradient
