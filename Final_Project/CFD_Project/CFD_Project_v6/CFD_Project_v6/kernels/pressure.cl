//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - pressure.cl
//
// Purpose: The kernels that make the starting guess of each time step. The
//          optimizers need thousands of iterations to push a change through
//          the whole grid, so they start from a flow that already conserves
//          mass:
//              1. predict the velocity without the pressure
//              2. find the pressure that makes the flow into every cell
//                 equal to the flow out (a quadratic problem)
//              3. correct the velocity with that pressure
//****************************************************************************

//****************************************************************************
// Purpose: Predict the velocity of one cell after a time step, without the
//          pressure.
//
// Parameters: u, v, p      - the flow
//             oldU, oldV   - the flow at the last time step
//             cells        - the cell types
//             newU, newV   - the predicted velocity
//             nx to weight - see FlowData in physics.cl
//
// Pre:  The boundaries are set for this time step.
//
// Post: Cell k of newU and newV is filled in. Boundary cells are copied.
//****************************************************************************
__kernel void predictVelocity(__global const double *u,
                              __global const double *v,
                              __global const double *p,
                              __global const double *oldU,
                              __global const double *oldV,
                              __global const int *cells,
                              __global double *newU,
                              __global double *newV,
                              int nx, int ny, double dx, double dt,
                              double density, double viscosity,
                              double speed, double weight){
    struct FlowData flow = makeFlowData(u, v, p, oldU, oldV, cells, nx, ny,
                                        dx, dt, density, viscosity,
                                        speed, weight);
    struct Change noChange = makeChange(NO_CHANGE, NO_CHANGE, 0.0);
    struct Neighbors nearU;
    struct Neighbors nearV;
    int k = get_global_id(0);

    if(k < nx * ny){
        newU[k] = u[k];
        newV[k] = v[k];

        if(cells[k] == FLUID){
            nearU = readVelocity(flow, u, KIND_U, noChange, k / ny, k % ny);
            nearV = readVelocity(flow, v, KIND_V, noChange, k / ny, k % ny);
            newU[k] = oldU[k] - dt * findForce(flow, nearU, u[k], v[k]);
            newV[k] = oldV[k] - dt * findForce(flow, nearV, u[k], v[k]);
        }
    }
}// end predictVelocity

//****************************************************************************
// Purpose: Add the pressure differences between a cell and its neighbors.
//          This is one row of the matrix A in the pressure problem.
//
// Parameters: field  - the pressure, or a search direction for it
//             cells  - the cell types
//             k      - position of the cell
//             ny     - number of rows in the grid
//
// Pre:  Cell k is a fluid cell.
//
// Post: Returns the total. An outlet has zero pressure. Walls, inlets and
//       far-field cells are skipped, because their speed is already known.
//****************************************************************************
double addDifferences(__global const double *field,
                      __global const int *cells, int k, int ny){
    int neighbors[4] = {k + ny, k - ny, k + 1, k - 1};
    int next = 0;
    double total = 0.0;

    for(int n = 0; n < 4; n++){
        next = neighbors[n];
        if(cells[next] == FLUID){
            total += field[k] - field[next];
        }
        else if(cells[next] == OUTLET){
            total += field[k];
        }
    }

    return total;
}// end addDifferences

//****************************************************************************
// Purpose: Calculate the gradient of the pressure problem, A * p - b, for
//          one cell. It is zero when the flow in equals the flow out.
//
// Parameters: u, v         - the predicted velocity
//             p            - the pressure
//             oldU, oldV   - the flow at the last time step
//             cells        - the cell types
//             gradient     - the gradient for every cell
//             nx to weight - see FlowData in physics.cl
//
// Pre:  predictVelocity was run.
//
// Post: gradient[k] holds the gradient, or 0 if cell k is not fluid.
//****************************************************************************
__kernel void findPressureGradient(__global const double *u,
                                   __global const double *v,
                                   __global const double *p,
                                   __global const double *oldU,
                                   __global const double *oldV,
                                   __global const int *cells,
                                   __global double *gradient,
                                   int nx, int ny, double dx, double dt,
                                   double density, double viscosity,
                                   double speed, double weight){
    struct FlowData flow = makeFlowData(u, v, p, oldU, oldV, cells, nx, ny,
                                        dx, dt, density, viscosity,
                                        speed, weight);
    struct Change noChange = makeChange(NO_CHANGE, NO_CHANGE, 0.0);
    int k = get_global_id(0);
    int i = k / ny;
    int j = k % ny;
    double netOutflow = 0.0;

    if(k < nx * ny){
        gradient[k] = 0.0;

        if(cells[k] == FLUID){
            netOutflow = findAverageSpeed(flow, noChange, i, j, 1, 0)
                         + findAverageSpeed(flow, noChange, i, j, -1, 0)
                         + findAverageSpeed(flow, noChange, i, j, 0, 1)
                         + findAverageSpeed(flow, noChange, i, j, 0, -1);
            gradient[k] = addDifferences(p, cells, k, ny)
                          + density * dx / dt * netOutflow;
        }
    }
}// end findPressureGradient

//****************************************************************************
// Purpose: Multiply a search direction by the matrix A for one cell.
//
// Parameters: direction - the search direction
//             cells     - the cell types
//             product   - A * direction
//             nx, ny    - size of the grid
//
// Pre:  None
//
// Post: product[k] is filled in. It is 0 if cell k is not fluid.
//****************************************************************************
__kernel void multiplyMatrix(__global const double *direction,
                             __global const int *cells,
                             __global double *product, int nx, int ny){
    int k = get_global_id(0);

    if(k < nx * ny){
        product[k] = 0.0;
        if(cells[k] == FLUID){
            product[k] = addDifferences(direction, cells, k, ny);
        }
    }
}// end multiplyMatrix

//****************************************************************************
// Purpose: Add a multiple of one array to another:
//          target = target + amount * source
//
// Parameters: target - the array to change
//             source - the array to add
//             count  - number of values in each array
//             amount - what to multiply the source by
//
// Pre:  None
//
// Post: target[k] is updated.
//****************************************************************************
__kernel void addScaled(__global double *target,
                        __global const double *source, int count,
                        double amount){
    int k = get_global_id(0);

    if(k < count){
        target[k] += amount * source[k];
    }
}// end addScaled

//****************************************************************************
// Purpose: Set the pressure of an inlet cell. The pressure keeps changing at
//          the same rate as in the two cells to the right of the inlet.
//
// Parameters: p      - the pressure, which is changed
//             cells  - the cell types
//             nx, ny - size of the grid
//
// Pre:  Every inlet is on the left edge of the grid.
//
// Post: p[k] is set if cell k is an inlet next to two fluid cells.
//****************************************************************************
__kernel void setInletPressure(__global double *p,
                               __global const int *cells, int nx, int ny){
    int k = get_global_id(0);

    if(k < ny && cells[k] == INLET && cells[k + ny] == FLUID
       && cells[k + 2 * ny] == FLUID){
        p[k] = 2.0 * p[k + ny] - p[k + 2 * ny];
    }
}// end setInletPressure

//****************************************************************************
// Purpose: Correct the velocity of one cell with the pressure.
//
// Parameters: newU, newV   - the predicted velocity
//             p            - the pressure
//             oldU, oldV   - the flow at the last time step
//             cells        - the cell types
//             u, v         - the corrected velocity
//             nx to weight - see FlowData in physics.cl
//
// Pre:  The pressure problem is solved, and the inlet pressure is set.
//
// Post: u[k] and v[k] are set if cell k is fluid.
//****************************************************************************
__kernel void correctVelocity(__global const double *newU,
                              __global const double *newV,
                              __global const double *p,
                              __global const double *oldU,
                              __global const double *oldV,
                              __global const int *cells,
                              __global double *u,
                              __global double *v,
                              int nx, int ny, double dx, double dt,
                              double density, double viscosity,
                              double speed, double weight){
    struct FlowData flow = makeFlowData(newU, newV, p, oldU, oldV, cells,
                                        nx, ny, dx, dt, density, viscosity,
                                        speed, weight);
    struct Change noChange = makeChange(NO_CHANGE, NO_CHANGE, 0.0);
    int k = get_global_id(0);
    int i = k / ny;
    int j = k % ny;

    if(k < nx * ny && cells[k] == FLUID){
        u[k] = newU[k] - dt / density
                         * findPressureSlope(flow, noChange, i, j, 1, 0);
        v[k] = newV[k] - dt / density
                         * findPressureSlope(flow, noChange, i, j, 0, 1);
    }
}// end correctVelocity
