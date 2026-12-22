//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - physics.cl
//
// Purpose: Calculates the Navier-Stokes loss of one grid cell. Every other
//          kernel file uses the functions in this file, so it must be
//          loaded first (see gpuSetup.cpp).
//
//          The GPU stores the grid in one-dimensional arrays.
//          Cell (i, j) is stored at position i * ny + j.
//****************************************************************************
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// Cell types. These must match cfdData.h.
#define FLUID 0
#define WALL 1
#define INLET 2
#define OUTLET 3
#define FARFIELD 4

// The three values stored in every cell.
#define KIND_U 0
#define KIND_V 1
#define KIND_P 2
#define KIND_COUNT 3

// Used in a Change when no value is being changed.
#define NO_CHANGE -1

// 1 = upwind convection (stable), 0 = central differences.
#define UPWIND 1

// 1 = Rhie-Chow pressure correction (no striped pressure), 0 = off.
#define RHIE_CHOW 1

// Changing a velocity changes the loss of 5 cells: the cell and the 4 next
// to it. Changing a pressure also reaches the 4 cells that are two away.
#define VELOCITY_CELLS 5
#define PRESSURE_CELLS 9

// Everything needed to calculate the loss of a cell.
struct FlowData{
    __global const double *u;       // current flow
    __global const double *v;
    __global const double *p;
    __global const double *oldU;    // flow at the last time step
    __global const double *oldV;
    __global const int *cells;      // cell types
    int nx;
    int ny;
    double dx;
    double dt;
    double density;
    double viscosity;
    double speed;                   // makes the residuals unitless
    double weight;                  // weight of the continuity residual
};

// One small change to one value. This lets a kernel ask "what if this value
// were a little bigger?" without copying the whole flow.
struct Change{
    int kind;                       // KIND_U, KIND_V, KIND_P or NO_CHANGE
    int cell;
    double amount;
};

// One value at a cell and at its four neighbors.
struct Neighbors{
    double center;
    double east;
    double west;
    double north;
    double south;
};

//****************************************************************************
// Purpose: Find where a cell is stored in the arrays.
//
// Parameters: i  - column of the cell
//             j  - row of the cell
//             ny - number of rows in the grid
//
// Pre:  The cell is inside the grid.
//
// Post: Returns the position of the cell.
//****************************************************************************
int getIndex(int i, int j, int ny){
    return i * ny + j;
}// end getIndex

//****************************************************************************
// Purpose: Check that a cell is inside the grid.
//
// Parameters: flow - the grid
//             i    - column to check
//             j    - row to check
//
// Pre:  None
//
// Post: Returns true if the cell is inside the grid.
//****************************************************************************
bool isInside(struct FlowData flow, int i, int j){
    return i >= 0 && j >= 0 && i < flow.nx && j < flow.ny;
}// end isInside

//****************************************************************************
// Purpose: Put the arguments of a kernel into one FlowData.
//
// Parameters: the members of FlowData, in order
//
// Pre:  None
//
// Post: Returns the filled in FlowData.
//****************************************************************************
struct FlowData makeFlowData(__global const double *u,
                             __global const double *v,
                             __global const double *p,
                             __global const double *oldU,
                             __global const double *oldV,
                             __global const int *cells,
                             int nx, int ny, double dx, double dt,
                             double density, double viscosity,
                             double speed, double weight){
    struct FlowData flow;

    flow.u = u;
    flow.v = v;
    flow.p = p;
    flow.oldU = oldU;
    flow.oldV = oldV;
    flow.cells = cells;
    flow.nx = nx;
    flow.ny = ny;
    flow.dx = dx;
    flow.dt = dt;
    flow.density = density;
    flow.viscosity = viscosity;
    flow.speed = speed;
    flow.weight = weight;

    return flow;
}// end makeFlowData

//****************************************************************************
// Purpose: Put a change into one Change.
//
// Parameters: kind   - which value changes, or NO_CHANGE
//             cell   - position of the cell that changes
//             amount - how much is added to the value
//
// Pre:  None
//
// Post: Returns the filled in Change.
//****************************************************************************
struct Change makeChange(int kind, int cell, double amount){
    struct Change change;

    change.kind = kind;
    change.cell = cell;
    change.amount = amount;

    return change;
}// end makeChange

//****************************************************************************
// Purpose: Read one value from an array and add the change if it applies.
//
// Parameters: field    - the array to read
//             position - position of the cell
//             kind     - which value the array holds
//             change   - the change being tried
//
// Pre:  position is inside the array.
//
// Post: Returns the value.
//****************************************************************************
double getValue(__global const double *field, int position, int kind,
                struct Change change){
    double value = field[position];

    if(kind == change.kind && position == change.cell){
        value += change.amount;
    }

    return value;
}// end getValue

//****************************************************************************
// Purpose: Find the velocity next to cell (i, j).
//
// Parameters: flow   - the grid
//             field  - flow.u or flow.v
//             kind   - KIND_U or KIND_V, to match field
//             change - the change being tried
//             i, j   - the cell
//             ni, nj - the neighbor
//
// Pre:  (i, j) is a fluid cell. The neighbor may be outside the grid.
//
// Post: Returns the neighbor's velocity. A wall gives the opposite velocity,
//       so the speed is zero at the wall. An outlet, or the outside of the
//       grid, gives the same velocity as the cell.
//****************************************************************************
double getVelocity(struct FlowData flow, __global const double *field,
                   int kind, struct Change change,
                   int i, int j, int ni, int nj){
    int center = getIndex(i, j, flow.ny);
    int neighbor = center;
    double value = getValue(field, center, kind, change);

    if(isInside(flow, ni, nj)){
        neighbor = getIndex(ni, nj, flow.ny);
        if(flow.cells[neighbor] == WALL){
            value = -value;
        }
        else if(flow.cells[neighbor] != OUTLET){
            value = getValue(field, neighbor, kind, change);
        }
    }

    return value;
}// end getVelocity

//****************************************************************************
// Purpose: Find the pressure next to cell (i, j).
//
// Parameters: flow   - the grid
//             change - the change being tried
//             i, j   - the cell
//             ni, nj - the neighbor
//
// Pre:  (i, j) is inside the grid. The neighbor may be outside.
//
// Post: Returns the neighbor's pressure. A wall, or the outside of the grid,
//       gives the same pressure as the cell. An outlet or far-field cell
//       gives zero.
//****************************************************************************
double getPressure(struct FlowData flow, struct Change change,
                   int i, int j, int ni, int nj){
    int center = getIndex(i, j, flow.ny);
    int neighbor = center;
    int code = FLUID;
    double value = getValue(flow.p, center, KIND_P, change);

    if(isInside(flow, ni, nj)){
        neighbor = getIndex(ni, nj, flow.ny);
        code = flow.cells[neighbor];
        if(code == OUTLET || code == FARFIELD){
            value = 0.0;
        }
        else if(code != WALL){
            value = getValue(flow.p, neighbor, KIND_P, change);
        }
    }

    return value;
}// end getPressure

//****************************************************************************
// Purpose: Read a velocity at a cell and at its four neighbors.
//
// Parameters: flow   - the grid
//             field  - flow.u or flow.v
//             kind   - KIND_U or KIND_V, to match field
//             change - the change being tried
//             i, j   - the cell
//
// Pre:  (i, j) is a fluid cell.
//
// Post: Returns the five velocities.
//****************************************************************************
struct Neighbors readVelocity(struct FlowData flow,
                              __global const double *field, int kind,
                              struct Change change, int i, int j){
    struct Neighbors values;

    values.center = getValue(field, getIndex(i, j, flow.ny), kind, change);
    values.east = getVelocity(flow, field, kind, change, i, j, i + 1, j);
    values.west = getVelocity(flow, field, kind, change, i, j, i - 1, j);
    values.north = getVelocity(flow, field, kind, change, i, j, i, j + 1);
    values.south = getVelocity(flow, field, kind, change, i, j, i, j - 1);

    return values;
}// end readVelocity

//****************************************************************************
// Purpose: Calculate the x derivative of a value with central differences.
//
// Parameters: values - the value at a cell and its neighbors
//             dx     - distance between cells, m
//
// Pre:  dx > 0
//
// Post: Returns the derivative.
//****************************************************************************
double findSlopeX(struct Neighbors values, double dx){
    return (values.east - values.west) / (2.0 * dx);
}// end findSlopeX

//****************************************************************************
// Purpose: Calculate the y derivative of a value with central differences.
//
// Parameters: values - the value at a cell and its neighbors
//             dx     - distance between cells, m
//
// Pre:  dx > 0
//
// Post: Returns the derivative.
//****************************************************************************
double findSlopeY(struct Neighbors values, double dx){
    return (values.north - values.south) / (2.0 * dx);
}// end findSlopeY

//****************************************************************************
// Purpose: Calculate the Laplacian (the sum of the second derivatives).
//
// Parameters: values   - the value at a cell and its neighbors
//             distance - distance from the cell to its neighbors, m
//
// Pre:  distance > 0
//
// Post: Returns the Laplacian.
//****************************************************************************
double findLaplacian(struct Neighbors values, double distance){
    double total = values.east + values.west + values.north + values.south;

    return (total - 4.0 * values.center) / (distance * distance);
}// end findLaplacian

//****************************************************************************
// Purpose: Calculate the convection of a velocity: u * d/dx + v * d/dy.
//
//          Upwind differences look at the side the flow comes from. Central
//          differences can not see a flow that alternates from cell to cell,
//          and that made conjugate gradient blow up on the airfoil.
//          Upwinding removes the pattern, but it also adds some extra
//          (numerical) viscosity, so the flow is smoother than real life.
//
// Parameters: values - the velocity at a cell and its neighbors
//             u      - x velocity of the cell
//             v      - y velocity of the cell
//             dx     - distance between cells, m
//
// Pre:  dx > 0
//
// Post: Returns the convection.
//****************************************************************************
double findConvection(struct Neighbors values, double u, double v,
                      double dx){
    double slopeX = findSlopeX(values, dx);
    double slopeY = findSlopeY(values, dx);

    if(UPWIND == 1){
        if(u > 0.0){
            slopeX = (values.center - values.west) / dx;
        }
        else{
            slopeX = (values.east - values.center) / dx;
        }

        if(v > 0.0){
            slopeY = (values.center - values.south) / dx;
        }
        else{
            slopeY = (values.north - values.center) / dx;
        }
    }

    return u * slopeX + v * slopeY;
}// end findConvection

//****************************************************************************
// Purpose: Calculate the slope of the pressure in one direction.
//
// Parameters: flow   - the grid
//             change - the change being tried
//             i, j   - the cell
//             di, dj - the direction, for example 1, 0 for east
//
// Pre:  (i, j) is a fluid cell.
//
// Post: Returns the slope. It is positive if the pressure goes up in this
//       direction.
//****************************************************************************
double findPressureSlope(struct FlowData flow, struct Change change,
                         int i, int j, int di, int dj){
    double ahead = getPressure(flow, change, i, j, i + di, j + dj);
    double behind = getPressure(flow, change, i, j, i - di, j - dj);

    return (ahead - behind) / (2.0 * flow.dx);
}// end findPressureSlope

//****************************************************************************
// Purpose: Calculate the Rhie-Chow correction of the speed through one side.
//
//          A pressure that alternates + - + - from cell to cell has zero
//          slope, so without this term it costs nothing and stripes appear.
//          For a smooth pressure the two slopes below are almost equal, so
//          the correction is close to zero. For stripes it is large.
//
// Parameters: flow   - the grid
//             change - the change being tried
//             i, j   - the cell
//             di, dj - the side, for example 1, 0 for east
//
// Pre:  (i, j) is a fluid cell. The next cell is fluid or an outlet.
//
// Post: Returns the correction, or 0 if RHIE_CHOW is off.
//****************************************************************************
double findRhieChow(struct FlowData flow, struct Change change,
                    int i, int j, int di, int dj){
    int ni = i + di;                // the next cell
    int nj = j + dj;
    double here = getValue(flow.p, getIndex(i, j, flow.ny), KIND_P, change);
    double next = getPressure(flow, change, i, j, ni, nj);
    double sideSlope = (next - here) / flow.dx;
    double cellSlope = findPressureSlope(flow, change, i, j, di, dj);
    double correction = 0.0;

    if(flow.cells[getIndex(ni, nj, flow.ny)] == FLUID){
        cellSlope = 0.5 * (cellSlope + findPressureSlope(flow, change, ni, nj,
                                                         di, dj));
    }
    if(RHIE_CHOW == 1){
        correction = (flow.dt / flow.density) * (sideSlope - cellSlope);
    }

    return correction;
}// end findRhieChow

//****************************************************************************
// Purpose: Calculate how fast the fluid leaves a cell through one side,
//          before the Rhie-Chow correction.
//
// Parameters: flow   - the grid
//             change - the change being tried
//             i, j   - the cell
//             di, dj - the side, for example 1, 0 for east
//
// Pre:  (i, j) is a fluid cell.
//
// Post: Returns the speed. It is negative if the fluid enters the cell.
//****************************************************************************
double findAverageSpeed(struct FlowData flow, struct Change change,
                        int i, int j, int di, int dj){
    __global const double *field = flow.u;
    int kind = KIND_U;
    int here = getIndex(i, j, flow.ny);
    int next = getIndex(i + di, j + dj, flow.ny);
    double speed = 0.0;             // nothing goes through a wall

    if(dj != 0){
        field = flow.v;
        kind = KIND_V;
    }

    if(flow.cells[next] == FLUID){
        speed = 0.5 * (getValue(field, here, kind, change)
                       + getValue(field, next, kind, change));
    }
    else if(flow.cells[next] == OUTLET){
        speed = getValue(field, here, kind, change);
    }
    else if(flow.cells[next] != WALL){
        speed = field[next];        // the exact inlet or far-field speed
    }

    // di + dj is 1 for east and north, and -1 for west and south.
    return speed * (di + dj);
}// end findAverageSpeed

//****************************************************************************
// Purpose: Calculate how fast the fluid leaves a cell through one side.
//
//          Two fluid cells use the same speed for the side between them, so
//          whatever leaves one cell enters the next. This way, water can not
//          disappear between an inlet and an outlet without raising the loss.
//
// Parameters: flow   - the grid
//             change - the change being tried
//             i, j   - the cell
//             di, dj - the side, for example 1, 0 for east
//
// Pre:  (i, j) is a fluid cell.
//
// Post: Returns the speed. It is negative if the fluid enters the cell.
//****************************************************************************
double findSideSpeed(struct FlowData flow, struct Change change,
                     int i, int j, int di, int dj){
    int code = flow.cells[getIndex(i + di, j + dj, flow.ny)];
    double speed = findAverageSpeed(flow, change, i, j, di, dj);

    if(code == FLUID || code == OUTLET){
        speed -= findRhieChow(flow, change, i, j, di, dj);
    }

    return speed;
}// end findSideSpeed

//****************************************************************************
// Purpose: Calculate the force on the fluid without the pressure:
//          convection - viscosity.
//
// Parameters: flow   - the grid
//             values - the velocity at the cell and its neighbors
//             u      - x velocity of the cell
//             v      - y velocity of the cell
//
// Pre:  None
//
// Post: Returns the force. The velocity changes by -dt * force.
//****************************************************************************
double findForce(struct FlowData flow, struct Neighbors values,
                 double u, double v){
    return findConvection(values, u, v, flow.dx)
           - flow.viscosity * findLaplacian(values, flow.dx);
}// end findForce

//****************************************************************************
// Purpose: Calculate the loss of one cell:
//          1/2 * (momentum x ^ 2 + momentum y ^ 2 + continuity ^ 2)
//
// Parameters: flow   - the grid
//             change - the change being tried
//             i, j   - the cell, which may be outside the grid
//
// Pre:  None
//
// Post: Returns the loss, or 0 if the cell is not a fluid cell.
//****************************************************************************
double findCellLoss(struct FlowData flow, struct Change change,
                    int i, int j){
    struct Neighbors u;
    struct Neighbors v;
    int k = 0;
    double forceX = 0.0;
    double forceY = 0.0;
    double netOutflow = 0.0;
    double momentumX = 0.0;
    double momentumY = 0.0;
    double continuity = 0.0;
    double loss = 0.0;

    if(isInside(flow, i, j)){
        k = getIndex(i, j, flow.ny);

        if(flow.cells[k] == FLUID){
            u = readVelocity(flow, flow.u, KIND_U, change, i, j);
            v = readVelocity(flow, flow.v, KIND_V, change, i, j);

            forceX = findForce(flow, u, u.center, v.center)
                     + findPressureSlope(flow, change, i, j, 1, 0)
                       / flow.density;
            forceY = findForce(flow, v, u.center, v.center)
                     + findPressureSlope(flow, change, i, j, 0, 1)
                       / flow.density;

            // The velocity should change by -dt * force in one time step.
            momentumX = (u.center - flow.oldU[k] + flow.dt * forceX)
                        / flow.speed;
            momentumY = (v.center - flow.oldV[k] + flow.dt * forceY)
                        / flow.speed;

            // The same amount of fluid must enter and leave the cell.
            netOutflow = findSideSpeed(flow, change, i, j, 1, 0)
                         + findSideSpeed(flow, change, i, j, -1, 0)
                         + findSideSpeed(flow, change, i, j, 0, 1)
                         + findSideSpeed(flow, change, i, j, 0, -1);
            continuity = sqrt(flow.weight) * netOutflow / flow.speed;

            loss = 0.5 * (momentumX * momentumX + momentumY * momentumY
                          + continuity * continuity);
        }
    }

    return loss;
}// end findCellLoss

//****************************************************************************
// Purpose: Add the loss of a cell and of the cells around it. These are the
//          only cells whose loss depends on the values in cell (i, j).
//
// Parameters: flow      - the grid
//             change    - the change being tried
//             i, j      - the cell
//             cellCount - VELOCITY_CELLS or PRESSURE_CELLS
//
// Pre:  cellCount is not larger than PRESSURE_CELLS.
//
// Post: Returns the total loss.
//****************************************************************************
double addNearbyLoss(struct FlowData flow, struct Change change,
                     int i, int j, int cellCount){
    int columns[PRESSURE_CELLS] = {0, 1, -1, 0, 0, 2, -2, 0, 0};
    int rows[PRESSURE_CELLS] = {0, 0, 0, 1, -1, 0, 0, 2, -2};
    double total = 0.0;

    for(int n = 0; n < cellCount; n++){
        total += findCellLoss(flow, change, i + columns[n], j + rows[n]);
    }

    return total;
}// end addNearbyLoss

//****************************************************************************
// Purpose: Find how many cells are affected when a value changes.
//
// Parameters: kind - KIND_U, KIND_V or KIND_P
//
// Pre:  None
//
// Post: Returns VELOCITY_CELLS or PRESSURE_CELLS.
//****************************************************************************
int getCellCount(int kind){
    int cellCount = VELOCITY_CELLS;

    if(kind == KIND_P){
        cellCount = PRESSURE_CELLS;
    }

    return cellCount;
}// end getCellCount

//****************************************************************************
// Purpose: Check if the optimizer may change a value.
//
// Parameters: kind - KIND_U, KIND_V or KIND_P
//             code - the cell type
//
// Pre:  None
//
// Post: Returns true for every value of a fluid cell, and for the pressure
//       of an inlet cell.
//****************************************************************************
bool canChange(int kind, int code){
    return code == FLUID || (kind == KIND_P && code == INLET);
}// end canChange
