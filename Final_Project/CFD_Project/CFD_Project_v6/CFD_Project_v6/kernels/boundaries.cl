//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - boundaries.cl
//
// Purpose: The kernel that sets the walls, inlets, outlets and far-field
//          cells for the current inlet speed.
//****************************************************************************

//****************************************************************************
// Purpose: Find the fluid cell next to an outlet cell. The outlet can be on
//          any edge of the grid.
//
// Parameters: cells  - the cell types
//             i, j   - the outlet cell
//             nx, ny - size of the grid
//
// Pre:  (i, j) is inside the grid.
//
// Post: Returns the position of the fluid cell, or -1 if there is none.
//****************************************************************************
int findFluidNeighbor(__global const int *cells, int i, int j,
                      int nx, int ny){
    int neighbor = -1;

    if(i > 0 && cells[getIndex(i - 1, j, ny)] == FLUID){
        neighbor = getIndex(i - 1, j, ny);
    }
    else if(i < nx - 1 && cells[getIndex(i + 1, j, ny)] == FLUID){
        neighbor = getIndex(i + 1, j, ny);
    }
    else if(j > 0 && cells[getIndex(i, j - 1, ny)] == FLUID){
        neighbor = getIndex(i, j - 1, ny);
    }
    else if(j < ny - 1 && cells[getIndex(i, j + 1, ny)] == FLUID){
        neighbor = getIndex(i, j + 1, ny);
    }

    return neighbor;
}// end findFluidNeighbor

//****************************************************************************
// Purpose: Calculate the speed of one water inlet cell. The water is fast in
//          the middle of the opening and slow near the walls (a parabola).
//
// Parameters: cells - the cell types
//             i, j  - the inlet cell
//             ny    - number of rows in the grid
//             speed - average speed of the inlet, m/s
//
// Pre:  (i, j) is an inlet cell.
//
// Post: Returns the speed of the cell.
//****************************************************************************
double findParabolaSpeed(__global const int *cells, int i, int j, int ny,
                         double speed){
    int low = j;
    int high = j;
    double y = 0.0;
    double height = 0.0;

    // Find the first and last cell of this opening.
    while(low > 0 && cells[getIndex(i, low - 1, ny)] == INLET){
        low--;
    }
    while(high < ny - 1 && cells[getIndex(i, high + 1, ny)] == INLET){
        high++;
    }

    y = j - low + 0.5;
    height = high - low + 1;

    return 6.0 * speed * y * (height - y) / (height * height);
}// end findParabolaSpeed

//****************************************************************************
// Purpose: Set the values of one boundary cell. The GPU runs one copy of
//          this kernel for every cell. Fluid cells do not change.
//
// Parameters: u, v, p  - the flow, which is changed
//             cells    - the cell types
//             nx, ny   - size of the grid
//             speed    - the inlet speed now, m/s
//             external - 1 for the airfoil, 0 for the water pipe
//
// Pre:  None
//
// Post: Boundary cell k matches the new speed.
//****************************************************************************
__kernel void updateBoundaries(__global double *u, __global double *v,
                               __global double *p,
                               __global const int *cells,
                               int nx, int ny, double speed, int external){
    int k = get_global_id(0);
    int i = k / ny;
    int j = k % ny;
    int neighbor = -1;

    if(k < nx * ny){
        switch(cells[k])
        {
            case WALL:
                u[k] = 0.0;
                v[k] = 0.0;
                p[k] = 0.0;
                break;
            case INLET:
                if(external == 1){
                    u[k] = speed;
                }
                else{
                    u[k] = findParabolaSpeed(cells, i, j, ny, speed);
                }
                v[k] = 0.0;
                break;
            case FARFIELD:
                u[k] = speed;
                v[k] = 0.0;
                p[k] = 0.0;
                break;
            case OUTLET:
                // The flow leaves with the velocity of the fluid next to it.
                neighbor = findFluidNeighbor(cells, i, j, nx, ny);
                if(neighbor >= 0){
                    u[k] = u[neighbor];
                    v[k] = v[neighbor];
                }
                p[k] = 0.0;
                break;
            default:
                break;
        }
    }
}// end updateBoundaries
