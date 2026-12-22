#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// The GPU reads simple one-dimensional arrays from C++.
// A cell (i,j) is stored at i*ny+j.
#define FLUID 0
#define INLET 2
#define WALL 1
#define OUTLET 3
#define FARFIELD 4

int cellIndex(int i, int j, int ny)
{
    return i * ny + j;
}

// For numerical differentiation, we can temporarily change one value
// without copying an entire field to a new array.
double fieldValue(__global const double* field, int position,
                  int kind, int changedKind, int changedCell, double change)
{
    double value = field[position];
    if (kind == changedKind && position == changedCell)
        value += change;
    return value;
}

double neighborVelocity(__global const double* field,
                        __global const int* cells,
                        int i, int j, int ni, int nj, int nx, int ny,
                        int kind, int changedKind, int changedCell, double change)
{
    int center = cellIndex(i, j, ny);
    if (ni < 0 || nj < 0 || ni >= nx || nj >= ny)
        return fieldValue(field, center, kind, changedKind, changedCell, change);

    int neighbor = cellIndex(ni, nj, ny);
    if (cells[neighbor] == WALL)
        return -fieldValue(field, center, kind, changedKind, changedCell, change);
    if (cells[neighbor] == OUTLET && ni > 0)
        return fieldValue(field, cellIndex(ni - 1, nj, ny),
                          kind, changedKind, changedCell, change);
    return fieldValue(field, neighbor, kind, changedKind, changedCell, change);
}

double neighborPressure(__global const double* p,
                        __global const int* cells,
                        int i, int j, int ni, int nj, int nx, int ny,
                        int changedKind, int changedCell, double change)
{
    int center = cellIndex(i, j, ny);
    if (ni < 0 || nj < 0 || ni >= nx || nj >= ny)
        return fieldValue(p, center, 2, changedKind, changedCell, change);

    int neighbor = cellIndex(ni, nj, ny);
    if (cells[neighbor] == WALL)
        return fieldValue(p, center, 2, changedKind, changedCell, change);
    if (cells[neighbor] == OUTLET || cells[neighbor] == FARFIELD) return 0.0;
    return fieldValue(p, neighbor, 2, changedKind, changedCell, change);
}

// One cell contributes 1/2*(momentum_x^2 + momentum_y^2 + continuity^2).
double cellLoss(__global const double* u, __global const double* v,
                __global const double* p,
                __global const double* oldU, __global const double* oldV,
                __global const int* cells, int nx, int ny,
                double dx, double dt, double density, double viscosity,
                double speed, double weight, int i, int j,
                int changedKind, int changedCell, double change)
{
    if (i < 0 || j < 0 || i >= nx || j >= ny) return 0.0;
    int k = cellIndex(i, j, ny);
    if (cells[k] != FLUID) return 0.0;

    double uc = fieldValue(u, k, 0, changedKind, changedCell, change);
    double vc = fieldValue(v, k, 1, changedKind, changedCell, change);

    double ue = neighborVelocity(u, cells, i,j,i+1,j,nx,ny,0,changedKind,changedCell,change);
    double uw = neighborVelocity(u, cells, i,j,i-1,j,nx,ny,0,changedKind,changedCell,change);
    double un = neighborVelocity(u, cells, i,j,i,j+1,nx,ny,0,changedKind,changedCell,change);
    double us = neighborVelocity(u, cells, i,j,i,j-1,nx,ny,0,changedKind,changedCell,change);
    double ve = neighborVelocity(v, cells, i,j,i+1,j,nx,ny,1,changedKind,changedCell,change);
    double vw = neighborVelocity(v, cells, i,j,i-1,j,nx,ny,1,changedKind,changedCell,change);
    double vn = neighborVelocity(v, cells, i,j,i,j+1,nx,ny,1,changedKind,changedCell,change);
    double vs = neighborVelocity(v, cells, i,j,i,j-1,nx,ny,1,changedKind,changedCell,change);

    // Central-difference derivatives and viscous diffusion.
    double ux = (ue - uw) / (2.0 * dx);
    double uy = (un - us) / (2.0 * dx);
    double vx = (ve - vw) / (2.0 * dx);
    double vy = (vn - vs) / (2.0 * dx);
    double lapU = (ue + uw + un + us - 4.0 * uc) / (dx * dx);
    double lapV = (ve + vw + vn + vs - 4.0 * vc) / (dx * dx);
    double px = (neighborPressure(p,cells,i,j,i+1,j,nx,ny,changedKind,changedCell,change)
               - neighborPressure(p,cells,i,j,i-1,j,nx,ny,changedKind,changedCell,change)) / (2.0*dx);
    double py = (neighborPressure(p,cells,i,j,i,j+1,nx,ny,changedKind,changedCell,change)
               - neighborPressure(p,cells,i,j,i,j-1,nx,ny,changedKind,changedCell,change)) / (2.0*dx);

    // Time-dependent 2D incompressible Navier-Stokes residuals.
    double ru = (uc - oldU[k] + dt * (uc*ux + vc*uy + px/density - viscosity*lapU)) / speed;
    double rv = (vc - oldV[k] + dt * (uc*vx + vc*vy + py/density - viscosity*lapV)) / speed;
    double rc = sqrt(weight) * dx * (ux + vy) / speed;

    return 0.5 * (ru*ru + rv*rv + rc*rc);
}

