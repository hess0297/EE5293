#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// The GPU reads simple one-dimensional arrays from C++.
// A cell (i,j) is stored at i*ny+j.
#define FLUID 0
#define INLET 2
#define WALL 1
#define OUTLET 3
#define FARFIELD 4

// 1 = upwind convection (stable, see cellLoss), 0 = central differences.
#define UPWIND 1

// 1 = Rhie-Chow pressure correction in continuity (removes the striped
// checkerboard pressure), 0 = the original continuity residual.
#define RHIE_CHOW 1

// Armijo rule for the coordinate descent line search. Must match
// ARMIJO_SIGMA in optimizer.cpp.
#define ARMIJO_SIGMA 1e-4

// Changing one pressure changes the loss of cells up to 2 away (Rhie-Chow),
// so the gradient and coordinate kernels look at 9 cells: the cell, the
// 4 next to it and the 4 two away.
#define STENCIL 9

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
    // Zero-gradient outlet on any edge: the outlet has the same velocity
    // as this cell. (The old code copied the cell to the LEFT of the
    // outlet, which only works for outlets on the right edge.)
    if (cells[neighbor] == OUTLET)
        return fieldValue(field, center, kind, changedKind, changedCell, change);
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

// Pressure two cells away, used by the Rhie-Chow term in cellLoss.
// If the cell in between is not fluid, the wall/outlet value next to
// (i, j) is used instead.
double farPressure(__global const double* p, __global const int* cells,
                   int i, int j, int di, int dj, int nx, int ny,
                   int changedKind, int changedCell, double change)
{
    int mi = i + di;
    int mj = j + dj;
    double near = neighborPressure(p, cells, i, j, mi, mj, nx, ny,
                                   changedKind, changedCell, change);
    if (mi < 0 || mj < 0 || mi >= nx || mj >= ny) return near;
    if (cells[cellIndex(mi, mj, ny)] != FLUID) return near;
    return neighborPressure(p, cells, mi, mj, mi + di, mj + dj, nx, ny,
                            changedKind, changedCell, change);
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
    // Convection (u du/dx + v du/dy and u dv/dx + v dv/dy).
    // With UPWIND = 1 the derivative is taken from the side the flow
    // comes from (first-order upwind). Central differences, (e - w)/2dx,
    // can not see a flow that alternates from cell to cell
    // (a "checkerboard"), and here the viscosity is far too small to
    // stop it (cell Reynolds number |u| dx / viscosity is in the
    // thousands; central differences need it below about 2). An optimizer
    // can then grow that pattern almost for free: the conjugate gradient
    // airfoil run reached 11,000 m/s with a small loss. Upwinding sees
    // the pattern and removes it. It adds numerical viscosity of about
    // |u| dx / 2, so the flow is smoother (more viscous) than real.
    // Set UPWIND to 0 to get the original central differences back.
    double convU;
    double convV;
    if (UPWIND)
    {
        double uxUp;
        double uyUp;
        double vxUp;
        double vyUp;

        // Flow going right: use the cell on the left (west).
        // Flow going left: use the cell on the right (east).
        if (uc > 0.0)
        {
            uxUp = (uc - uw) / dx;
            vxUp = (vc - vw) / dx;
        }
        else
        {
            uxUp = (ue - uc) / dx;
            vxUp = (ve - vc) / dx;
        }

        // Flow going up: use the cell below (south).
        // Flow going down: use the cell above (north).
        if (vc > 0.0)
        {
            uyUp = (uc - us) / dx;
            vyUp = (vc - vs) / dx;
        }
        else
        {
            uyUp = (un - uc) / dx;
            vyUp = (vn - vc) / dx;
        }
        convU = uc*uxUp + vc*uyUp;
        convV = uc*vxUp + vc*vyUp;
    }
    else
    {
        convU = uc*ux + vc*uy;
        convV = uc*vx + vc*vy;
    }

    double ru = (uc - oldU[k] + dt * (convU + px/density - viscosity*lapU)) / speed;
    double rv = (vc - oldV[k] + dt * (convV + py/density - viscosity*lapV)) / speed;
    // Continuity with the Rhie-Chow correction.
    // The pressure gradient uses cells two apart, (E - W)/2dx, so a
    // pressure that alternates from cell to cell (+ - + -) has zero
    // gradient and costs nothing. That is the striped "checkerboard"
    // pressure in the plots, and it also makes the outlet velocity zig-zag.
    // Rhie-Chow adds (dt/density) * (compact Laplacian - wide Laplacian)
    // of the pressure. For a smooth pressure the two Laplacians are almost
    // equal, so the physics does not change. For a checkerboard the
    // compact one is large and the wide one is zero, so the optimizer is
    // pushed to remove the stripes.
    double pc = fieldValue(p, k, 2, changedKind, changedCell, change);
    double pe = neighborPressure(p,cells,i,j,i+1,j,nx,ny,changedKind,changedCell,change);
    double pw = neighborPressure(p,cells,i,j,i-1,j,nx,ny,changedKind,changedCell,change);
    double pn = neighborPressure(p,cells,i,j,i,j+1,nx,ny,changedKind,changedCell,change);
    double ps = neighborPressure(p,cells,i,j,i,j-1,nx,ny,changedKind,changedCell,change);
    double pee = farPressure(p,cells,i,j, 1, 0,nx,ny,changedKind,changedCell,change);
    double pww = farPressure(p,cells,i,j,-1, 0,nx,ny,changedKind,changedCell,change);
    double pnn = farPressure(p,cells,i,j, 0, 1,nx,ny,changedKind,changedCell,change);
    double pss = farPressure(p,cells,i,j, 0,-1,nx,ny,changedKind,changedCell,change);
    double lapCompact = (pe + pw + pn + ps - 4.0 * pc) / (dx * dx);
    double lapWide = (pee + pww + pnn + pss - 4.0 * pc) / (4.0 * dx * dx);
    double divergence = ux + vy;
    if (RHIE_CHOW)
        divergence -= (dt / density) * (lapCompact - lapWide);

    double rc = sqrt(weight) * dx * divergence / speed;

    return 0.5 * (ru*ru + rv*rv + rc*rc);
}

