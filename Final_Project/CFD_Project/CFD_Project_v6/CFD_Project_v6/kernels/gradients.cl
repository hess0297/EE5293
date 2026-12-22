// Finite-difference derivatives of the total residual objective.
// Variable index 0..N-1 is u, N..2N-1 is v, 2N..3N-1 is pressure.
__kernel void residualGradient(
    __global const double* u, __global const double* v, __global const double* p,
    __global const double* oldU, __global const double* oldV,
    __global const int* cells, __global double* gradient,
    int nx, int ny, double dx, double dt, double density,
    double viscosity, double speed, double weight,
    double pressureScale)
{
    int k = (int)get_global_id(0);
    int count = nx * ny;
    if (k >= 3 * count) return;

    int kind = k / count;
    int cell = k % count;

    // Velocity is free at fluid cells. Pressure is also free at the inlet.
    if ((kind < 2 && cells[cell] != FLUID) ||
        (kind == 2 && cells[cell] != FLUID && cells[cell] != INLET))
    {
        gradient[k] = 0.0;
        return;
    }

    // kind 0 = u, kind 1 = v, kind 2 = pressure
    int cellsToCheck = 5;
    double scale = speed;
    double value = u[cell];
    if (kind == 1)
    {
        value = v[cell];
    }
    if (kind == 2)
    {
        cellsToCheck = STENCIL;
        scale = pressureScale;
        value = p[cell];
    }
    double step = 0.00001 * fmax(1.0, fabs(value / scale));
    double change = step * scale;
    int i = cell / ny;
    int j = cell % ny;

    // A velocity changes the loss of at most 5 nearby cells, a pressure
    // at most 9 (with the Rhie-Chow term).
    double plus = 0.0;
    double minus = 0.0;
    int xs[STENCIL] = { i, i + 1, i - 1, i, i, i + 2, i - 2, i, i };
    int ys[STENCIL] = { j, j, j, j + 1, j - 1, j, j, j + 2, j - 2 };

    for (int n = 0; n < cellsToCheck; n++)
    {
        plus += cellLoss(u,v,p,oldU,oldV,cells,nx,ny,
                         dx,dt,density,viscosity,speed,weight,
                         xs[n],ys[n],kind,cell,change);
        minus += cellLoss(u,v,p,oldU,oldV,cells,nx,ny,
                          dx,dt,density,viscosity,speed,weight,
                          xs[n],ys[n],kind,cell,-change);
    }
    gradient[k] = (plus - minus) / (2.0 * step);
}
