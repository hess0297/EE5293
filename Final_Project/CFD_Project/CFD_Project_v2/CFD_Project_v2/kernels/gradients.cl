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
        (kind == 2 && cells[cell] != FLUID && cells[cell] != 2))
    {
        gradient[k] = 0.0;
        return;
    }

    double scale = kind == 2 ? pressureScale : speed;
    double value = kind == 0 ? u[cell] : (kind == 1 ? v[cell] : p[cell]);
    double step = 0.00001 * fmax(1.0, fabs(value / scale));
    double change = step * scale;
    int i = cell / ny;
    int j = cell % ny;

    // One variable changes the losses of at most five nearby cells.
    double plus = 0.0;
    double minus = 0.0;
    int xs[5] = { i, i + 1, i - 1, i, i };
    int ys[5] = { j, j, j, j + 1, j - 1 };

    for (int n = 0; n < 5; n++)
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
