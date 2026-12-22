// One GPU work item computes the Navier-Stokes loss at one grid cell.
__kernel void residualLoss(
    __global const double* u, __global const double* v, __global const double* p,
    __global const double* oldU, __global const double* oldV,
    __global const int* cells, __global double* loss,
    int nx, int ny, double dx, double dt, double density,
    double viscosity, double speed, double weight)
{
    int k = (int)get_global_id(0);
    if (k >= nx * ny) return;

    int i = k / ny;
    int j = k % ny;
    loss[k] = cellLoss(u, v, p, oldU, oldV, cells, nx, ny,
                       dx, dt, density, viscosity, speed, weight,
                       i, j, -1, -1, 0.0);
}
