// Coordinate descent on the GPU. Neighboring cells cannot update together,
// so we divide the cells into nine non-overlapping groups (colors).
// Each work item changes u, then v, then pressure in its own cell.
__kernel void coordinateSweep(
    __global double* u, __global double* v, __global double* p,
    __global const double* oldU, __global const double* oldV,
    __global const int* cells, int nx, int ny,
    double dx, double dt, double density, double viscosity,
    double speed, double weight, double pressureScale,
    double learningRate, int color, int maxLineSearch)
{
    int k = (int)get_global_id(0);
    if (k >= nx * ny) return;

    int i = k / ny;
    int j = k % ny;
    if ((i % 3) + 3 * (j % 3) != color) return;
    if (cells[k] != FLUID && cells[k] != 2) return;

    int xs[5] = { i, i + 1, i - 1, i, i };
    int ys[5] = { j, j, j, j + 1, j - 1 };

    for (int kind = 0; kind < 3; kind++)
    {
        if (kind < 2 && cells[k] != FLUID) continue;
        double scale = kind == 2 ? pressureScale : speed;
        double value = kind == 0 ? u[k] : (kind == 1 ? v[k] : p[k]);
        double delta = 0.00001 * fmax(1.0, fabs(value / scale)) * scale;

        double original = 0.0;
        double plus = 0.0;
        double minus = 0.0;
        for (int n = 0; n < 5; n++)
        {
            original += cellLoss(u,v,p,oldU,oldV,cells,nx,ny,
                                 dx,dt,density,viscosity,speed,weight,
                                 xs[n],ys[n],-1,-1,0.0);
            plus += cellLoss(u,v,p,oldU,oldV,cells,nx,ny,
                             dx,dt,density,viscosity,speed,weight,
                             xs[n],ys[n],kind,k,delta);
            minus += cellLoss(u,v,p,oldU,oldV,cells,nx,ny,
                              dx,dt,density,viscosity,speed,weight,
                              xs[n],ys[n],kind,k,-delta);
        }
        double gradient = (plus - minus) * scale / (2.0 * delta);
        double step = learningRate;
        for (int attempt = 0; attempt < maxLineSearch; attempt++)
        {
            double change = -step * gradient * scale;
            double candidate = 0.0;
            for (int n = 0; n < 5; n++)
                candidate += cellLoss(u,v,p,oldU,oldV,cells,nx,ny,
                                      dx,dt,density,viscosity,speed,weight,
                                      xs[n],ys[n],kind,k,change);
            if (isfinite(candidate) && candidate < original)
            {
                if (kind == 0) u[k] += change;
                if (kind == 1) v[k] += change;
                if (kind == 2) p[k] += change;
                break;
            }
            step *= 0.5;
        }
    }
}
