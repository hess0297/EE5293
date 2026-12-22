// Coordinate descent on the GPU. Neighboring cells cannot update together,
// so we divide the cells into 25 groups (colors) in a 5 x 5 pattern.
// (A pressure changes the loss up to 2 cells away, so two cells that
// update at the same time must be at least 5 apart.)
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
    if ((i % 5) + 5 * (j % 5) != color) return;
    if (cells[k] != FLUID && cells[k] != INLET) return;

    int xs[STENCIL] = { i, i + 1, i - 1, i, i, i + 2, i - 2, i, i };
    int ys[STENCIL] = { j, j, j, j + 1, j - 1, j, j, j + 2, j - 2 };

    for (int kind = 0; kind < 3; kind++)
    {
        if (kind < 2 && cells[k] != FLUID) continue;
        // kind 0 = u, kind 1 = v, kind 2 = pressure
        int cellsToCheck = 5;
        double scale = speed;
        double value = u[k];
        if (kind == 1)
        {
            value = v[k];
        }
        if (kind == 2)
        {
            cellsToCheck = STENCIL;
            scale = pressureScale;
            value = p[k];
        }
        double delta = 0.00001 * fmax(1.0, fabs(value / scale)) * scale;

        double original = 0.0;
        double plus = 0.0;
        double minus = 0.0;
        for (int n = 0; n < cellsToCheck; n++)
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
            for (int n = 0; n < cellsToCheck; n++)
                candidate += cellLoss(u,v,p,oldU,oldV,cells,nx,ny,
                                      dx,dt,density,viscosity,speed,weight,
                                      xs[n],ys[n],kind,k,change);
            // Armijo rule along this coordinate. The slope of the loss
            // along the change is (gradient / scale) * change
            // = -step * gradient^2.
            if (isfinite(candidate)
                && candidate - original
                   <= -ARMIJO_SIGMA * step * gradient * gradient)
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
