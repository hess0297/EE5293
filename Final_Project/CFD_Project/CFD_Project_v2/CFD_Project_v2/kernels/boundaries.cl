// Find the fluid cell next to a boundary cell. An outlet copies its
// velocity from this cell, so an outlet works on any edge of the pipe
// (right, top or bottom), not just the right edge.
// Returns -1 if no neighbor is fluid.
int fluidNeighbor(__global const int* cells, int i, int j, int nx, int ny)
{
    if (i > 0      && cells[cellIndex(i - 1, j, ny)] == FLUID) return cellIndex(i - 1, j, ny);
    if (i < nx - 1 && cells[cellIndex(i + 1, j, ny)] == FLUID) return cellIndex(i + 1, j, ny);
    if (j > 0      && cells[cellIndex(i, j - 1, ny)] == FLUID) return cellIndex(i, j - 1, ny);
    if (j < ny - 1 && cells[cellIndex(i, j + 1, ny)] == FLUID) return cellIndex(i, j + 1, ny);
    return -1;
}

// Update time-dependent inlet and far-field velocities on the GPU.
// The water inlet has a parabolic profile across its own opening;
// air enters uniformly. Outlet velocities copy the neighboring fluid cell.
__kernel void updateBoundaries(__global double* u, __global double* v,
                               __global double* p,
                               __global const int* cells,
                               int nx, int ny, double speed, int external)
{
    int k = (int)get_global_id(0);
    if (k >= nx * ny) return;
    int i = k / ny;
    int j = k % ny;
    int code = cells[k];

    if (code == WALL)
    {
        u[k] = 0.0;
        v[k] = 0.0;
        p[k] = 0.0;
    }
    if (code == INLET)
    {
        if (external == 1)
        {
            u[k] = speed;
        }
        else
        {
            // Find the first and last inlet cell of this opening, so the
            // profile is correct even if the inlet does not fill the
            // whole height of the grid.
            int low = j;
            int high = j;
            while (low > 0 && cells[cellIndex(i, low - 1, ny)] == INLET) low--;
            while (high < ny - 1 && cells[cellIndex(i, high + 1, ny)] == INLET) high++;
            double y = (double)(j - low) + 0.5;
            double height = (double)(high - low + 1);
            u[k] = 6.0 * speed * y * (height - y) / (height * height);
        }
        v[k] = 0.0;
    }
    if (code == FARFIELD)
    {
        u[k] = speed;
        v[k] = 0.0;
        p[k] = 0.0;
    }
    if (code == OUTLET)
    {
        // Zero-gradient outlet: same velocity as the fluid next to it.
        int n = fluidNeighbor(cells, i, j, nx, ny);
        if (n >= 0)
        {
            u[k] = u[n];
            v[k] = v[n];
        }
        p[k] = 0.0;
    }
}
